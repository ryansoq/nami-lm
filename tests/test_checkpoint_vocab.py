"""LM-02: inference and eval must use the vocab the weights were trained with.

Before: eval.py / eval_multiturn*.py / train.py --chat --probe rebuilt the
tokenizer from the current corpus, and web_chat silently did the same when
tokenizer_vocab.json was missing. A corpus edit that keeps the vocab size but
reorders it (training [你,我,是] -> 你=0; rebuilt [我,你,是] -> 你=1) passed the
size check and fed the model the wrong IDs.

Now: one loader, train.load_checkpoint(dir), reads tokenizer_vocab.json next to
the weights; new weights carry a fingerprint of the ordered vocab + tokenizer
name; a swapped vocab raises, a missing one raises with repair guidance, and
legacy weights (no fingerprint) load with a size check and a warning.
"""
import inspect
import json
import shutil
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train  # noqa: E402

VOCAB = ["你", "我", "是", "誰", "？", "∎", "a", "b"]


def _save(d: Path, vocab=VOCAB, with_tokenizer=True):
    tok = train.WordTokenizer(vocab=vocab)
    m = train.GPTMini(vocab_size=len(vocab), d_model=8, d_ff=8, num_heads=2,
                      num_layers=1, max_seq_len=8)
    m.save(str(d / "model_weights.json"), tokenizer=tok if with_tokenizer else None)
    train.save_vocab(tok, d / "tokenizer_vocab.json")
    return m, tok


class CheckpointVocabTest(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self._corpus = train.QA_CORPUS
        train.QA_CORPUS = self.d / "no-such-corpus.jsonl"   # loading must not need it

    def tearDown(self):
        train.QA_CORPUS = self._corpus
        shutil.rmtree(self.d, ignore_errors=True)

    def test_complete_checkpoint_loads_without_corpus(self):
        _save(self.d)
        model, tok = train.load_checkpoint(self.d)
        self.assertEqual(tok.encode("你"), [0])
        self.assertEqual(model.vocab_size, len(VOCAB))

    def test_swapped_ids_raise(self):
        _save(self.d)
        swapped = ["我", "你"] + VOCAB[2:]                  # same size, 你 now 1
        (self.d / "tokenizer_vocab.json").write_text(
            json.dumps({"name": "WordTokenizer", "vocab": swapped}, ensure_ascii=False),
            encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not match"):
            train.load_checkpoint(self.d)

    def test_missing_vocab_gives_guidance(self):
        _save(self.d)
        (self.d / "tokenizer_vocab.json").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "tokenizer_vocab.json"):
            train.load_checkpoint(self.d)

    def test_legacy_weights_size_checked_with_warning(self):
        _save(self.d, with_tokenizer=False)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _, tok = train.load_checkpoint(self.d)
        self.assertEqual(tok.encode("你"), [0])
        self.assertTrue(any("fingerprint" in str(x.message) for x in w))
        (self.d / "tokenizer_vocab.json").write_text(
            json.dumps({"name": "WordTokenizer", "vocab": VOCAB[:-1]}), encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaisesRegex(ValueError, "vocab size"):
                train.load_checkpoint(self.d)

    def test_fingerprint_roundtrip(self):
        m, tok = _save(self.d)
        state = json.loads((self.d / "model_weights.json").read_text(encoding="utf-8"))
        self.assertEqual(state["tokenizer"]["fingerprint"], train.vocab_fingerprint(tok))
        self.assertNotEqual(train.vocab_fingerprint(tok),
                            train.vocab_fingerprint(train.WordTokenizer(vocab=VOCAB[::-1])))

    def test_web_chat_does_not_rebuild_from_corpus(self):
        import web_chat
        _save(self.d)
        (self.d / "tokenizer_vocab.json").unlink()
        old = web_chat.MODEL_DIR, web_chat._MODEL, web_chat._TOK
        try:
            web_chat.MODEL_DIR, web_chat._MODEL, web_chat._TOK = self.d, None, None
            with self.assertRaises(FileNotFoundError):
                web_chat._load_model()
        finally:
            web_chat.MODEL_DIR, web_chat._MODEL, web_chat._TOK = old

    def test_entry_points_use_the_loader(self):
        import eval as ev
        import eval_multiturn
        import eval_multiturn_v2
        import fluency
        import tools_freewrite
        import web_chat
        for fn in (ev.main, eval_multiturn.main, eval_multiturn_v2.main,
                   web_chat._load_model, train._load_for_inference,
                   fluency.sample,
                   tools_freewrite.samples):
            if fn is None:
                continue
            src = inspect.getsource(fn)
            self.assertIn("load_checkpoint(", src, fn.__qualname__)
            self.assertNotIn("make_tokenizer(", src, fn.__qualname__)
            self.assertNotIn("WordTokenizer(texts)", src, fn.__qualname__)


if __name__ == "__main__":
    unittest.main()
