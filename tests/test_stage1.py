"""Nightly fine-tunes from a fixed kids stage-1 checkpoint (2026-12-17, E7).

The 03:00 nightly starts from runs/stage1/ (the E7 two-stage stage-1 weights,
pretrained on the fzmnm kid dialogues) and fine-tunes on the synthesised QA
corpus. These tests pin the three things that must hold:
  * the stage-1 weights are really loaded (env + the train.py log line);
  * the frozen vocab is runs/best's, and corpus rows it cannot encode are
    dropped instead of silently losing characters;
  * the kids data never enters the QA corpus.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import nightly  # noqa: E402

STAGE1 = ROOT / "runs" / "stage1"
BEST = ROOT / "runs" / "best"
KIDS = Path("D:/Nami/memory/nami-lm-corpus-staging/fzmnm-kids/kids_qa.jsonl")


def vocab_of(path: Path) -> list:
    return json.loads(path.read_text(encoding="utf-8"))["vocab"]


class Stage1Env(unittest.TestCase):
    def test_env_points_at_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "model_weights.json").write_text("{}", encoding="utf-8")
            (d / "tokenizer_vocab.json").write_text('{"vocab": ["a"]}', encoding="utf-8")
            env = nightly.stage1_env(d, {"NAMI_CORPUS": "kids.jsonl", "X": "1"})
            self.assertEqual(env["NAMI_INIT"], str(d / "model_weights.json"))
            self.assertEqual(env["NAMI_VOCAB"], str(d / "tokenizer_vocab.json"))
            self.assertEqual(env["NAMI_LR"], nightly.STAGE1_LR)
            self.assertEqual(env["X"], "1")
            # kids data never mixed in: an inherited NAMI_CORPUS is dropped
            self.assertNotIn("NAMI_CORPUS", env)

    def test_explicit_lr_kept(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for f in ("model_weights.json", "tokenizer_vocab.json"):
                (d / f).write_text("{}", encoding="utf-8")
            self.assertEqual(nightly.stage1_env(d, {"NAMI_LR": "0.0005"})["NAMI_LR"], "0.0005")

    def test_missing_checkpoint_fails(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                nightly.stage1_env(Path(d), {})

    def test_init_line_required(self):
        w = STAGE1 / "model_weights.json"
        self.assertTrue(nightly.init_was_loaded(f"x\n🔁 init from {w}\n📊 Params", w))
        self.assertFalse(nightly.init_was_loaded("📊 Params: 1,329,536", w))
        self.assertFalse(nightly.init_was_loaded("🔁 init from C:/other/model_weights.json", w))

    def test_cosine_default(self):
        self.assertEqual(nightly.cosine_for(None, True), nightly.STAGE1_COSINE)
        self.assertEqual(nightly.cosine_for(None, False), 60)
        self.assertEqual(nightly.cosine_for(45, True), 45)

    def test_cmd_sets_size_not_stage1(self):
        # 2026-12-23: the stage-1 dir comes from the NAMI_SIZE preset; a
        # NAMI_STAGE1 / NAMI_NGC default here would override it.
        cmd = (ROOT / "nightly.cmd").read_text(encoding="utf-8")
        self.assertIn("set NAMI_SIZE=5p5m", cmd)
        for var in ("NAMI_STAGE1", "NAMI_NGC", "NAMI_TRAIN_EPOCHS"):
            self.assertNotIn(f"set {var}=", cmd)


class FrozenVocab(unittest.TestCase):
    def test_filter_drops_rows_with_unknown_tokens(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.jsonl"
            rows = [{"q": "你好", "a": "好"}, {"q": "你好", "a": "龘"},
                    {"text": "你好。"}, {"text": "Kaspa"}, {"q": "12", "a": "好"}]
            p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                         encoding="utf-8")
            vocab = ["你", "好", "。", "？", "∎", "12"]
            kept, dropped, ex = nightly.filter_to_vocab(p, vocab)
            self.assertEqual((kept, dropped), (3, 2))
            left = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(left, [rows[0], rows[2], rows[4]])
            self.assertIn("龘", "".join(ex))

    @unittest.skipUnless((STAGE1 / "tokenizer_vocab.json").exists()
                         and (BEST / "tokenizer_vocab.json").exists(), "no checkpoints")
    def test_stage1_vocab_is_best_vocab(self):
        self.assertEqual(vocab_of(STAGE1 / "tokenizer_vocab.json"),
                         vocab_of(BEST / "tokenizer_vocab.json"))

    @unittest.skipUnless((STAGE1 / "model_weights.json").exists(), "no stage-1 checkpoint")
    def test_stage1_weights_match_vocab(self):
        from train import GPTMini
        m = GPTMini.load(str(STAGE1 / "model_weights.json"))
        self.assertEqual(m.vocab_size, len(vocab_of(STAGE1 / "tokenizer_vocab.json")))
        self.assertEqual((m.d_model, m.num_heads, m.num_layers), (128, 8, 4))


class KidsNotInQA(unittest.TestCase):
    def test_corpus_sources_never_read_staging(self):
        for f in ("synthesize_qa.py", "corpus_files.py", "train.py", "nightly.py"):
            self.assertNotIn("nami-lm-corpus-staging",
                             (ROOT / f).read_text(encoding="utf-8"), f)

    @unittest.skipUnless(KIDS.exists(), "no kids staging data")
    def test_no_kids_pair_in_qa_corpora(self):
        kids = set()
        for line in KIDS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                kids.add((r["q"], r["a"]))
        for f in [ROOT / "data" / "phase0_qa.jsonl", *ROOT.glob("runs/*/phase0_qa.jsonl")]:
            if not f.exists():
                continue
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                self.assertNotIn("fzmnm", str(r.get("src", "")), f)
                self.assertNotIn((r.get("q"), r.get("a")), kids, f)


if __name__ == "__main__":
    unittest.main()
