#!/usr/bin/env python3
"""fluency.py: reference LM, metrics, score formula, seeded CPU sampling.

    python -m unittest tests.test_fluency        (or: python tests/test_fluency.py)

The synthetic tests need nothing but numpy. The sampling test needs
numpy-grad (train.py) and is skipped without it; the real-data test needs
data/tinystories_zh/stories_zh_tw.jsonl (or $NAMI_DATA_DIR) and is skipped
without it.
"""
import io
import json
import math
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import fluency as F  # noqa: E402

SUBJ = ["小明", "小華", "媽媽", "爸爸", "老師", "小貓", "小狗", "奶奶"]
VERB = ["走到", "跑去", "看見", "想起", "找到", "畫了", "拿著", "喜歡"]
OBJ = ["公園", "學校", "大樹", "花園", "河邊", "書包", "蘋果", "小船"]
TAIL = ["很開心。", "笑了起來。", "覺得很好玩。", "說了一聲謝謝。", "慢慢地回家了。"]


def synthetic_corpus(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return [f"{rng.choice(SUBJ)}{rng.choice(VERB)}{rng.choice(OBJ)}，{rng.choice(TAIL)}"
            for _ in range(n)]


class ReferenceLM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lm = F.CharKN(synthetic_corpus(2000, 0))

    def test_distribution_sums_to_one(self):
        chars = sorted(self.lm.vocab)
        for ctx in ("", "小明", "小明走到公", "沒見過的上下文"):
            total = sum(self.lm.prob(ctx, c) for c in chars)
            total += self.lm.prob(ctx, "龘")  # the one unknown-char slot
            self.assertAlmostEqual(total, 1.0, places=6, msg=ctx)

    def test_seen_continuation_beats_unseen(self):
        self.assertGreater(self.lm.prob("小明走到公", "園"), self.lm.prob("小明走到公", "貓"))
        self.assertGreater(self.lm.prob("", "小"), self.lm.prob("", "龘"))

    def test_real_scores_high_shuffled_low(self):
        held = [F.split_prompt(s) for s in synthetic_corpus(100, 1)]
        rng = random.Random(0)
        shuf = [(p, F.shuffled(c, rng)) for p, c in held]
        real, bad = F.score_samples(self.lm, held), F.score_samples(self.lm, shuf)
        self.assertLess(real["ppl"], bad["ppl"] / 5)
        self.assertGreater(real["fluency"], 80)
        self.assertLess(bad["fluency"], real["fluency"] - 30)

    def test_degenerate_output_scores_low(self):
        loop = [(p, "哈哈哈哈哈哈哈哈哈哈哈哈") for p in F.PROMPTS]
        empty = [(p, "") for p in F.PROMPTS]
        for pairs in (loop, empty):
            self.assertLess(F.score_samples(self.lm, pairs)["fluency"], 40)


class Metrics(unittest.TestCase):
    def test_distinct2(self):
        self.assertEqual(F.distinct2(["abab"]), 2 / 3)
        self.assertEqual(F.distinct2([""]), 0.0)

    def test_rep_rate(self):
        self.assertEqual(F.rep_rate("今天天氣很好"), 0.0)
        self.assertAlmostEqual(F.rep_rate("哈哈哈哈"), 2 / 3)

    def test_ends_sentence(self):
        for s in ("很好。", "真的嗎？", "他說：「好！」", "嗯…"):
            self.assertTrue(F.ends_sentence(s), s)
        for s in ("很好", "，", "", "我們」"):
            self.assertFalse(F.ends_sentence(s), s)

    def test_combine_bounds_and_monotone(self):
        best = F.combine(F.PPL_GOOD, 1.0, 0.0, 1.0)
        worst = F.combine(F.PPL_BAD * 10, 0.0, 1.0, 0.0)
        self.assertEqual(best, 100.0)
        self.assertEqual(worst, 0.0)
        self.assertGreater(F.combine(50, .7, .01, .8), F.combine(500, .7, .01, .8))
        self.assertGreater(F.combine(50, .7, .01, .8), F.combine(50, .7, .2, .8))
        self.assertAlmostEqual(sum(F.WEIGHTS.values()), 1.0)

    def test_prompts_kept_out_of_reference(self):
        texts = ["今天天氣很好。", "我說今天天氣很好。", "小明走到公園。"]
        kept = [t for t in texts if F.keep_sentence(t, [])]
        self.assertEqual(kept, ["我說今天天氣很好。", "小明走到公園。"])
        self.assertFalse(F.keep_sentence("你知道妳是誰嗎", ["妳是誰"]))
        self.assertEqual(F.check(kept), [])
        self.assertEqual(len(F.PROMPTS), 30)
        self.assertEqual(len(set(F.PROMPTS)), 30)


def _numpy_grad_available() -> bool:
    try:
        import train  # noqa: F401
        return True
    except Exception:
        return False


@unittest.skipUnless(_numpy_grad_available(), "numpy-grad not importable")
class Sampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import train
        np.random.seed(0)
        texts = synthetic_corpus(50, 2) + list(F.PROMPTS)
        tok = train.WordTokenizer(texts=[t + F.EOS for t in texts])
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        with redirect_stdout(io.StringIO()):
            train.GPTMini(tok.vocab_size, d_model=16, d_ff=32, num_heads=2,
                          num_layers=1, max_seq_len=32).save(str(d / "model_weights.json"))
        (d / "tokenizer_vocab.json").write_text(
            json.dumps({"name": "WordTokenizer", "vocab": tok.vocab}, ensure_ascii=False),
            encoding="utf-8")
        cls.dir = d

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_sample(self, **kw):
        with redirect_stdout(io.StringIO()):
            return F.sample(self.dir, max_new=8, **kw)

    def test_fixed_seed_is_deterministic(self):
        a, b = self.run_sample(), self.run_sample()
        self.assertEqual(a, b)
        self.assertEqual(len(a), len(F.PROMPTS) * F.N_PER_PROMPT)
        self.assertEqual([p for p, _ in a[::F.N_PER_PROMPT]], list(F.PROMPTS))
        self.assertNotEqual(a, self.run_sample(seed=F.SEED + 1))

    def test_checkpoint_is_scorable(self):
        lm = F.CharKN(synthetic_corpus(500, 3))
        with redirect_stdout(io.StringIO()):
            r = F.score_checkpoint(self.dir, lm, max_new=8)
        self.assertTrue(0 <= r["fluency"] <= 100)
        self.assertTrue(math.isfinite(r["ppl"]))


@unittest.skipUnless((F.data_dir() / "tinystories_zh" / "stories_zh_tw.jsonl").exists(),
                     "TinyStories-zh slice not present")
class RealData(unittest.TestCase):
    def test_sanity_real_vs_shuffled(self):
        r = F.sanity(F.load_reference())
        self.assertGreater(r["real"]["fluency"], 80)
        self.assertLess(r["shuffled"]["fluency"], 45)

    def test_prompts_and_exam_out_of_reference(self):
        self.assertEqual(F.check(), [])


if __name__ == "__main__":
    unittest.main()
