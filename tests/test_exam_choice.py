"""exam.py --choice: option log-likelihood exam (2026-12-18)."""
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import exam  # noqa: E402
import exam_choice_items  # noqa: E402

BEST = ROOT / "runs" / "best"


class FakeModel:
    """Logits that make token t+1 follow token t with probability ~1."""
    max_seq_len = 8
    vocab = 5

    def __init__(self):
        self.seen = []

    def forward(self, ids):
        self.seen.append(list(ids))
        out = np.zeros((len(ids), self.vocab))
        for i, t in enumerate(ids):
            out[i, (t + 1) % self.vocab] = 50.0
        return SimpleNamespace(data=out)


class OptionLogp(unittest.TestCase):
    def test_likely_vs_unlikely(self):
        m = FakeModel()
        mean, s, n = exam.option_logp(m, [0, 1], [2, 3])  # follows the chain
        self.assertEqual(n, 2)
        self.assertAlmostEqual(mean, 0.0, places=6)
        self.assertAlmostEqual(s, 2 * mean)
        bad_mean, bad_s, _ = exam.option_logp(m, [0, 1], [4, 4])
        self.assertLess(bad_mean, -40)
        self.assertLess(bad_s, s)

    def test_exact_value_uniform(self):
        class Uniform(FakeModel):
            def forward(self, ids):
                return SimpleNamespace(data=np.zeros((len(ids), self.vocab)))
        mean, s, n = exam.option_logp(Uniform(), [1, 2, 3], [0, 4, 1])
        self.assertAlmostEqual(mean, -np.log(5))
        self.assertAlmostEqual(s, -3 * np.log(5))

    def test_prompt_cut_from_left_to_fit_context(self):
        m = FakeModel()
        exam.option_logp(m, list(range(10)), [1, 2, 3])
        # 8 - 3 = 5 prompt tokens kept (the tail), forward sees ids[:-1]
        self.assertEqual(m.seen[-1], [5, 6, 7, 8, 9, 1, 2])


class Distractors(unittest.TestCase):
    GOLD = {"q1": "七天。", "q2": "八隻。", "q3": "八隻。", "q4": "藍色。", "q5": "牛。"}
    KWS = {"q1": ["七"], "q2": ["八"], "q3": ["八"], "q4": ["藍"], "q5": ["牛"]}

    def test_excludes_own_answer_and_keyword_hits(self):
        for seed in range(20):
            ds = exam.choice_distractors("q2", self.GOLD, self.KWS, list(self.GOLD),
                                         random.Random(seed))
            self.assertEqual(len(ds), 2)
            self.assertEqual(len(set(ds)), 2)
            self.assertNotIn("八隻。", ds)  # q3 shares q2's gold answer

    def test_fallback_when_pool_too_small(self):
        ds = exam.choice_distractors("q2", self.GOLD, self.KWS, ["q2", "q3"],
                                     random.Random(0), fallback=list(self.GOLD))
        self.assertEqual(len(ds), 2)
        with self.assertRaises(ValueError):
            exam.choice_distractors("q2", self.GOLD, self.KWS, ["q2", "q3"],
                                    random.Random(0))

    def test_deterministic(self):
        a = exam.choice_distractors("q1", self.GOLD, self.KWS, list(self.GOLD), random.Random(3))
        b = exam.choice_distractors("q1", self.GOLD, self.KWS, list(self.GOLD), random.Random(3))
        self.assertEqual(a, b)

    def test_gold_must_strictly_win(self):
        self.assertEqual(exam._argmax0([-1.0, -2.0, -3.0]), 1)
        self.assertEqual(exam._argmax0([-2.0, -1.0, -3.0]), 0)
        self.assertEqual(exam._argmax0([-1.0, -1.0, -3.0]), 0)  # a tie is not a win


class Items(unittest.TestCase):
    def test_fifty_items_all_in_exam_v2_and_gold_hits(self):
        for full in (False, True):
            items = exam.choice_items(full)
            self.assertEqual(len(items), 50)
            kinds = [k for _, _, _, k in items]
            self.assertEqual({k: kinds.count(k) for k in exam.CHOICE_KINDS},
                             {"para": 20, "everyday": 12, "reason": 6, "ocean": 6, "unknown": 6})
            for q, a, kws, _ in items:
                self.assertTrue(exam.hit_v2(a, kws), (q, a, kws))

    def test_full_only_rephrases_known_items(self):
        self.assertTrue(set(exam_choice_items.FULL) <= set(exam_choice_items.GOLD))

    def test_every_item_has_two_distractors(self):
        items = exam.choice_items()
        gold = {q: a for q, a, _, _ in items}
        kws = {q: k for q, _, k, _ in items}
        kind = {q: k for q, _, _, k in items}
        rng = random.Random(0)
        for q in gold:
            same = [o for o in gold if kind[o] == kind[q]]
            for pool in (list(gold), same):
                ds = exam.choice_distractors(q, gold, kws, pool, rng, fallback=list(gold))
                self.assertEqual(len(ds), 2)
                for d in ds:
                    self.assertFalse(exam.hit_v2(d, kws[q]), (q, d))


@unittest.skipUnless((BEST / "model_weights.json").exists(), "no runs/best checkpoint")
class OnBest(unittest.TestCase):
    """Real checkpoint, CPU, likelihood only (no generation): a few seconds."""

    def test_score_choice(self):
        import contextlib
        import io
        import warnings
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            r = exam.score_choice(BEST, quiet=True, gen=False)
        self.assertEqual(r["choice_all"], 50)
        self.assertEqual(sum(v["n"] for v in r["by_kind"].values()), 50)
        self.assertNotIn("know_say", r)
        for row in r["rows"]:
            for mode in ("any", "same"):
                self.assertEqual(len(row[mode]["opts"]), 3)
                self.assertEqual(row[mode]["opts"][0], row["gold"])
                self.assertTrue(all(x <= 0 for x in row[mode]["norm"]))
        # 12/18: runs/best ranks the taught answer first on 19/20 para items;
        # any trained checkpoint should be well above chance (~7) on para.
        self.assertGreater(r["by_kind"]["para"]["any_norm"], 10)


if __name__ == "__main__":
    unittest.main()
