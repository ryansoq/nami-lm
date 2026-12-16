#!/usr/bin/env python3
"""Corpus guards (2026-12-16): exam v2 stays out of the training data, and no
private row (privacy.py) is in the corpus files.

    python -m unittest discover -s tests
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import exam  # noqa: E402
import privacy  # noqa: E402


class ExamV2HeldOut(unittest.TestCase):
    def test_no_overlap_with_training_data(self):
        """Same check as `python exam.py --v2 --check`."""
        hits = exam.overlap_v2()
        self.assertEqual(hits, [], "exam v2 items found in training data: "
                         + "; ".join(f"{q!r}~{t!r}" for q, t, _ in hits[:10]))

    def test_v2_collides_matches_check(self):
        import exam2_items
        q = exam2_items.all_items()[0][0]
        self.assertTrue(exam.v2_collides(q))
        self.assertTrue(exam.v2_collides(q.rstrip("？?") + "呢"))  # near-duplicate
        self.assertFalse(exam.v2_collides("早上起床先喝一杯溫水。"))


class ExamV1HeldOut(unittest.TestCase):
    def test_holdout_collides_normalises(self):
        # both slipped into every corpus before 2026-12-16 (exact-key match only)
        self.assertTrue(exam.holdout_collides("謝謝你"))
        self.assertTrue(exam.holdout_collides("Ryan是做什麼的？？"))
        for h in exam.HOLDOUT:
            self.assertTrue(exam.holdout_collides(h), h)
        self.assertFalse(exam.holdout_collides("早上起床先喝一杯溫水。"))


class Privacy(unittest.TestCase):
    def test_patterns(self):
        for t in ("Ryan 的生日？ → 答案在 .secrets/ryan-auth.json",
                  "Ryan出生在哪", "存 .secrets/telegram.json",
                  "kaspa:qzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz0"):
            self.assertTrue(privacy.is_private(t), t)
        for t in ("Ryan 是工程師", "祝你生日快樂。", "Nami的生日？",
                  "secrets 700/600 權限"):
            self.assertFalse(privacy.is_private(t), t)

    def test_corpus_files_clean(self):
        for f in [ROOT / "data" / "phase0_qa.jsonl", *ROOT.glob("runs/*/phase0_qa.jsonl")]:
            if not f.exists():
                continue
            with open(f, encoding="utf-8") as fh:
                bad = [n for n, line in enumerate(fh, 1)
                       if line.strip() and privacy.row_is_private(json.loads(line))]
            self.assertEqual(bad, [], f"{f}: private rows at lines {bad[:10]}")


if __name__ == "__main__":
    unittest.main()
