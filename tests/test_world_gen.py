"""world_gen.py: compositional stage-0 sentences, stories and QA (2026-12-20).

Pins: deterministic output, unique and filled rows, length windows, every
character inside the frozen vocab, no exam v1 clause / held-out / v2 question,
true comparisons and sums, the name/number mask cap, and no persona rows in
the teacher paraphrase base.
"""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import stories_gen as SG  # noqa: E402
import world_gen as WG  # noqa: E402
import world_lexicon as W  # noqa: E402

VOCAB = ROOT / "runs" / "stage1" / "tokenizer_vocab.json"


class TestWorldGen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = SG.load_vocab(VOCAB)
        cls.gate = WG.Gate(cls.vocab)
        cls.ev, _ = WG.gen_text("everyday", 800, 7, cls.gate, 0.25, cap=3)
        cls.st, _ = WG.gen_text("stories", 400, 7, cls.gate, 0.25)
        cls.qa, _ = WG.gen_qa(400, 7, cls.gate, "D:/Nami")

    def test_deterministic(self):
        again, _ = WG.gen_text("everyday", 800, 7, WG.Gate(self.vocab), 0.25, cap=3)
        self.assertEqual([r["text"] for r in again], [r["text"] for r in self.ev])
        other, _ = WG.gen_text("everyday", 800, 8, WG.Gate(self.vocab), 0.25, cap=3)
        self.assertNotEqual([r["text"] for r in other], [r["text"] for r in self.ev])

    def test_unique_filled_lengths(self):
        for rows, (lo, hi) in ((self.ev, SG.EVERYDAY_LEN), (self.st, SG.STORY_LEN)):
            self.assertEqual(len(rows), len({r["text"] for r in rows}))
            for r in rows:
                t = r["text"]
                self.assertNotRegex(t, r"[{}]")
                self.assertNotIn("，，", t)
                self.assertTrue(lo <= len(t) <= hi, t)
                self.assertTrue(t.endswith(("。", "！", "？", "」")), t)
        for r in self.qa:
            self.assertLessEqual(len(r["q"]) + len(r["a"]) + 2, SG.WINDOW)

    def test_vocab(self):
        if self.vocab is None:
            self.skipTest("runs/stage1 vocab missing")
        for r in self.ev + self.st + self.qa:
            t = r.get("text") or r["q"] + r["a"]
            self.assertFalse(SG.oov_chars(t, self.vocab), t)

    def test_exam_held_out(self):
        import exam
        v1 = SG.exam_clauses()
        for r in self.ev + self.st:
            clauses = {c.strip() for c in re.split(r"[。？！，「」：]", r["text"]) if c.strip()}
            self.assertFalse(clauses & v1, r["text"])
        for r in self.qa:
            q = r["q"].rstrip("?？")
            self.assertFalse(exam.v2_collides(q), q)
            self.assertFalse(exam.holdout_collides(q), q)
            self.assertNotIn(q, v1)

    def test_compare_true(self):
        import random
        rank = {t[0]: t for t in W.THINGS}
        rng = random.Random(3)
        for _ in range(400):
            s = WG.ev_compare(rng)
            if not s:
                continue
            m = re.fullmatch(r"(\w+?)比(\w+?)(大|小|快|慢|重|輕)。", s)
            if m and m.group(1) in rank and m.group(2) in rank:
                x, y, adj = m.groups()
                idx = {"大": 1, "小": 1, "快": 2, "慢": 2, "重": 3, "輕": 3}[adj]
                bigger = adj in ("大", "快", "重")
                self.assertEqual(rank[x][idx] > rank[y][idx], bigger, s)

    def test_sums_true(self):
        import random
        num = {w: i for i, w in enumerate(W.NUM)}
        rng = random.Random(5)
        pat = re.compile(r"有(\w+?)(\w)\w+，\w+又給了.(\w+?)\2，現在一共有(\w+?)\2。")
        seen = 0
        for _ in range(3000):
            s = WG.ev_count(rng)
            m = pat.search(s)
            if m and m.group(1) in num and m.group(3) in num and m.group(4) in num:
                seen += 1
                self.assertEqual(num[m.group(1)] + num[m.group(3)], num[m.group(4)], s)
        self.assertGreater(seen, 20)

    def test_mask_cap(self):
        self.assertEqual(WG.mask("小明有三顆蘋果。"), WG.mask("小美有五顆蘋果。"))
        from collections import Counter
        c = Counter(WG.mask(r["text"]) for r in self.ev if "v1-" not in r["src"])
        self.assertLessEqual(max(c.values()), 3)

    def test_teacher_base_no_persona(self):
        for q, a, _ in WG.teacher_paraphrases("D:/Nami"):
            self.assertIsNone(WG.PERSONA.search(q + a), q)
            self.assertNotRegex(q + a, r"[A-Za-z]")


if __name__ == "__main__":
    unittest.main()
