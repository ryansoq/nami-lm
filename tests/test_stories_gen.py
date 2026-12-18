"""stories_gen.py: stage-0 stories + everyday sentences (2026-12-18).

Pins: deterministic output, no unfilled slots, length windows, every
character inside the frozen vocab, no exam question as a clause, the
skeleton cap, and the 64-token trainer windows (endings and EOS kept).
"""
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import stories_gen as g  # noqa: E402
import stories_seed  # noqa: E402

VOCAB = ROOT / "runs" / "stage1" / "tokenizer_vocab.json"


class TestGenerate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = g.load_vocab(VOCAB)
        cls.stories, cls.st = g.generate("stories", 600, 7, cls.vocab)
        cls.everyday, cls.et = g.generate("everyday", 600, 7, cls.vocab)

    def test_deterministic(self):
        again, _ = g.generate("stories", 600, 7, self.vocab)
        self.assertEqual([r["text"] for r in again], [r["text"] for r in self.stories])
        other, _ = g.generate("stories", 600, 8, self.vocab)
        self.assertNotEqual([r["text"] for r in other], [r["text"] for r in self.stories])

    def test_counts_unique_and_filled(self):
        for rows in (self.stories, self.everyday):
            self.assertEqual(len(rows), 600)
            texts = [r["text"] for r in rows]
            self.assertEqual(len(set(texts)), len(texts))
            for t in texts:
                self.assertNotRegex(t, r"[{}]")
                self.assertNotIn("，，", t)
                self.assertTrue(t.endswith(("。", "！", "？", "」")), t)

    def test_lengths(self):
        for r in self.stories:
            if not r["src"].endswith("seed"):
                self.assertTrue(g.STORY_LEN[0] <= len(r["text"]) <= g.STORY_LEN[1], r["text"])
        for r in self.everyday:
            if not r["src"].endswith("seed"):
                self.assertLessEqual(len(r["text"]), g.WINDOW - 1, r["text"])

    def test_skeleton_cap(self):
        skel = [g.skeleton(r["text"]) for r in self.stories if not r["src"].endswith("seed")]
        self.assertEqual(len(skel), len(set(skel)))
        self.assertEqual(g.skeleton("小明肚子餓了，就去吃飯。"), g.skeleton("小美肚子餓了，就去吃飯。"))

    def test_no_exam_clause(self):
        banned = g.exam_clauses()
        if not banned:
            self.skipTest("exam bank not importable")
        rows, _ = g.generate("stories", 300, 3, self.vocab, banned)
        for r in rows:
            clauses = {c.strip() for c in re.split(r"[。？！，「」：]", r["text"]) if c.strip()}
            self.assertFalse(clauses & banned, r["text"])

    @unittest.skipUnless(VOCAB.exists(), "runs/stage1 vocab not present")
    def test_sources_inside_vocab(self):
        vocab = set(json.loads(VOCAB.read_text(encoding="utf-8"))["vocab"])
        for name in ("stories_lexicon.py", "everyday_lexicon.py", "stories_seed.py", "stories_gen.py"):
            src = (ROOT / name).read_text(encoding="utf-8")
            text = "".join(re.findall(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]", src))
            self.assertEqual("".join(sorted({c for c in text if c not in vocab})), "", name)
        self.assertEqual(self.st["oov_lines"], 0)
        self.assertEqual(self.et["oov_lines"], 0)

    def test_seeds_included_once(self):
        texts = [r["text"] for r in self.stories]
        for s in stories_seed.STORIES[:5]:
            self.assertEqual(texts.count(s), 1)


class TestWindows(unittest.TestCase):
    def test_short_story_is_one_row(self):
        self.assertEqual(g.windows("小狗肚子餓了，就去吃飯。"), ["小狗肚子餓了，就去吃飯。"])

    def test_long_story_keeps_every_sentence_and_the_end(self):
        stories, _ = g.generate("stories", 400, 11)
        for r in stories:
            t = r["text"]
            rows = g.windows(t)
            for row in rows[:-1]:
                self.assertEqual(len(row), g.WINDOW)       # EOS gets cut by train.py
            self.assertLessEqual(len(rows[-1]), g.WINDOW - 1 if len(t) >= g.WINDOW else g.WINDOW)
            self.assertTrue(t.endswith(rows[-1]))           # the real ending keeps EOS
            for s in g.split_sentences(t):
                if len(s) <= g.WINDOW - 1:
                    self.assertTrue(any(s in row for row in rows), (s, rows))

    def test_trainer_rows_fit_window(self):
        s, _ = g.generate("stories", 100, 5)
        e, _ = g.generate("everyday", 100, 5)
        for r in g.trainer_rows(s, e, 1):
            self.assertLessEqual(len(r["text"]), g.WINDOW)
            self.assertIn("src", r)


class TestDiversity(unittest.TestCase):
    def test_near_dup(self):
        self.assertEqual(g.near_dup_rate(["小狗在公園裡玩球，玩得好開心。"] * 3), 1.0)
        self.assertEqual(g.near_dup_rate(["小狗在公園裡玩球。", "海龜在沙灘上生蛋。", "雨停了，天上有彩虹。"]), 0.0)

    def test_distinct_ngram(self):
        self.assertEqual(g.distinct_ngram_ratio(["一二三四"]), 1.0)
        self.assertEqual(g.distinct_ngram_ratio(["一二三", "一二三"]), 0.5)


if __name__ == "__main__":
    unittest.main()
