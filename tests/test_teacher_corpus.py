#!/usr/bin/env python3
"""Opt-in teacher data (2026-12-16): NAMI_TEACHER=1 switches
teacher-qa-2026-12-16.jsonl into the corpus; off by default, and never an
exam v1 item.

    python -m unittest discover -s tests
"""
import json
import re
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import corpus_files  # noqa: E402
import exam  # noqa: E402

NAME = "teacher-qa-2026-12-16.jsonl"


class Loader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dir = self.root / "memory" / "nami-lm-corpus"
        self.dir.mkdir(parents=True)
        rows = [{"q": "為什麼會下雨？", "reason": "雲裡的水滴太重。", "a": "因為水滴太重，所以掉下來。"},
                {"q": "  ", "a": "空的問題"},
                {"a": "沒有問題欄位"}]
        (self.dir / NAME).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\nnot json\n\n",
            encoding="utf-8")
        (self.dir / "teacher-qa-2026-12-15.jsonl").write_text(
            json.dumps({"q": "妳好", "a": "你好！"}, ensure_ascii=False) + "\n", encoding="utf-8")
        (self.dir / "daily.txt").write_text("早安。\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def names(self, **kw):
        return [p.name for p in corpus_files.curated_files(self.dir, **kw)]

    def test_off_by_default(self):
        self.assertEqual(self.names(env={}), ["teacher-qa-2026-12-15.jsonl"])
        self.assertEqual(self.names(env={"NAMI_TEACHER": "0"}), ["teacher-qa-2026-12-15.jsonl"])

    def test_switch_on(self):
        self.assertEqual(self.names(env={"NAMI_TEACHER": "1"}),
                         ["teacher-qa-2026-12-15.jsonl", NAME])

    def test_opt_in_false_ignores_switch(self):
        self.assertEqual(self.names(env={"NAMI_TEACHER": "1"}, opt_in=False),
                         ["teacher-qa-2026-12-15.jsonl"])

    def test_pattern(self):
        self.assertEqual(self.names(pattern="*.txt", env={}), ["daily.txt"])

    def test_read_qa_drops_reason_and_counts_bad_rows(self):
        pairs, bad = corpus_files.read_qa(self.dir / NAME)
        self.assertEqual(pairs, [("為什麼會下雨？", "因為水滴太重，所以掉下來。")])
        self.assertEqual(bad, 3)

    def test_exam_never_reads_opt_in(self):
        import os
        old = os.environ.get("NAMI_TEACHER")
        os.environ["NAMI_TEACHER"] = "1"
        try:
            self.assertEqual(exam.teacher_rows(self.root), [("妳好", "你好！")])
        finally:
            if old is None:
                del os.environ["NAMI_TEACHER"]
            else:
                os.environ["NAMI_TEACHER"] = old


class RealFile(unittest.TestCase):
    """The teacher file itself, when this machine has it."""

    def setUp(self):
        root = exam.clawd_root()
        self.path = root / "memory" / "nami-lm-corpus" / NAME if root else None
        if not (self.path and self.path.exists()):
            self.skipTest(f"{NAME} not on this machine")
        self.rows = [json.loads(line) for line in
                     self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_shape(self):
        self.assertGreaterEqual(len(self.rows), 300)
        qs = [r["q"] for r in self.rows]
        self.assertEqual(len(qs), len(set(qs)), "duplicate questions")
        by_answer = defaultdict(int)
        for r in self.rows:
            for k in ("q", "reason", "a"):
                self.assertIsInstance(r.get(k), str, r)
                self.assertTrue(r[k].strip(), r)
            self.assertLess(len(r["a"]), 40, r)
            self.assertTrue(r["a"].endswith(("。", "！", "？")), r)
            self.assertTrue(r["reason"].endswith(("。", "！", "？")), r)
            by_answer[r["a"]] += 1
        self.assertTrue(all(n == 3 for n in by_answer.values()),
                        "each topic should have exactly 3 phrasings")

    def test_no_private_data(self):
        bad = re.compile(r"Ryan|ryansoq|@\w|kaspa:|[A-Za-z]:[\\/]|\.secrets|\.json|password|密碼",
                         re.IGNORECASE)
        for r in self.rows:
            self.assertFalse(bad.search(r["q"] + r["reason"] + r["a"]), r)

    def test_no_exam_v1_overlap(self):
        v1 = {exam._norm(q) for q, _ in exam.FIXED} | exam.holdout()
        v1 |= {exam._norm(q) for q, _ in exam.teacher_rows()}
        hits = [r["q"] for r in self.rows if exam._norm(r["q"]) in v1]
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
