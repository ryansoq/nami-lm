#!/usr/bin/env python3
"""idk_qa.py (2026-12-23): the honest-IDK rows stay off the exams,
carry no private matters, and write a curated corpus file the loader reads.

    python -m unittest discover -s tests
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import corpus_files  # noqa: E402
import exam  # noqa: E402
import exam2_items  # noqa: E402
import idk_qa  # noqa: E402
import paraphrase_qa  # noqa: E402

KINDS = {"idk-private", "idk-unseen", "idk-future", "idk-untaught", "idk-nonsense", "know"}
IDK = ("不知道", "看不到", "不確定", "沒辦法", "聽不到", "沒有答案")


class Rows(unittest.TestCase):
    def test_shape(self):
        self.assertGreater(len(idk_qa.ROWS), 150)
        for k, q, a in idk_qa.ROWS:
            self.assertIn(k, KINDS)
            self.assertTrue(q.strip() and a.strip(), (q, a))

    def test_unique_questions(self):
        plains = [exam._plain(q) for _, q, _ in idk_qa.ROWS]
        self.assertEqual(len(plains), len(set(plains)))

    def test_no_exam_v2_question(self):
        v2 = {exam._plain(q) for q, _, _ in exam2_items.all_items()}
        for _, q, _ in idk_qa.ROWS:
            self.assertNotIn(exam._plain(q), v2, q)
            self.assertFalse(exam.v2_collides(q), q)
            self.assertLess(paraphrase_qa.v2_jaccard(q), paraphrase_qa.V2_JACCARD, q)

    def test_no_exam_v1_question(self):
        fixed = {exam._plain(q) for q, _ in exam.FIXED}
        for _, q, _ in idk_qa.ROWS:
            self.assertFalse(exam.holdout_collides(q), q)
            self.assertNotIn(exam._plain(q), fixed, q)

    def test_mostly_honest_idk_with_contrast(self):
        idk = [a for k, _, a in idk_qa.ROWS if k.startswith("idk-")]
        know = [a for k, _, a in idk_qa.ROWS if k == "know"]
        self.assertGreater(len(know), 15)
        self.assertGreater(sum(any(w in a for w in IDK) for a in idk), 0.8 * len(idk))
        self.assertFalse(any(any(w in a for w in IDK) for a in know))

    def test_no_private_questions(self):
        for _, q, _ in idk_qa.ROWS:
            self.assertNotIn("ryan", q.lower(), q)


class Write(unittest.TestCase):
    def test_write_is_a_curated_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "memory" / "nami-lm-corpus").mkdir(parents=True)
            out = idk_qa.write(Path(tmp))
            files = corpus_files.curated_files(out.parent, env={})
            self.assertEqual([p.name for p in files], [idk_qa.NAME])
            pairs, bad = corpus_files.read_qa(out)
            self.assertEqual(bad, 0)
            self.assertEqual(len(pairs), len(idk_qa.ROWS))
            first = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(set(first), {"q", "a", "kind"})


if __name__ == "__main__":
    unittest.main()
