#!/usr/bin/env python3
"""dashboard.py: reads history + logs + experiments into one HTML page.

    python -m unittest tests.test_dashboard
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import dashboard as D  # noqa: E402

LOG = """📐 cosine target: 60 epochs
  ep    0 | loss=5.3554 | bpb=2.8038 | lr=0.00100 | 9.3s
  ep   10 | loss=1.9111 | bpb=1.0006 | lr=0.00191 | 137.3s
  ep   20 | loss=0.7101 | bpb=0.3718 | lr=0.00156 | 278.4s
⏱️  Total: 300.0s | loss=0.7000 | bpb=0.3700
"""


class Dashboard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        r = Path(self.tmp.name)
        (r / "runs").mkdir()
        (r / "logs").mkdir()
        (r / "logs" / "nightly-1.log").write_text(LOG, encoding="utf-8")
        hist = [{"ts": "2026-12-16 01:00", "label": "exp-a</script><b>", "log": "logs\\nightly-1.log",
                 "verdict": "KEEP", "exam_new": [100, 122], "exam_new_holdout": [9, 13],
                 "stable_total": 45, "stable_all": 47, "strict_total": 46, "all_total": 51,
                 "bpb": 0.37, "loss": 0.7, "epochs": 21, "minutes": 6, "fluency_new": 61.5},
                {"ts": "2026-12-16 02:00", "label": "exp-b", "verdict": "REVERT",
                 "exam2_new": [300, 420], "epochs": 5, "minutes": 3}]
        (r / "runs" / "history.jsonl").write_text(
            "\n".join(json.dumps(h, ensure_ascii=False) for h in hist) + "\nnot json\n",
            encoding="utf-8")
        exps = [{"timestamp": "2026-12-16 01:05:00", "epochs": 21, "elapsed_s": 300.0,
                 "final_loss": 0.7, "final_bpb": 0.37, "config": {"params": 1000}},
                {"timestamp": "2026-12-16 05:00:00", "epochs": 10, "elapsed_s": 50.0,
                 "final_loss": 1.0, "final_bpb": 0.5, "config": {"params": 2000}}]
        (r / "experiments.jsonl").write_text(
            "\n".join(json.dumps(e) for e in exps), encoding="utf-8")
        self.root = r

    def tearDown(self):
        self.tmp.cleanup()

    def test_collect(self):
        d = D.collect(self.root)
        runs = d["runs"]
        self.assertEqual([r["label"][:5] for r in runs], ["exp-a", "exp-b", "train"])
        a, b, t = runs
        self.assertEqual(a["curve"], [[0, 5.3554, 2.8038], [10, 1.9111, 1.0006], [20, 0.7101, 0.3718]])
        self.assertAlmostEqual(a["sec_per_epoch"], (278.4 - 9.3) / 20, places=2)
        self.assertEqual((a["exam"], a["exam_all"], a["holdout"], a["fluency"]), (100, 122, 9, 61.5))
        self.assertEqual(a["params"], 1000)  # matched experiments row
        self.assertEqual((b["exam2"], b["exam2_all"], b["curve"]), (300, 420, []))
        self.assertTrue(t.get("train_only"))
        self.assertEqual(t["sec_per_epoch"], 5.0)

    def test_render_is_self_contained(self):
        page = D.render(D.collect(self.root))
        self.assertNotIn("__DATA__", page)
        self.assertNotIn("http://", page.replace("http://www.w3.org/2000/svg", ""))
        self.assertNotIn("https://", page)
        self.assertNotIn("exp-a</script>", page)  # label cannot close the script
        self.assertEqual(page.count("</script>"), 1)

    def test_empty_root(self):
        with tempfile.TemporaryDirectory() as e:
            page = D.render(D.collect(Path(e)))
            self.assertIn('"runs": []', page)


if __name__ == "__main__":
    unittest.main()
