"""Nightly cool-down between train.py and eval.py (2026-12-18).

The 12/18 04:34 crash came in eval.py right after 90 min of GPU training, so
nightly idles --cooldown-min minutes (default 5) before the eval chain.
"""
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nightly  # noqa: E402


class CoolDown(unittest.TestCase):
    def test_default_is_five_minutes(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NAMI_COOLDOWN_MIN", None)
            self.assertEqual(nightly.cooldown_default(), 5.0)

    def test_env_override_and_bad_values(self):
        for val, want in (("0", 0.0), ("2.5", 2.5), ("abc", 5.0), ("-1", 5.0)):
            with mock.patch.dict(os.environ, {"NAMI_COOLDOWN_MIN": val}):
                self.assertEqual(nightly.cooldown_default(), want, val)

    def test_sleeps_minutes_times_sixty_and_logs_temps(self):
        slept, log = [], io.StringIO()
        secs = nightly.cooldown(5, log, sleep=slept.append, temps=lambda: "T,80,40")
        self.assertEqual(slept, [300.0])
        self.assertEqual(secs, 300.0)
        self.assertIn("cool-down 5 min", log.getvalue())
        self.assertEqual(log.getvalue().count("T,80,40"), 2)  # before and after

    def test_zero_is_off(self):
        slept, log = [], io.StringIO()
        self.assertEqual(nightly.cooldown(0, log, sleep=slept.append), 0.0)
        self.assertEqual(slept, [])
        self.assertIn("off", log.getvalue())

    def test_last_temps(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "temps.csv"
            self.assertEqual(nightly.last_temps(p), "")  # missing file
            p.write_text("time,cpu\n2026-12-18T04:30,81\n2026-12-18T04:31,83\n",
                         encoding="utf-8")
            self.assertEqual(nightly.last_temps(p), "2026-12-18T04:31,83")


class CoolDownOrder(unittest.TestCase):
    """run(): train() → cool-down → eval.py, in that order."""

    def test_cooldown_between_train_and_eval(self):
        calls = []

        class Stop(Exception):
            pass

        def fake_train(a, log, env, log_path, result):
            calls.append("train")
            return None

        def fake_run(cmd, **kw):
            calls.append(cmd[2])
            raise Stop  # stop the chain at eval.py

        def fake_cooldown(minutes, log):
            calls.append(("cooldown", minutes))

        a = SimpleNamespace(no_synth=True, stage1_dir=None, budget_min=1,
                            cooldown_min=5.0)
        with tempfile.TemporaryDirectory() as d:
            corpus = Path(d) / "c.jsonl"
            corpus.write_text("{}\n", encoding="utf-8")
            result = {}
            with mock.patch.object(nightly, "train", fake_train), \
                    mock.patch.object(nightly, "CORPUS", corpus), \
                    mock.patch.object(nightly, "cooldown", fake_cooldown), \
                    mock.patch.object(subprocess, "run", fake_run):
                with self.assertRaises(Stop):
                    nightly.run(a, result, {}, Path(d) / "n.log", 0)
        self.assertEqual(calls, ["train", ("cooldown", 5.0), "eval.py"])
        self.assertEqual(result["cooldown_min"], 5.0)

    def test_cli_flag(self):
        self.assertEqual(nightly.parser().parse_args(["--cooldown-min", "0"]).cooldown_min, 0.0)
        self.assertEqual(nightly.parser().parse_args([]).cooldown_min,
                         nightly.cooldown_default())


if __name__ == "__main__":
    unittest.main()
