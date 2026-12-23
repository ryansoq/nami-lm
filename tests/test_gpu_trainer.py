"""Nightly GPU trainer (2026-12-19): compiler trainer, GPU lock, 95 C stop,
fallback to train.py (numpy-grad)."""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nightly  # noqa: E402

HDR = "time,cpu_pkg_c,cpu_core_max_c,cpu_w,cpu_load,gpu_core_c,gpu_hot_c,gpu_w,gpu_load\n"


class Defaults(unittest.TestCase):
    def parse(self, argv=(), env=None):
        with mock.patch.dict(os.environ, env or {}, clear=False):
            for k in ("NAMI_TRAINER", "NAMI_TRAIN_EPOCHS", "NAMI_SIZE", "NAMI_NGC", "NAMI_STAGE1"):
                if k not in (env or {}):
                    os.environ.pop(k, None)
            a = nightly.parser().parse_args(list(argv))
        nightly.apply_size(a)
        return a

    def test_compiler_is_default_with_5p5m_qa30(self):
        a = self.parse()
        self.assertEqual(a.trainer, "compiler")
        self.assertEqual((a.size, a.epochs, a.cosine_epochs), ("5p5m", 30, 15))
        self.assertEqual(a.gpu_max_min, 20.0)
        self.assertEqual(a.budget_min, 20)

    def test_1p3m_is_the_old_65_epoch_recipe(self):
        a = self.parse(["--size", "1p3m"])
        self.assertEqual((a.epochs, a.cosine_epochs, a.ngc, a.stage1),
                         (65, 30, Path("D:/ngc-train"), "runs/stage1"))
        self.assertEqual(self.parse(env={"NAMI_SIZE": "1p3m"}).epochs, 65)

    def test_env_overrides(self):
        a = self.parse(env={"NAMI_TRAINER": "numpy", "NAMI_TRAIN_EPOCHS": "30"})
        self.assertEqual((a.trainer, a.epochs), ("numpy", 30))
        a = self.parse(["--size", "1p3m"], env={"NAMI_TRAIN_EPOCHS": "40"})
        self.assertEqual(a.epochs, 40)

    def test_compiler_env_points_at_pinned_checkout(self):
        with tempfile.TemporaryDirectory() as d:
            ngc = Path(d)
            (ngc / ".deps" / "numpy-grad").mkdir(parents=True)
            env = nightly.compiler_env({"X": "1"}, ngc)
            self.assertEqual(env["PYTHONPATH"], str(ngc))
            self.assertEqual(env["NUMPY_GRAD_PATH"], str(ngc / ".deps" / "numpy-grad"))
            self.assertIn("missing", "missing " + (nightly.compiler_problem(ngc) or ""))
            cmd = nightly.compiler_cmd("py", ngc, 65)
            self.assertEqual(cmd[3:6], ["numpy_grad_compiler.nami_train", "--epochs", "65"])


class Hot(unittest.TestCase):
    def _temps(self, d, row):
        p = Path(d) / "temps.csv"
        p.write_text(HDR + "2026-12-19T15:00:00,80,82,50,30,60,66,6,5\n" + row + "\n",
                     encoding="utf-8")
        return p

    def test_cool_is_none_hot_names_the_column(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(nightly.hot(path=self._temps(d, "t,80,94.9,1,1,60,70,1,1")))
            self.assertEqual(nightly.hot(path=self._temps(d, "t,80,90,1,1,60,95,1,1")),
                             "gpu_hot_c=95")
            self.assertEqual(nightly.hot(path=self._temps(d, "t,96,90,1,1,60,70,1,1")),
                             "cpu_pkg_c=96")

    def test_missing_file_is_not_hot(self):
        self.assertIsNone(nightly.hot(path=Path("Z:/no/such/temps.csv")))


class Lock(unittest.TestCase):
    def test_takes_and_releases_even_on_error(self):
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "gpu.lock"
            with self.assertRaises(RuntimeError):
                with nightly.GpuLock(lock, "me"):
                    self.assertIn("me", lock.read_text())
                    raise RuntimeError("boom")
            self.assertFalse(lock.exists())

    def test_waits_for_someone_else_then_times_out_without_deleting(self):
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "gpu.lock"
            lock.write_text("other worker\n")
            g = nightly.GpuLock(lock, "me", wait_min=0.0005, poll=0.01)
            with self.assertRaises(TimeoutError):
                g.__enter__()
            self.assertEqual(lock.read_text(), "other worker\n")

    def test_gets_it_once_released(self):
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "gpu.lock"
            lock.write_text("other\n")
            slept = []

            def sleep(s):
                slept.append(s)
                lock.unlink()
            with nightly.GpuLock(lock, "me", sleep=sleep):
                self.assertIn("me", lock.read_text())
            self.assertEqual(len(slept), 1)
            self.assertFalse(lock.exists())

    def test_does_not_delete_a_lock_that_is_no_longer_ours(self):
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "gpu.lock"
            with nightly.GpuLock(lock, "me"):
                lock.write_text("someone else\n")
            self.assertEqual(lock.read_text(), "someone else\n")


class RunGuarded(unittest.TestCase):
    def _run(self, code, hot_fn=lambda: None, deadline=60):
        with tempfile.TemporaryFile("w+", encoding="utf-8") as log:
            rc, why = nightly.run_guarded([sys.executable, "-c", code], log, dict(os.environ),
                                          deadline, hot_fn=hot_fn, poll=0.05)
            log.seek(0)
            return rc, why, log.read()

    def test_plain_run(self):
        rc, why, out = self._run("print('hi')")
        self.assertEqual((rc, why), (0, None))
        self.assertIn("hi", out)

    def test_thermal_stop_kills_child(self):
        t0 = time.time()
        rc, why, out = self._run("import time; time.sleep(30)", hot_fn=lambda: "gpu_hot_c=95")
        self.assertLess(time.time() - t0, 15)
        self.assertNotEqual(rc, 0)
        self.assertTrue(why.startswith("thermal gpu_hot_c=95"))
        self.assertIn("stopped: thermal", out)

    def test_deadline_stop(self):
        rc, why, _ = self._run("import time; time.sleep(30)", deadline=0.2)
        self.assertTrue(why.startswith("deadline"))


class Fallback(unittest.TestCase):
    """train(): compiler -> numpy fallback, thermal stop, which trainer is recorded."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.log_path = d / "nightly.log"
        self.lock = d / "gpu.lock"
        self.ngc = d / "ngc"
        (self.ngc / "numpy_grad_compiler").mkdir(parents=True)
        (self.ngc / "numpy_grad_compiler" / "nami_train.py").write_text("")
        self.w = d / "stage1" / "model_weights.json"
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def args(self, **kw):
        a = dict(trainer="compiler", ngc=self.ngc, epochs=65, gpu_max_min=20.0,
                 budget_min=20, lock_wait_min=1, label="t", stage1_dir=self.w.parent)
        a.update(kw)
        return SimpleNamespace(**a)

    def fake(self, results):
        """results: per call (rc, why, prints_init)."""
        def run(cmd, log, env, deadline_s):
            name = "compiler" if "numpy_grad_compiler.nami_train" in cmd else "numpy"
            self.calls.append((name, env, deadline_s))
            self.assertTrue(self.lock.exists(), "trains only while holding the lock")
            rc, why, init = results[len(self.calls) - 1]
            if init:
                log.write(f"🔁 init from {self.w}\n")
                log.flush()
            return rc, why
        return run

    def go(self, a, results):
        result = {}
        with mock.patch.object(nightly, "GPU_LOCK", self.lock), \
                open(self.log_path, "w", encoding="utf-8") as log:
            err = nightly.train(a, log, {"NAMI_TIME_BUDGET_MIN": "20"}, self.log_path,
                                result, run_cmd=self.fake(results))
        self.assertFalse(self.lock.exists(), "lock released")
        return err, result

    def test_compiler_success(self):
        err, r = self.go(self.args(), [(0, None, True)])
        self.assertIsNone(err)
        self.assertEqual(r["trainer"], "compiler")
        self.assertEqual([c[0] for c in self.calls], ["compiler"])
        self.assertEqual(self.calls[0][1]["PYTHONPATH"], str(self.ngc))
        self.assertEqual(self.calls[0][2], 20 * 60)

    def test_compiler_error_falls_back_to_numpy_in_time_left(self):
        err, r = self.go(self.args(), [(1, None, True), (0, None, True)])
        self.assertIsNone(err)
        self.assertEqual(r["trainer"], "numpy (fallback)")
        self.assertEqual(r["fallback"], "compiler rc=1")
        self.assertEqual([c[0] for c in self.calls], ["compiler", "numpy"])
        env = self.calls[1][1]
        self.assertNotIn("PYTHONPATH", env)
        self.assertLessEqual(float(env["NAMI_TIME_BUDGET_MIN"]), 18.0)

    def test_init_line_from_the_failed_compiler_run_does_not_count(self):
        err, r = self.go(self.args(), [(1, None, True), (0, None, False)])
        self.assertIn("stage-1 weights not loaded", err)

    def test_missing_checkout_falls_back_without_starting_it(self):
        err, r = self.go(self.args(ngc=self.ngc / "nope"), [(0, None, True)])
        self.assertIsNone(err)
        self.assertEqual([c[0] for c in self.calls], ["numpy"])
        self.assertIn("no ", r["fallback"])

    def test_thermal_stop_does_not_fall_back(self):
        err, r = self.go(self.args(), [(1, "thermal gpu_hot_c=95 >= 95 C", False)])
        self.assertIn("thermal", err)
        self.assertEqual([c[0] for c in self.calls], ["compiler"])
        self.assertEqual(r["trainer"], "compiler (stopped)")

    def test_numpy_trainer_capped_by_gpu_minutes(self):
        err, r = self.go(self.args(trainer="numpy", budget_min=90), [(0, None, True)])
        self.assertIsNone(err)
        self.assertEqual(r["trainer"], "numpy")
        self.assertEqual(self.calls[0][1]["NAMI_TIME_BUDGET_MIN"], "18")

    def test_lock_timeout_is_a_fail_message(self):
        self.lock.write_text("other\n")
        with mock.patch.object(nightly, "GPU_LOCK", self.lock), \
                open(self.log_path, "w", encoding="utf-8") as log:
            result = {}
            err = nightly.train(self.args(lock_wait_min=0.0001), log, {}, self.log_path,
                                result, run_cmd=self.fake([]))
        self.assertIn("GPU lock", err)
        self.assertEqual(self.lock.read_text(), "other\n")
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
