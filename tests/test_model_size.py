"""Nightly model size (2026-12-23, item 38): the 5.5 M QA30 recipe is the
default, --size 1p3m is the old 1.3 M QA65 one, and the model dims always come
from the stage-1 checkpoint so train.py / nami_train build its shape."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import nightly  # noqa: E402

BIG = {"vocab_size": 5715, "d_model": 320, "d_ff": 640, "num_heads": 8,
       "num_layers": 4, "max_seq_len": 64}
SMALL = dict(BIG, d_model=128, d_ff=256)
PINNED = Path(nightly.SIZES["5p5m"]["stage1"])


def write_ckpt(d: Path, cfg: dict) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "model_weights.json").write_text(
        json.dumps({"config": cfg, "token_emb": [[0.1] * 4] * 3}), encoding="utf-8")
    (d / "tokenizer_vocab.json").write_text('{"vocab": ["a"]}', encoding="utf-8")
    return d


def parse(argv=(), env=None):
    with mock.patch.dict(os.environ, env or {}, clear=False):
        for k in ("NAMI_TRAIN_EPOCHS", "NAMI_SIZE", "NAMI_NGC", "NAMI_STAGE1"):
            if k not in (env or {}):
                os.environ.pop(k, None)
        a = nightly.parser().parse_args(list(argv))
    nightly.apply_size(a)
    return a


class Presets(unittest.TestCase):
    def test_default_is_5p5m_qa30(self):
        a = parse()
        self.assertEqual(nightly.DEFAULT_SIZE, "5p5m")
        self.assertEqual((a.size, a.stage1, a.ngc, a.epochs, a.cosine_epochs),
                         ("5p5m", "D:/nami-lm-5p5m/stage1", Path("D:/nami-lm-5p5m/ngc"), 30, 15))

    def test_1p3m_keeps_the_old_recipe(self):
        a = parse(["--size", "1p3m"])
        self.assertEqual((a.stage1, a.ngc, a.epochs, a.cosine_epochs),
                         ("runs/stage1", Path("D:/ngc-train"), 65, 30))

    def test_explicit_args_and_env_win_over_the_preset(self):
        a = parse(["--stage1", "X", "--ngc", "N", "--epochs", "7", "--cosine-epochs", "3"])
        self.assertEqual((a.stage1, a.ngc, a.epochs, a.cosine_epochs), ("X", Path("N"), 7, 3))
        a = parse(env={"NAMI_STAGE1": "S", "NAMI_NGC": "G"})
        self.assertEqual((a.stage1, a.ngc, a.epochs), ("S", Path("G"), 30))

    def test_from_scratch_keeps_cosine_60(self):
        a = parse(["--stage1", "none"])
        self.assertIsNone(a.cosine_epochs)
        self.assertEqual(nightly.cosine_for(a.cosine_epochs, False), 60)

    def test_bad_size_rejected(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            parse(["--size", "9m"])


class ModelShape(unittest.TestCase):
    def test_config_read_from_the_checkpoint_head(self):
        with tempfile.TemporaryDirectory() as d:
            s1 = write_ckpt(Path(d) / "s1", BIG)
            self.assertEqual(nightly.checkpoint_config(s1 / "model_weights.json"), BIG)
            env, cfg = nightly.stage1_model_env(
                s1, {"NAMI_D_MODEL": "128", "NAMI_D_FF": "256", "X": "1"})
            self.assertEqual(cfg, BIG)
            self.assertEqual((env["NAMI_D_MODEL"], env["NAMI_D_FF"], env["NAMI_HEADS"],
                              env["NAMI_LAYERS"], env["NAMI_MAX_SEQ_LEN"], env["X"]),
                             ("320", "640", "8", "4", "64", "1"))
            self.assertEqual(nightly.model_tag(cfg), "d320/ff640/L4")

    def test_no_config_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "model_weights.json").write_text("{}", encoding="utf-8")
            self.assertIsNone(nightly.checkpoint_config(d / "model_weights.json"))
            self.assertIsNone(nightly.checkpoint_config(d / "missing.json"))
            with self.assertRaises(ValueError):
                nightly.stage1_model_env(d, {})

    @unittest.skipUnless((PINNED / "model_weights.json").exists(), "pinned 5.5 M stage-1 not here")
    def test_pinned_stage1_is_5p5m_with_runs_best_vocab_size(self):
        cfg = nightly.checkpoint_config(PINNED / "model_weights.json")
        self.assertEqual(cfg, BIG)
        vocab = json.loads((PINNED / "tokenizer_vocab.json").read_text(encoding="utf-8"))["vocab"]
        self.assertEqual(len(vocab), BIG["vocab_size"])


class CompilerCheckout(unittest.TestCase):
    def ngc(self, d: Path, src: str) -> Path:
        (d / "numpy_grad_compiler").mkdir(parents=True)
        (d / "numpy_grad_compiler" / "nami_train.py").write_text(src, encoding="utf-8")
        return d

    def test_stock_checkout_cannot_build_5p5m(self):
        with tempfile.TemporaryDirectory() as d:
            ngc = self.ngc(Path(d), 'd_model = int(os.environ.get("NAMI_D_MODEL", 128))\n')
            self.assertIsNone(nightly.compiler_problem(ngc))
            self.assertIsNone(nightly.compiler_problem(ngc, SMALL))
            self.assertIn("NAMI_D_FF/NAMI_LAYERS", nightly.compiler_problem(ngc, BIG) or "")

    def test_patched_checkout_can(self):
        with tempfile.TemporaryDirectory() as d:
            ngc = self.ngc(Path(d), 'os.environ.get("NAMI_D_FF")\nos.environ.get("NAMI_LAYERS")\n')
            self.assertIsNone(nightly.compiler_problem(ngc, BIG))

    @unittest.skipUnless(Path(nightly.SIZES["5p5m"]["ngc"]).is_dir(), "pinned 5.5 M ngc not here")
    def test_pinned_5p5m_checkout_reads_the_dims(self):
        self.assertIsNone(nightly.compiler_problem(Path(nightly.SIZES["5p5m"]["ngc"]), BIG))

    def test_stock_checkout_with_5p5m_falls_back_without_starting_compiler(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            ngc = self.ngc(d / "ngc", "")
            w = write_ckpt(d / "s1", BIG) / "model_weights.json"
            calls = []

            def run(cmd, log, env, deadline_s):
                calls.append("compiler" if "numpy_grad_compiler.nami_train" in cmd else "numpy")
                log.write(f"🔁 init from {w}\n")
                log.flush()
                return 0, None

            a = SimpleNamespace(trainer="compiler", ngc=ngc, epochs=30, gpu_max_min=20.0,
                                budget_min=20, lock_wait_min=1, label="t",
                                stage1_dir=w.parent, model_cfg=BIG)
            result, log_path = {}, d / "n.log"
            with mock.patch.object(nightly, "GPU_LOCK", d / "lock"), \
                    open(log_path, "w", encoding="utf-8") as log:
                err = nightly.train(a, log, {}, log_path, result, run_cmd=run)
            self.assertIsNone(err)
            self.assertEqual(calls, ["numpy"])
            self.assertIn("NAMI_D_FF", result["fallback"])


if __name__ == "__main__":
    unittest.main()
