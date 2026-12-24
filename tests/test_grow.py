"""grow.py: a grown GPTMini computes the same logits as the small one.

Width growth with the default `--residual copy` map is exact up to LayerNorm's
eps (eps acts as eps * D / (c d) in the wide model), so logits match to ~1e-4
relative. The plain zero-pad (`--residual zero`) is only approximate. New
blocks start as the identity; new units are not all one constant.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import grow  # noqa: E402
import train  # noqa: E402

STAGE1 = ROOT / "runs" / "stage1"


def _logits(state, seqs):
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "w.json"
        p.write_text(json.dumps(state), encoding="utf-8")
        m = train.GPTMini.load(str(p))
    return [np.asarray(m.forward(s).data, dtype=np.float64) for s in seqs]


def _small_state(seed=0, vocab=40, d=16, ff=32, heads=4, layers=2, seq=12):
    np.random.seed(seed)
    m = train.GPTMini(vocab, d_model=d, d_ff=ff, num_heads=heads, num_layers=layers, max_seq_len=seq)
    rng = np.random.default_rng(seed)
    for b in m.blocks:                     # trained-looking gammas, not all 1
        b.ln1.gamma.data = rng.uniform(0.5, 1.5, d).astype(b.ln1.gamma.data.dtype)
        b.ln2.gamma.data = rng.uniform(0.5, 1.5, d).astype(b.ln2.gamma.data.dtype)
    m.pos_emb.data = (rng.normal(0, 0.3, m.pos_emb.data.shape)).astype(m.pos_emb.data.dtype)
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "w.json"
        m.save(str(p))
        return json.loads(p.read_text(encoding="utf-8"))


def _rel_err(a, b):
    return max(float(np.abs(x - y).max() / (np.abs(y).max() + 1e-12)) for x, y in zip(a, b))


class TestGrow(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.seqs = [rng.integers(0, 40, n) for n in (1, 5, 12)]

    def test_width_and_depth_preserve_logits(self):
        st = _small_state()
        for D, FF, L in ((40, 80, 2), (24, 48, 3), (48, 32, 2), (16, 64, 4)):
            g = grow.grow_state(st, D, FF, L, noise=0.05, seed=3)
            self.assertEqual(g["config"]["d_model"], D)
            err = _rel_err(_logits(g, self.seqs), _logits(st, self.seqs))
            self.assertLess(err, 1e-4, f"grow to d{D}/ff{FF}/L{L}: rel err {err}")

    def test_zero_pad_is_only_approximate(self):
        st = _small_state()
        exact = _rel_err(_logits(grow.grow_state(st, 40, 80, 2), self.seqs), _logits(st, self.seqs))
        zero = _rel_err(_logits(grow.grow_state(st, 40, 80, 2, residual="zero"), self.seqs),
                        _logits(st, self.seqs))
        self.assertLess(exact, 1e-4)
        self.assertGreater(zero, 1e-3)

    def test_new_parts_not_constant(self):
        st = _small_state()
        g = grow.grow_state(st, 40, 80, 3, noise=0.05, seed=3)
        b0 = g["blocks"][0]
        wq = np.asarray(b0["Wq"])
        # copied residual dims are read differently from the originals
        self.assertFalse(np.allclose(wq[:16], wq[16:32]))
        new_cols = np.asarray(b0["ff_w1"])[:, 21:]
        self.assertGreater(new_cols.std(), 0.01)
        nb = g["blocks"][2]                 # appended block: identity at start
        self.assertTrue(np.all(np.asarray(nb["Wo"]) == 0))
        self.assertTrue(np.all(np.asarray(nb["ff_w2"]) == 0))
        self.assertGreater(np.asarray(nb["Wq"]).std(), 0.01)

    def test_refuses_shrink(self):
        st = _small_state()
        with self.assertRaises(ValueError):
            grow.grow_state(st, 8, 32, 2)
        with self.assertRaises(ValueError):
            grow.grow_state(st, 16, 32, 1)

    def test_grow_dir_keeps_vocab(self):
        st = _small_state()
        with tempfile.TemporaryDirectory() as t:
            src, out = Path(t) / "src", Path(t) / "out"
            src.mkdir()
            (src / "model_weights.json").write_text(json.dumps(st), encoding="utf-8")
            grow.grow_dir(src, out, 40, 80, 2)
            g = json.loads((out / "model_weights.json").read_text(encoding="utf-8"))
            self.assertEqual(g["config"]["vocab_size"], 40)
            self.assertTrue((out / "grow_meta.json").exists())
            with self.assertRaises(ValueError):
                grow.grow_dir(src, src, 40, 80, 2)

    @unittest.skipUnless((STAGE1 / "model_weights.json").exists(), "runs/stage1 not here")
    def test_real_stage1_to_5p5m(self):
        st = json.loads((STAGE1 / "model_weights.json").read_text(encoding="utf-8"))
        if st["config"]["d_model"] != 128:
            self.skipTest("runs/stage1 is not the 1.3 M shape")
        g = grow.grow_state(st, 320, 640, 4)
        seqs = [np.arange(1, 33) * 37 % st["config"]["vocab_size"]]
        err = _rel_err(_logits(g, seqs), _logits(st, seqs))
        self.assertLess(err, 1e-3)


if __name__ == "__main__":
    unittest.main()
