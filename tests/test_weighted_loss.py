"""LM-01: per-sequence weights (the jsonl "w" field, HYP30) must reach the gradient.

Before: loss = mean_bt(CE) * mean_b(w). Every sequence in a batch got the batch's
mean weight, so a w=3 dialogue row and a w=1 row trained side by side got the
same push. Now: loss = mean_b(w_b * mean_t CE_bt), and the logged loss is the
unweighted mean so bpb stays comparable with earlier runs.
"""
import inspect
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train  # noqa: E402
from numpy_grad import Tensor  # noqa: E402


def _logits(x):
    return Tensor(np.asarray(x, dtype=train.DTYPE), requires_grad=True)


class WeightedLossTest(unittest.TestCase):
    def test_review_example(self):
        # loss rows [0.126928, 2.126928], w [3, 1]:
        # old mean(loss)*mean(w) = 2.253856, new mean(loss*w) = 1.253856
        logits = _logits([[[2.0, 0.0]], [[0.0, 2.0]]])          # (B=2, T=1, V=2)
        loss, unweighted = train.weighted_lm_loss(logits, np.array([[0], [0]]), [3.0, 1.0])
        self.assertAlmostEqual(float(loss.data), 1.253856, places=5)
        self.assertAlmostEqual(unweighted, (0.126928 + 2.126928) / 2, places=5)

    def test_identical_rows_get_3_to_1_gradient(self):
        rng = np.random.default_rng(0)
        row = rng.standard_normal((1, 4, 9))
        t = np.tile(rng.integers(0, 9, size=(1, 4)), (2, 1))
        logits = _logits(np.concatenate([row, row]))
        loss, _ = train.weighted_lm_loss(logits, t, [3.0, 1.0])
        loss.backward()
        g = np.asarray(logits.grad, dtype=np.float64)
        np.testing.assert_allclose(g[0], 3.0 * g[1], rtol=1e-5, atol=1e-8)

    def test_equal_weights_reproduce_old_objective(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((3, 5, 7))
        t = rng.integers(0, 7, size=(3, 5))
        for w in (1.0, 3.0):
            a, b = _logits(x), _logits(x)
            old = train.cross_entropy(a, t) * w                     # the pre-LM-01 formula
            new, _ = train.weighted_lm_loss(b, t, [w, w, w])
            self.assertAlmostEqual(float(old.data), float(new.data), places=5)
            old.backward(); new.backward()
            np.testing.assert_allclose(np.asarray(a.grad), np.asarray(b.grad),
                                       rtol=1e-5, atol=1e-8)

    def test_zero_weight_row_has_no_gradient(self):
        rng = np.random.default_rng(2)
        logits = _logits(rng.standard_normal((2, 3, 5)))
        loss, _ = train.weighted_lm_loss(logits, rng.integers(0, 5, size=(2, 3)), [0.0, 1.0])
        loss.backward()
        g = np.asarray(logits.grad)
        self.assertTrue(np.all(g[0] == 0.0))
        self.assertGreater(np.abs(g[1]).max(), 0.0)

    def test_logged_loss_is_unweighted(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((2, 3, 5))
        t = rng.integers(0, 5, size=(2, 3))
        plain = float(train.cross_entropy(_logits(x), t).data)
        _, unweighted = train.weighted_lm_loss(_logits(x), t, [3.0, 0.5])
        self.assertAlmostEqual(unweighted, plain, places=5)

    def test_training_loop_uses_it(self):
        src = inspect.getsource(train.train)
        self.assertIn("weighted_lm_loss(", src)
        self.assertNotIn("* batch_w", src)


if __name__ == "__main__":
    unittest.main()
