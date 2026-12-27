"""Independent full-vocabulary checks, including a same-diagonal witness."""

import unittest
import numpy as np
from scipy.special import softmax
import torch
from assignment import posterior, score, gather_evidence, from_logits, score_logits
from randomize import intervene, outcome, CASES, SEEDS


def direct(z, y):
    z = np.asarray(z, dtype="d")
    p = softmax(z, axis=1)
    mu = (z * p).sum(axis=1)
    v = (((z - mu[:, None]) ** 2) * p).sum(axis=1)
    delta = np.log(softmax(z / 0.7, axis=1)) - np.log(softmax(z / 1.4, axis=1))
    offset = (delta * p).sum(axis=1).mean() / (1 / 0.7 - 1 / 1.4)
    L = abs((z[np.arange(len(y)), y] - mu).mean() + offset) - offset
    h = -(p * np.log(p)).sum(axis=1)
    num = den = 0
    for k in np.unique(y):
        use = np.flatnonzero(y == k)
        q = p[:, k] / p[:, k].sum()
        D = np.mean(np.log(1 / len(use) / q[use]))
        C = -np.dot(q, np.log(q)) - np.log(len(use))
        wt = np.sum(h[use] + 0.25)
        num += wt * max(0.75 * C - D, -0.375)
        den += wt
    A = num / den
    return (L + 0.375 * np.sign(A) * np.sqrt(abs(A))) / np.sqrt(v.mean()), A


def witness():
    x = np.array(
        [[0.45, 0.40, 0.10, 0.05], [0.10, 0.45, 0.40, 0.05], [0.40, 0.10, 0.45, 0.05]]
    )
    y = x.copy()
    y[0, [1, 2]] = y[0, [2, 1]]
    return x, y


class Validation(unittest.TestCase):
    def test_scoring(self):
        rng = np.random.default_rng(102331)
        for n, v in [(1, 8), (2, 19), (11, 7), (25, 37), (96, 13), (511, 83)]:
            a = rng.normal(size=(n, v)) * 1.6
            a[:, 1] = a[:, 2]
            for dtype in [torch.float32, torch.bfloat16]:
                x = torch.tensor(a, dtype=dtype)
                y = torch.tensor(rng.integers(v, size=n))
                if n == 11:
                    y[:] = 3
                gold = direct(x.float().numpy(), y.numpy())
                for block in [7, 80, 512]:
                    val, note = from_logits(x, y, controls=True, block=block)
                    np.testing.assert_allclose(
                        [val["rpa"], note["reverse"]], gold, rtol=0, atol=8e-6
                    )
                    self.assertAlmostEqual(val["rpa"], score_logits(x, y), places=5)

    def test_witness(self):
        x, y = witness()
        np.testing.assert_array_equal(x.diagonal(), y.diagonal())
        np.testing.assert_array_equal(np.sort(x), np.sort(y))
        for m, k in enumerate([3, 0, 1]):
            self.assertEqual(x[m, k], y[m, k])
        a, b = [direct(np.log(q), np.arange(3)) for q in [x, y]]
        self.assertLess(a[1], -0.030)
        self.assertGreater(b[1], 0.008)
        for q, ref in [(x, a), (y, b)]:
            u = score_logits(torch.tensor(np.log(q)), torch.arange(3))
            self.assertAlmostEqual(u, ref[0], places=5)

    def test_posterior(self):
        t = np.array([5, 0, 0, 1, 1, 1])
        r = np.random.default_rng(9123)
        z = r.uniform(-14, -5, (6, 3))
        a = posterior(z, t, np.zeros(6), np.ones(6))
        b = posterior(z - [3, 0.3, 1.1], t, np.zeros(6), np.ones(6))
        np.testing.assert_allclose(a["logq"], b["logq"], atol=2e-14, rtol=0)
        np.testing.assert_allclose(np.exp(a["logq"]).sum(axis=0), 1)
        self.assertGreaterEqual(np.min(a["divergence"]), -1e-14)

        def gain(z):
            h = posterior(z, t, np.zeros(6), np.ones(6))
            return 0.75 * h["slack"] - h["divergence"]

        q = np.exp(a["logq"])
        u = (t[:, None] == a["words"]) / a["count"]
        grad = u - q * (1 + 0.75 * (z - a["expected"]))
        for i in range(len(t)):
            step = np.zeros_like(z)
            step[i] = 2e-6
            approx = (gain(z + step) - gain(z - step)) / 4e-6
            np.testing.assert_allclose(approx, grad[i], atol=3e-9, rtol=0)

    def test_permutation(self):
        t = np.array([0, 1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9])
        prev = np.r_[12, t[:-1]]
        z = torch.tensor(
            np.random.default_rng(556).normal(size=(len(t), 17)), dtype=torch.float32
        )
        x, y, d = gather_evidence(z, torch.tensor(t))
        for how in CASES:
            for seed in SEEDS:
                a = intervene(x, t, prev, seed, how, True)
                np.testing.assert_array_equal(a, intervene(x, t, prev, seed, how))
                self.assertTrue((a != x).any())
        q = outcome(x, y, d, prev, check=True)
        self.assertEqual(q[0], score_logits(z, torch.tensor(t)))
        with self.assertRaises(ValueError):
            score(posterior(x[::-1], t, d["logz"], d["entropy"]), d)

    def test_errors(self):
        x = torch.arange(15, dtype=torch.float32).reshape(3, 5)
        t = torch.arange(3)
        for tok in [t[:2], -t, t + 4]:
            with self.assertRaises(ValueError):
                score_logits(x, tok)
        with self.assertRaises(TypeError):
            score_logits(x, t.int())
        with self.assertRaises(ArithmeticError):
            score_logits(torch.zeros_like(x), t)
        x[0, 1] = float("nan")
        with self.assertRaises((ValueError, ArithmeticError)):
            score_logits(x, t)


if __name__ == "__main__":
    unittest.main()
