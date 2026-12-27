"""Reverse prefix assignment (RPA).

The frozen model emits logits [predictable positions, vocabulary].
A token type is a vocabulary ID. A context is an index into the same passage.
No other examples, classes, or metadata enter a score.
"""

from dataclasses import dataclass
import numpy as np

GAP = 1 / 0.7 - 1 / 1.4


@dataclass(frozen=True)
class Parameters:
    slack: float = 0.75
    abstain: float = 0.375
    strength: float = 0.375
    attention_floor: float = 0.25


def power(x):
    return float(np.sign(x) * np.sqrt(abs(x)))


def posterior(centered, words, logz, entropy):
    y = np.asarray(words)
    if y.ndim != 1 or y.dtype.kind not in "iu" or len(y) < 1 or (y < 0).any():
        raise ValueError("invalid target IDs")
    types, first, index, count = np.unique(
        y, return_index=True, return_counts=True, return_inverse=True
    )
    ell = np.asarray(centered, dtype=np.float64)
    if ell.shape != (len(y), len(first)):
        raise ValueError("one column per sorted distinct target required")
    den = np.asarray(logz, dtype=np.float64)
    h = np.asarray(entropy, dtype=np.float64)
    if den.shape != y.shape or h.shape != y.shape or (h < 0).any():
        raise ValueError("one normalizer and entropy per position required")
    L = ell - den[:, None]
    if not np.isfinite(L).all() or not np.isfinite(h).all() or (L > 1e-5).any():
        raise ValueError("invalid log probability")
    colmax = L.max(0)
    w = np.exp(L - colmax)
    total = w.sum(0)
    logsum = np.log(total) + colmax
    w /= total
    logpost = L - logsum
    expected = (w * L).sum(0)
    H = logsum - expected

    def group(a):
        return np.bincount(index, weights=a, minlength=len(count)) / count

    cross = -group(logpost[np.arange(len(y)), index])
    g = H - np.log(count)
    kl = cross - np.log(count)
    if kl.min() < -2.0e-11:
        raise ArithmeticError("negative divergence")
    np.testing.assert_allclose(
        g - kl, group(L[np.arange(len(y)), index]) - expected, rtol=0, atol=2e-10
    )
    return dict(
        ell=L,
        logq=logpost,
        entropy=H,
        inverse=index,
        words=types,
        count=count,
        slack=g,
        divergence=kl,
        forward_entropy=group(h),
        mass=np.exp(logsum),
        expected=expected,
    )


def score(parts, stats, params=Parameters(), controls=False):
    n = len(parts["inverse"])
    c = parts["count"]
    idx = parts["inverse"]
    r = np.asarray(stats["z"], dtype=np.float64) - np.asarray(
        stats["mu"], dtype=np.float64
    )
    e = np.asarray(stats["edelta"], dtype=np.float64)
    v = np.asarray(stats["var"], dtype=np.float64)
    if (
        any(h.shape != (n,) or not np.isfinite(h).all() for h in [r, e, v])
        or (v < 0).any()
    ):
        raise ValueError("bad position statistics")
    if not np.array_equal(
        np.asarray(stats["z"], dtype=np.float64)
        - np.asarray(stats["logz"], dtype=np.float64),
        parts["ell"][np.arange(n), idx],
    ):
        raise ValueError("cross matrix does not match the observed diagonal")
    if not (v.mean() > 0):
        raise ArithmeticError("constant evaluator logits")
    offset = e.mean() / GAP
    loc = abs(r.mean() + offset) - offset
    den = np.sqrt(v.mean())
    C, D = parts["slack"], parts["divergence"]
    weight = parts["forward_entropy"] + params.attention_floor
    if not (weight > 0).all():
        raise ValueError("zero weight")

    def mean(x, w=weight):
        return float(np.sum(x * w * c) / np.sum(c * w))

    z = params.slack * C - D
    gain = np.maximum(z, -params.abstain)
    A = mean(gain)

    def reduce(a, b=params.strength):
        return (loc + b * power(a)) / den

    value = reduce(A)
    out = dict(rpa=value)
    trace = dict(
        direction=r.mean(),
        offset=offset,
        scale=den,
        reverse=A,
        positions=n,
        types=len(c),
        fraction=np.dot(c, z <= -params.abstain) / n,
        active=mean((z > -params.abstain).astype(float)),
        mean_kl=mean(D),
        mean_slack=mean(C),
    )
    if controls:

        def group(a):
            return np.bincount(idx, weights=a, minlength=len(c)) / c

        def clipped(a):
            return np.maximum(-params.abstain, a)

        rotation = (np.arange(n) + max(1, n // 2)) % n
        rev_order = np.arange(n - 1, -1, -1)
        alt = parts["logq"][rotation, idx]
        foil = parts["logq"][rev_order, idx]
        moves = dict(
            unweighted=mean(gain, np.ones_like(weight)),
            uniform_prior=mean(clipped((params.slack - 1) * (np.log(n) - np.log(c)))),
            no_cap=mean(z),
            vanilla=mean(C - D),
            no_slack=mean(clipped(-D)),
            slack_only=mean(clipped(params.slack * C)),
            full_slack=mean(clipped(C - D)),
            rotate=mean(clipped(params.slack * C + group(alt) + np.log(c))),
            backward=mean(clipped(params.slack * C + group(foil) + np.log(c))),
            single_type=mean(gain, 1 / c),
            no_floor=np.average(gain, weights=parts["forward_entropy"] * c)
            if np.sum(parts["forward_entropy"] * c) > 0
            else mean(gain),
            root_weight=mean(gain, np.sqrt(weight)),
            lower_cost=mean(np.maximum(z, -params.abstain / 2)),
            higher_cost=mean(np.maximum(z, -params.abstain * 2)),
            half_slack=mean(clipped(0.5 * C - D)),
        )
        for k, x in moves.items():
            out[k] = reduce(x)
        out.update(
            forward=loc / den,
            reverse=A,
            linear=(loc + params.strength * A) / den,
            unshifted=(abs(r.mean()) + params.strength * power(A)) / den,
            lower_strength=reduce(A, params.strength / 2),
            higher_strength=reduce(A, 2 * params.strength),
            mean_sd=(loc + params.strength * power(A)) / np.sqrt(v).mean(),
            count_only=mean(-np.log(c)),
            shift_only=offset / den,
            raw_reverse=mean(C - D),
            score_reversed=reduce(-A),
        )
    if not np.isfinite(list(out.values()) + list(trace.values())).all():
        raise FloatingPointError("nonfinite assignment score")
    return out, trace


def apply_matrix(x, y, stats, params=Parameters(), controls=False):
    if x.shape != (len(y), len(y)):
        raise ValueError("the square view uses observed targets in order")
    first = np.unique(y, return_index=True)[1]
    parts = posterior(x[:, first], y, stats["logz"], stats["entropy"])
    return score(parts, stats, params, controls)


def gather_evidence(logits, targets, block=80):
    """Collect FP32 normalized rows and the observed vocabulary columns on GPU or CPU."""
    import torch

    if (
        logits.ndim != 2
        or targets.ndim != 1
        or len(logits) != len(targets)
        or len(logits) < 1
    ):
        raise ValueError("expected (n,V) and (n,) after shifting by one token")
    if (
        targets.dtype != torch.long
        or not logits.is_floating_point()
        or logits.device != targets.device
    ):
        raise TypeError(
            "floating logits and int64 target IDs on the same device required"
        )
    if (
        block < 1
        or type(block) != int
        or int(targets.min()) < 0
        or int(targets.max()) >= logits.shape[1]
    ):
        raise ValueError("invalid block or token")
    t = targets.detach().cpu().numpy()
    cols = torch.tensor(np.unique(t), device=targets.device)
    values = []
    features = []
    with torch.inference_mode():
        for i in range(0, len(t), block):
            j = slice(i, i + block)
            z = logits[j].float()
            z = z - z.amax(1, keepdim=True)
            p = z.softmax(1)
            mu = (p * z).sum(1)
            v = (p * (z - mu[:, None]).square()).sum(1)
            obs = z.gather(1, targets[j, None])[:, 0]
            norm = torch.logsumexp(z, 1)
            e = GAP * mu - torch.logsumexp(z / 0.7, 1) + torch.logsumexp(z / 1.4, 1)
            features.append(torch.stack([obs, mu, v, e, norm, norm - mu], 1))
            values.append(z.index_select(1, cols))
        x = torch.cat(values).cpu().numpy()
        d = dict(
            zip(
                ["z", "mu", "var", "edelta", "logz", "entropy"],
                torch.cat(features).cpu().numpy().T,
            )
        )
    return x, t, d


def from_logits(logits, targets, params=Parameters(), controls=False, block=80):
    x, t, d = gather_evidence(logits, targets, block)
    return score(posterior(x, t, d["logz"], d["entropy"]), d, params, controls)


def score_logits(logits, targets):
    return float(from_logits(logits, targets)[0]["rpa"])
