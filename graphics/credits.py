"""Prefix assignment on the three RAID design folds. Only pooled statistics are exported."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from assignment import Parameters, score, posterior, gather_evidence

BINS = ["1", "2", "3–4", "5–8", "9+"]


def credited(q, label):
    """Type counts and the contribution to A of each count stratum within one passage."""
    rules = Parameters()
    c = q["count"]
    b = np.digitize(c, [2, 3, 5, 9])
    r = rules.slack * q["slack"] - q["divergence"]
    g = np.maximum(r, -rules.abstain)
    a = c * (rules.attention_floor + q["forward_entropy"])
    a = a / a.sum()
    return [
        (
            int(label),
            k,
            int((b == k).sum()),
            int(((b == k) & (r > 0)).sum()),
            int(((b == k) & (r <= -rules.abstain)).sum()),
            a[b == k].sum(),
            a[b == k] @ g[b == k],
        )
        for k in range(len(BINS))
    ]


def reduce_groups(credits):
    z = pd.DataFrame(
        credits, columns="machine bin types positive floor weight contribution".split()
    )
    assert len(z) == 1565 * len(BINS) and set(z.machine) == {0, 1}
    t = z.groupby(["machine", "bin"]).sum()
    t["passages"] = z.groupby(["machine", "bin"]).size()
    t["weight"] /= t.passages
    t["contribution"] /= t.passages
    np.testing.assert_allclose(t.groupby(level=0).weight.sum(), 1, rtol=1e-12)
    return t.reset_index()


GRID_PER_NAT = 8


def add_joint(counts, q):
    """Accumulate (entropy minus log count, KL) on the complete design partition."""
    x = q["slack"]
    y = q["divergence"]
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.min(y) >= -1e-10
    ii = np.floor(x * GRID_PER_NAT).astype(int)
    jj = np.floor(np.maximum(y, 0) * GRID_PER_NAT).astype(int)
    for i, j in zip(ii, jj, strict=True):
        counts[i, j] = counts.get((i, j), 0) + 1


def joint_table(counts):
    return pd.DataFrame(
        [(i, j, counts[i, j]) for i, j in sorted(counts)], columns=["C_bin", "D_bin", "types"]
    )


def rebuild(nts, model, cache, joint=None):
    import torch
    from extract import load
    from historical import token_data
    from benchmark import rows, target, partition, SPLITS

    enc = {k: token_data(cache, k) for k in SPLITS}
    u = partition(nts, enc)["R_dev"]
    j = np.flatnonzero(
        u.groupby("strict").base_fold.transform("max").isin([0, 1, 2]) & ~u.strict_excluded
    )
    assert len(j) == 1565
    y = target("R2", rows(nts, "R_dev"))
    ids, ptr = enc["R_dev"]
    net, _ = load(model)
    credits = []
    counts = {}
    with torch.inference_mode():
        for k in j:
            seq = torch.as_tensor(ids[ptr[k] : ptr[k + 1]].copy(), device="cuda", dtype=torch.long)[
                None
            ]
            raw = net(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[0, :-1]
            assert raw.dtype == torch.bfloat16
            z, w, x = gather_evidence(raw, seq[0, 1:])
            q = posterior(z, w, x["logz"], x["entropy"])
            add_joint(counts, q)
            a = credited(q, y[k])
            np.testing.assert_allclose(sum(v[-1] for v in a), score(q, x)[1]["reverse"], atol=1e-10)
            credits.extend(a)
    totals = reduce_groups(credits)
    if joint is not None:
        d = joint_table(counts)
        assert d.types.sum() == totals.types.sum()
        d.to_csv(joint, index=False, mode="x")
    return totals


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("nts", "model", "cache", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--allow-verified-falcon-code", action="store_true", required=True)
    p.add_argument("--joint", type=Path)
    a = p.parse_args()
    rebuild(a.nts, a.model, a.cache, a.joint).to_csv(a.output, index=False, mode="x")
