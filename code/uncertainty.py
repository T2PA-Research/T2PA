"""Additional, post-selection simultaneous bands, using the registered paired draws."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from benchmark import SPLITS, TASKS, rows, target, partition
from historical import read, rule_map, token_data, structure
from grouped import prep, curves, bootstrap_groups


def band(keys, obs, draws, name):
    assert len(keys) == len(obs) and draws.shape == (4096, len(obs))
    sd = draws.std(0, ddof=1)
    assert (sd > 0).all()
    c = np.quantile(np.max(np.abs(draws - obs) / sd, axis=1), 0.95)
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    bands = pd.DataFrame(keys, columns=["task", "domain", "metric"])
    return bands.assign(
        panel=name,
        gain=obs,
        low=lo,
        high=hi,
        standard_error=sd,
        critical=c,
        lower=obs - c * sd,
        upper=obs + c * sd,
    )


def measure(data, compiled, streams, step):
    keys = []
    packed = {}
    for task, d, scores, lab, cal in compiled:
        for dom in sorted(set(d)) + ["ALL"]:
            if dom == "essay":
                continue
            mask = lab if dom == "ALL" else np.where(d == dom, lab, -1)
            if not (mask >= 0).any():
                continue
            parts = [prep(mask, scores[n].values, cal[n, task]) for n in ["rpa", "r0"]]
            take = [0, 1] if dom == "ALL" else [0]
            for i in take:
                keys.append((task, dom, ["auc", "f1"][i]))
            packed[task, dom] = (parts, take)

    def one(w):
        x = []
        for (task, dom), (both, ix) in packed.items():
            a, b = [curves(w[task[0]], z)[:, ix] for z in both]
            x.append(100 * (a - b))
        return np.column_stack(x)

    base = one({k: np.ones((1, len(v[0])), dtype=int) for k, v in data.items()})[0]
    draws = []
    for i in range(0, 4096, step):
        w = {
            k: bootstrap_groups(g, t, min(step, 4096 - i), streams[k])
            for k, (g, t) in data.items()
        }
        draws.append(one(w))
    return keys, base, np.vstack(draws)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["nts", "cache", "lookup", "panel", "cuts", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    cfg = rule_map(read(a.cuts))
    names = ["rpa", "r0"]
    sets = partition(a.nts, {k: token_data(a.cache, k) for k in SPLITS})
    labels = {}
    v = {}
    blocks = []
    for task in TASKS:
        k = task[0] + "_test"
        y = target(task, rows(a.nts, k))
        labels.setdefault(k, {})[task] = y
        v[k] = read(a.cache / (k + ".csv"))
        blocks.append((task, sets[k].domain.values, v[k], y, cfg))
    info, _ = structure(sets, labels, v, read(a.lookup), cfg, names)
    base = {k: (info[k]["base"], info[k]["domain"]) for k in "RH"}
    streams = {}
    for k, seq in zip("RH", np.random.SeedSequence(1283891).spawn(2)):
        strata = np.unique(base[k][1])
        streams[k] = {
            t: np.random.default_rng(r) for t, r in zip(strata, seq.spawn(len(strata)))
        }
    K, b, s = measure(base, blocks, streams, 48)
    first = band(K, b, s, "original")
    m = read(a.panel / "matched_key.csv")
    with np.load(a.panel / "mapping.npz") as ix:
        scores = read(a.cache / "panel.csv").iloc[ix["matched"]]
    dom = m.domain.values
    K, b, s = measure(
        {"R": (m.pair.values, dom)},
        [("R2", dom, scores, m.machine.values, cfg)],
        {"R": np.random.default_rng(1283892)},
        64,
    )
    second = band(K, b, s, "matched")
    assert len(first) == 25 and len(second) == 10
    both = pd.concat([first, second])
    for df in [first, second]:
        print(
            df.panel.iloc[0],
            len(df),
            (df.low > 0).sum(),
            (df.lower > 0).sum(),
            df.critical.iloc[0],
        )
        print(df[df.lower <= 0].round(3).to_string(index=False))
    a.output.mkdir(parents=True, exist_ok=False)
    both.to_csv(a.output / "simultaneous.csv", index=False)


if __name__ == "__main__":
    main()
