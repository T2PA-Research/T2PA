"""Read held-out column permutations, verifying exact tokens and the unmodified score.

This is an explanatory AUROC comparison only. The direction stays fixed.
Each of three draws forms an alternative matrix, then their scores are averaged.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from benchmark import TASKS, SPLITS, rows, target, partition
from randomize import COHORTS, SEEDS, CASES
from historical import read, structure, token_data, rule_map
from paired import bootstrap
from confirmed import compare

BASE = ["rpa", *CASES]
REPLICATES = [f"{case}_{seed}" for case in CASES for seed in SEEDS]


def merge(key, source, cache):
    orig = read(cache / (key + ".csv")).rpa.values
    ids, edge = token_data(cache, key)
    coll = []
    for i in range(0, len(orig), 48):
        j = min(len(orig), i + 48)
        with np.load(source / key / f"{i:05d}.npz", allow_pickle=False) as z:
            assert tuple(z["modes"]) == CASES and tuple(z["seeds"]) == SEEDS
            np.testing.assert_array_equal(z["index"], np.arange(i, j))
            np.testing.assert_array_equal(z["ids"], ids[edge[i] : edge[j]])
            np.testing.assert_array_equal(z["offset"], edge[i : j + 1] - edge[i])
            coll.append(z["scores"])
    v = np.concatenate(coll)
    assert v.shape == (len(orig), 7) and np.isfinite(v).all()
    # No fitting or tuning of direction on any replacement.
    np.testing.assert_array_equal(v[:, 0], orig)
    df = pd.DataFrame(v, columns=["rpa", *REPLICATES])
    for mode in CASES:
        df[mode] = df[[f"{mode}_{s}" for s in SEEDS]].mean(axis=1)
    return df


def examine(a):
    cfg = rule_map(read(a.cuts))
    for task in TASKS:
        assert cfg["rpa", task][0] == 1
        for name in CASES:
            cfg[name, task] = cfg["rpa", task]
    table = {k: merge(k, a.randomized, a.cache) for k in COHORTS}
    aligned = partition(a.nts, {k: token_data(a.cache, k) for k in SPLITS})
    labels = {}
    items = []

    def records(task, y, df):
        keep = y >= 0
        for m in BASE + REPLICATES:
            items.append(
                dict(
                    task=task,
                    method=m,
                    n=int(keep.sum()),
                    auc=roc_auc_score(y[keep], df[m].values[keep]),
                )
            )

    for task in TASKS:
        key = task[0] + "_test"
        y = target(task, rows(a.nts, key))
        labels.setdefault(key, {})[task] = y
        records(task, y, table[key])
    info, arms = structure(aligned, labels, table, read(a.lookup), cfg, BASE)
    ci, _ = bootstrap(info, arms, "rpa", seed=1283891, iterations=4096)
    a1 = ci[ci.statistic.eq("auc")]
    fields = ["task", "reference", "draws", "new", "old", "delta_pp", "low", "high"]
    parts = [a1[fields]]
    with np.load(a.panel / "mapping.npz", allow_pickle=False) as z:
        p = table["panel"].iloc[z["matched"]].reset_index(drop=True)
    m = read(a.panel / "matched_key.csv")
    records("matched", m.machine.values, p)
    _, a2, _ = compare(
        "matched", p[BASE], m, cfg, seed=1283892, steps=4096, focus="rpa", report=BASE
    )
    parts.append(a2[a2.metric.eq("auc")].rename(columns={"split": "task"})[fields])
    t = pd.concat(parts, ignore_index=True)
    raw = pd.DataFrame(items)
    j = raw.pivot(index="task", columns="method", values="auc")
    j.loc["macro"] = j.loc[list(TASKS)].mean()
    for item in t.itertuples():
        np.testing.assert_allclose(
            [item.new, item.old],
            [j.loc[item.task, "rpa"], j.loc[item.task, item.reference]],
            rtol=0,
            atol=1e-13,
        )
    a.output.mkdir(parents=True, exist_ok=False)
    t.to_csv(a.output / "identity_ci.csv", index=False)
    raw.to_csv(a.output / "identity_arms.csv", index=False)
    print(t.round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("nts", "cache", "randomized", "cuts", "panel", "lookup", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    examine(p.parse_args())
