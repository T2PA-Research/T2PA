"""Recompute the equal-corpus sensitivity from the recreated test scores. CPU only.

RAID receives weight 1/2 and each HART task 1/6. The primary paired source-group draws
are regenerated with the committed directions and thresholds. The script first requires
agreement with the 40 archived primary interval rows for these detectors, then reweights
the task differences within each draw and compares the result with
results/followup/equal_corpora.csv. It writes no files.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark import SPLITS, TASKS, partition, rows, target
from historical import read, rule_map, structure, token_data
from paired import bootstrap

RESULTS = Path(__file__).resolve().parents[1] / "results"
METHODS = ("rpa", "r0", "tdp", "crc", "forward")
WEIGHTS = np.array([1 / 2, 1 / 6, 1 / 6, 1 / 6])  # order of TASKS: R2, H3, H2, H1
SEED, DRAWS = 1283891, 4096
KEYS = ["method", "reference", "groups", "task", "statistic"]


def inputs(nts, cache, lookup):
    """Same alignment, labels, source groups and calibration as historical.py."""
    frames = partition(nts, {k: token_data(cache, k) for k in SPLITS})
    labels, scores = {}, {}
    for k in ("R_test", "H_test"):
        records = rows(nts, k)
        labels[k] = {t: target(t, records) for t in TASKS if t[0] == k[0]}
        table = read(cache / (k + ".csv"))
        missing = set(METHODS) - set(table)
        if missing or len(table) != len(records):
            raise ValueError(f"{k}: missing columns {sorted(missing)} or wrong length")
        scores[k] = table[list(METHODS)]
        if not np.isfinite(scores[k].to_numpy()).all():
            raise ValueError(f"{k}: nonfinite score")
    cuts = rule_map(read(RESULTS / "cuts.csv"))
    return structure(frames, labels, scores, read(lookup), cuts, METHODS)


def check_primary(table):
    """The regenerated draws must reproduce the archived primary intervals."""
    old = read(RESULTS / "historical_intervals.csv")
    old = old[old.reference.isin(METHODS[1:])]
    a, b = (x.sort_values(KEYS).reset_index(drop=True) for x in (old, table[old.columns]))
    if len(a) != 40 or a.duplicated(KEYS).any():
        raise ValueError("expected 40 archived primary rows")
    pd.testing.assert_frame_equal(a, b, rtol=0, atol=5e-12)
    return len(a)


def reweight(info):
    """Weighted AUROCs and percentile intervals of the paired differences, in points."""
    if tuple(info["order"]) != METHODS or tuple(info["tasks"]) != tuple(TASKS):
        raise ValueError("unexpected method or task order")
    n = len(METHODS)
    if info["point"].shape != (n, 4, 2) or info["draws"].shape != (DRAWS, n, 4, 2):
        raise ValueError("unexpected bootstrap shape")
    point = info["point"][:, :, 0] @ WEIGHTS
    draws = info["draws"][:, :, :, 0] @ WEIGHTS
    out = []
    for i, name in enumerate(METHODS[1:], 1):
        low, high = np.quantile(100 * (draws[:, 0] - draws[:, i]), [0.025, 0.975])
        gain = 100 * (point[0] - point[i])
        out.append((METHODS[0], name, point[0], point[i], gain, low, high))
    names = ["method", "reference", "auc_equal_corpora", "reference_auc"]
    return pd.DataFrame(out, columns=names + ["delta_pp", "ci95_low_pp", "ci95_high_pp"])


def check_weighted(table):
    """Agreement to the ten stored decimals, for the same four rows in the same order."""
    old = read(RESULTS / "followup" / "equal_corpora.csv")
    if len(old) != 4 or list(old) != list(table):
        raise ValueError("unexpected equal-corpus file")
    pd.testing.assert_frame_equal(old, table, rtol=0, atol=5.1e-11)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for k in ("nts", "cache", "lookup"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("use without -O")
    info, arms = inputs(a.nts, a.cache, a.lookup)
    table, draws = bootstrap(info, arms, focus="rpa", seed=SEED, iterations=DRAWS)
    print("PASS primary intervals", check_primary(table), "rows", flush=True)
    result = reweight(draws)
    print(result.to_string(index=False, float_format=lambda x: f"{x:.10f}"), flush=True)
    check_weighted(result)
    print("PASS equal-corpus sensitivity", len(result), "rows")


if __name__ == "__main__":
    main()
