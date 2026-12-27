"""Check the three follow-up studies against the main records. No model or text is needed."""

import numpy as np
from tables import D, hist
import pandas as pd

F = D / "followup"
TASKS = ["R2", "H3", "H2", "H1"]


def read(k):
    return pd.read_csv(F / f"{k}.csv")


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=5e-12)


def main():
    pooled = hist().query("domain=='ALL'").set_index(["method", "task"]).auc
    new = pd.read_csv(D / "new_aggregate.csv").query("category=='pooled'").set_index(["split", "method"])

    arms = read("identity_arms").set_index(["task", "method"]).auc
    for t in TASKS:
        close(arms[t, "rpa"], pooled["rpa", t])
    close(arms["matched", "rpa"], new.auc["matched", "rpa"])
    for r in read("identity_ci").itertuples():
        keys = TASKS if r.task == "macro" else [r.task]
        close(r.new, np.mean([arms[t, "rpa"] for t in keys]))
        close(r.old, np.mean([arms[t, r.reference] for t in keys]))
        close(r.delta_pp, 100 * (r.new - r.old))
        assert 0 < r.low <= r.delta_pp <= r.high

    c = read("external_controls")
    close(c.concordance * c.n_pairs, c.win + c.ties / 2)
    close(c.f1, 2 * c.tp / (c.positive + c.tp + c.fp))
    p = c[c.category == "pooled"].set_index(["split", "method"])
    for s in ("matched", "parent"):
        close(p.loc[(s, "rpa"), ["auc", "f1"]].astype(float), new.loc[(s, "rpa"), ["auc", "f1"]].astype(float))
    for r in read("external_intervals").itertuples():
        close([r.new, r.old], [p.loc[(r.split, "rpa"), r.metric], p.loc[(r.split, r.reference), r.metric]])

    s = read("small_intervals")
    close(s.delta_pp, 100 * (s.new - s.old))
    assert (s.low <= s.delta_pp).all() and (s.delta_pp <= s.high).all()
    for (m, ref), g in s[s.metric.isin(["auc", "f1"])].groupby(["metric", "reference"]):
        g = g.set_index("split")
        close(g.new["macro"], g.new[TASKS].mean())
        close(g.old["macro"], g.old[TASKS].mean())
    both = lambda m: pooled[m, "R2"] / 2 + (pooled[m, "H3"] + pooled[m, "H2"] + pooled[m, "H1"]) / 6
    for r in read("equal_corpora").itertuples():
        np.testing.assert_allclose([r.auc_equal_corpora, r.reference_auc], [both("rpa"), both(r.reference)], atol=1e-9)
        assert r.ci95_low_pp <= r.delta_pp <= r.ci95_high_pp
    e = read("small_essay")
    close(e.fpr, e.fp / e.n)
    print("PASS token permutations, additional-source baselines, second evaluator, equal-corpus weights")


if __name__ == "__main__":
    main()
