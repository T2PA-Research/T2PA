"""Changes of pair order and binned distances to cutoffs fixed on development data.

No sample identifiers, logits, per-sample scores or text are written.
"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

EDIT_SCORES = (
    "rpa",
    "r0",
    "eq7",
    "forward",
    "reverse",
    "no_cap",
    "unweighted",
    "rotate",
    "no_slack",
    "uniform_prior",
    "fast",
    "binoculars",
)
SPLIT_KEYS = ("H_test", "E_all", "X_ar", "X_zh", "X_es", "X_fr")


def within_versions(records, passed, values, cuts):
    """Compare the same human / generated pair before and after editing either member."""
    d = pd.DataFrame(
        dict(
            family=[r["id"].split("/")[-1] for r in records],
            v=passed,
            i=np.arange(len(passed)),
            domain=[r["domain"] for r in records],
        )
    )
    assert len(d) == len(values) == 8000
    assert (d.groupby("family").domain.nunique() == 1).all()
    assert np.all((d.v.str.startswith("G")) == [r["task_level2"] for r in records])
    index = d.pivot(index="family", columns="v", values="i")
    assert index.shape == (2000, 4) and not index.isna().any().any()
    result = []
    for name in EDIT_SCORES:
        y = values[name].values * cuts.loc[(name, "H2"), "sign"]
        assert np.isfinite(y).all()

        def order(h, g):
            return np.sign(y[index[g]] - y[index[h]])

        orig = order("H", "G")
        for h, g in (("H", "G"), ("H-edit", "G"), ("H", "G-edit"), ("H-edit", "G-edit")):
            curr = order(h, g)
            # A tie contributes 1/2 to either orientation, as in the reported paired order.
            lost = np.maximum(orig - curr, 0).sum() / 2
            won = np.maximum(curr - orig, 0).sum() / 2
            before = (1 + orig).sum() / 2
            after = (1 + curr).sum() / 2
            assert before - lost + won == after
            result.append((name, h, g, len(curr), before, after, lost, won, (curr == 0).sum()))
    return pd.DataFrame(
        result, columns="method human machine pairs before after lost won ties".split()
    )


def within_operations(views, rules, methods):
    """Stratify both views by the matched operation. Both sides keep identical families."""
    score, m, _ = views["matched"]
    baseline, b, _ = views["parent"]
    for k in ("family", "model", "domain", "machine", "pair"):
        assert m[k].equals(b[k])
    np.testing.assert_array_equal(m.machine, np.tile([0, 1], 1483))
    np.testing.assert_array_equal(m.attack.values[::2], m.attack.values[1::2])
    signs = np.array([rules[k][0] for k in methods])
    result = []
    for tag, rows_in_view in m.groupby("attack", sort=True):
        idx = rows_in_view.index
        n = len(idx) // 2
        assert n == rows_in_view.family.nunique() and n > 0

        def evaluate(scores):
            a = scores.loc[idx, methods].to_numpy(float) * signs
            assert np.isfinite(a).all()
            auc = (rankdata(a, axis=0, method="average")[1::2].sum(axis=0) - n * (n + 1) / 2) / (
                n * n
            )
            return auc, (1 + np.sign(a[1::2] - a[::2])) / 2

        pauc, pair = evaluate(baseline)
        mauc, edit = evaluate(score)
        for j, key in enumerate(methods):
            p, t = pair[:, j], edit[:, j]
            result.append(
                (
                    tag,
                    key,
                    n,
                    pauc[j],
                    mauc[j],
                    p.sum(),
                    t.sum(),
                    np.maximum(p - t, 0).sum(),
                    np.maximum(t - p, 0).sum(),
                )
            )
    return pd.DataFrame(
        result,
        columns="stratum method pairs parent_auc matched_auc parent_correct matched_correct lost won".split(),
    )


def margins(rec, labels, scores, cuts, key):
    """Store count in bin k for signed score distance in [k/100,(k+1)/100)."""
    assert len(scores) == len(rec) and scores.index.equals(pd.RangeIndex(len(rec)))
    assert key in SPLIT_KEYS
    assert all(len(a) == len(rec) and np.isin(a, [-1, 0, 1]).all() for a in labels.values())
    if key == "E_all":
        groups = pd.DataFrame([(r["domain"], r["model"]) for r in rec], columns=["domain", "model"])
        groups = groups.groupby(["domain", "model"]).groups
    elif key == "H_test":
        groups = {("news", "ALL"): np.flatnonzero([r["domain"] == "news" for r in rec])}
    else:
        groups = {("news", "ALL"): np.arange(len(rec))}
    counts = []
    for (dom, model), idx in groups.items():
        for task, y in labels.items():
            for name in ("rpa", "r0"):
                c = cuts.loc[(name, task)]
                dist = (scores.loc[idx, name].values - c.cut) * c.sign
                assert np.isfinite(dist).all() and c.sign in (-1, 1)
                for flag in (0, 1):
                    a = dist[y[idx] == flag]
                    assert len(a) > 0
                    bins, n = np.unique(np.floor(a * 100).astype(int), return_counts=True)
                    assert n[bins >= 0].sum() == (a >= 0).sum()
                    counts.extend(
                        (key, dom, model, task, name, flag, k, j) for k, j in zip(bins, n)
                    )
    return pd.DataFrame(counts, columns="split domain model task method label bin count".split())


def targets_for(rec, key, make_target):
    if key == "E_all":
        return {"R2": np.array([r["label"] for r in rec])}
    return {task: make_target(task, rec) for task in ("H3", "H2", "H1")}


def rebuild(nts, cache, cuts, dual=None):
    from historical import read
    from benchmark import rows, target
    from explanations import types

    tables = {}
    bins = []
    for key in SPLIT_KEYS:
        rec = rows(nts, key)
        scores = read(cache / (key + ".csv"))
        if key == "H_test":
            extra = read((dual or cache.parent / "dual") / (key + ".csv"))
            assert list(extra) == ["fast", "binoculars"] and len(scores) == len(extra)
            vals = pd.concat([scores, extra], axis=1, verify_integrity=True)
            tables["edit_changes"] = within_versions(rec, types(rec), vals, cuts)
        bins.append(margins(rec, targets_for(rec, key, target), scores, cuts, key))
    tables["threshold_bins"] = pd.concat(bins, ignore_index=True)
    return tables
