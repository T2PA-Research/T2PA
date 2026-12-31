"""Post-evaluation reductions of the fixed, paired RAID panel.

See graphics/README.md. Input frames have the original row order, one human
then one machine passage per pair. No threshold fitting or source selection.
Only group-level statistics are written. This reduction writes no text or single-passage scores.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

METHODS = (
    "entropy_native",
    "logp_native",
    "rank_native",
    "lrr_bf16",
    "irm",
    "fast",
    "binoculars",
    "fastsame",
    "temp07",
    "r0",
    "eq7",
    "rpa",
)


def summarize_panel(views, rules):
    """views[view] = (score columns, metadata, T2PA coordinates) as aligned DataFrames.
    rules[key] = (sign, original-scale cutoff) for RAID development F1.
    """
    blocks = []
    fixed = ("family", "domain", "model", "repeat", "pair", "decoding", "machine")
    assert set(views) == {"matched", "parent"}
    for view in ("matched", "parent"):
        score, m, detail = views[view]
        assert len(score) == len(detail) == len(m) == 2966
        assert all(d.index.equals(pd.RangeIndex(len(d))) for d in (score, m, detail))
        assert m.loc[:, fixed].equals(views["matched"][1].loc[:, fixed])
        np.testing.assert_array_equal(m.machine, np.tile([0, 1], 1483))
        np.testing.assert_array_equal(m.pair, np.repeat(np.arange(1483), 2))
        assert m.family.nunique() == 1483 and m.id.is_unique
        for name in ("family", "attack", "domain"):
            np.testing.assert_array_equal(m[name].values[::2], m[name].values[1::2])
        x = score.loc[:, METHODS].to_numpy(dtype=float)
        assert np.isfinite(x).all()
        sign, cut = np.array([rules[k] for k in METHODS], dtype=float).T
        assert np.isin(sign, [-1, 1]).all() and np.isfinite(cut).all()
        positive = (x - cut) * sign >= 0
        x = x * sign
        assert sign[-1] == 1
        L = (detail.direction + detail.offset).abs() - detail.offset
        pooled = (L + 0.375 * np.sign(detail.reverse) * np.sqrt(abs(detail.reverse))) / detail.scale
        np.testing.assert_allclose(pooled, x[:, -1], atol=1.0e-10, rtol=0)

        def summarize(mask):
            a = x[np.repeat(mask, 2)]
            pred = positive[np.repeat(mask, 2)]
            n = int(mask.sum())
            assert n > 0 and len(a) == 2 * n
            auc = (rankdata(a, axis=0, method="average")[1::2].sum(axis=0) - n * (n + 1) / 2) / (
                n * n
            )
            dif = a[1::2] - a[::2]
            order = ((dif > 0) + 0.5 * (dif == 0)).mean(axis=0)
            tp = pred[1::2].sum(axis=0)
            fp = pred[::2].sum(axis=0)
            return n, auc, order, 2 * tp / (n + tp + fp), tp, fp

        tags = m.iloc[1::2]
        for col, key in [
            ("domain", "domain"),
            ("model", "generator"),
            ("repeat", "repeat"),
            ("attack", "view"),
            ("decoding", "decoding"),
            (None, "pooled"),
        ]:
            if col == "attack" and view == "parent":
                continue
            for value in sorted(tags[col].unique()) if col else ["ALL"]:
                mask = (tags[col].values == value) if col else np.ones(len(tags), bool)
                n, auc, order, f1, tp, fp = summarize(mask)
                for j, name in enumerate(METHODS):
                    blocks.append(
                        (view, key, value, name, n, auc[j], order[j], f1[j], tp[j], fp[j])
                    )
    return {
        "panel_comparisons": pd.DataFrame(
            blocks, columns="split category stratum method pairs auc order f1 tp fp".split()
        )
    }


def validate_against(panel, original, controls):
    """Compare every overlapping score and count to the existing release."""
    key = ["split", "category", "stratum", "method"]
    tested = 0
    a = panel.set_index(key)
    assert a.index.is_unique
    for old in (original, controls):
        sel = old[old.method.isin(METHODS)]
        sel = sel[~((sel.split == "parent") & (sel.category == "view"))].set_index(key)
        assert sel.index.is_unique and not len(sel.index.difference(a.index))
        for new_col, old_col in [
            ("auc", "auc"),
            ("order", "concordance"),
            ("f1", "f1"),
            ("tp", "tp"),
            ("fp", "fp"),
            ("pairs", "n_pairs"),
        ]:
            np.testing.assert_allclose(a.loc[sel.index, new_col], sel[old_col], atol=1e-10, rtol=0)
        tested += len(sel)
    return tested


def edit_bins(version, axes):
    """Use a common, full-support grid for each coordinate. Include every HART source."""
    assert len(axes) == len(version) == 8000
    axes = axes.assign(location=((axes.direction + axes.offset).abs() - axes.offset) / axes.scale)
    out = []
    for label in ("location", "reverse"):
        V = axes[label].to_numpy()
        assert np.isfinite(V).all()
        step = 0.016 if label == "location" else 0.0125
        edges = np.arange(np.floor(V.min() / step), np.ceil(V.max() / step) + 1) * step
        for tag in ("H", "H-edit", "G", "G-edit"):
            X = V[version == tag]
            bins, _ = np.histogram(X, edges)
            assert bins.sum() == len(X) == 2000
            for j, num in enumerate(bins):
                out.append((tag, label, j, edges[j], edges[j + 1], int(num)))
    return pd.DataFrame(out, columns="version coordinate bin left right count".split())


def panel_policy(views, risk):
    """Transfer fixed RAID development thresholds without calibrating on matched inputs."""
    methods = ["rpa", "r0", "eq7", "fast", "binoculars"]
    rules = risk[(risk.task == "R2") & (risk.policy == "DEV05")]
    dev = rules.query("split=='dev'").set_index("method")
    result = []
    for view in ("matched", "parent"):
        f, m, _ = views[view]
        np.testing.assert_array_equal(m.machine, np.tile([0, 1], 1483))
        for method in methods:
            row = dev.loc[method]
            y = (f[method].to_numpy() - row.cut) * row.sign >= 0
            n = len(y) // 2
            tp, fp = y[1::2].sum(), y[::2].sum()
            if method in ("rpa", "r0", "eq7"):
                check = rules[(rules.split == view) & (rules.method == method)]
                assert len(check) == 1 and (tp, fp) == (check.iloc[0].tp, check.iloc[0].fp)
            result.append((view, method, n, tp, fp, tp / n, fp / n))
    return pd.DataFrame(result, columns="split method pairs tp fp recall fpr".split())


def rebuild(panel, cache, extra, matched, comparisons, nts, dual=None):
    """Aggregate the licensed replay inputs using the original development rules."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
    from panel_review import views
    from historical import read

    paired = views(panel, cache)
    direct = read(extra)
    details = read(cache / "panel_axes.csv")
    assert len(details) == len(direct) == 5399 and direct.columns.is_unique
    aligned = {}
    with np.load(panel / "mapping.npz", allow_pickle=False) as ix:
        for split, (scores, meta) in paired.items():
            j = ix[split]
            other = direct.iloc[j].reset_index(drop=True)
            head = details.iloc[j].reset_index(drop=True)
            with np.load(panel / (split + "_inputs.npz"), allow_pickle=False) as token:
                np.testing.assert_array_equal(head.positions, np.diff(token["offset"]) - 1)
            selected = pd.concat(
                [scores[["r0", "eq7", "rpa", "fastsame", "temp07"]], other], axis=1
            )
            assert selected.columns.is_unique and selected.index.equals(head.index)
            aligned[split] = (selected, meta, head)
    aggs = [read(matched / "new_aggregate.csv"), read(comparisons / "external_controls.csv")]
    rules = {}
    for frame in aggs:
        for r in frame[frame.method.isin(METHODS)].itertuples():
            assert rules.setdefault(r.method, (r.sign, r.cut)) == (r.sign, r.cut)
    result = summarize_panel(aligned, rules)
    validate_against(result["panel_comparisons"], *aggs)
    import os

    base = Path(os.environ.get("T2PA_RESULTS", Path(__file__).resolve().parents[1] / "results"))
    result["panel_policy"] = panel_policy(aligned, read(base / "risk.csv"))
    from benchmark import rows
    from explanations import types

    versions = types(rows(nts, "H_test"))
    result["edit_distributions"] = edit_bins(versions, read(cache / "H_test_axes.csv"))
    import diagnostics

    cuts = read(base / "cuts.csv").set_index(["method", "task"], verify_integrity=True)
    result.update(diagnostics.rebuild(nts, cache, cuts, dual))
    result["operation_pairs"] = diagnostics.within_operations(aligned, rules, METHODS)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["panel", "cache", "extra", "matched", "comparisons", "nts", "output"]:
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument(
        "--dual", type=Path, help="Directory of Fast-DetectGPT and Binoculars scores"
    )
    args = parser.parse_args()
    result = rebuild(
        args.panel, args.cache, args.extra, args.matched, args.comparisons, args.nts, args.dual
    )
    args.output.mkdir(exist_ok=False, parents=True)
    for name, frame in result.items():
        frame.to_csv(args.output / (name + ".csv"), index=False)
        print(name, len(frame))
