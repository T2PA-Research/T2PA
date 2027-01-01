"""Cross-check inputs to the displays against the exported experimental aggregates."""

import numpy as np
from registry import CONFIG, DOMAIN, GEN, OPS, comparison, rank_gap, data
from records import main, follow
from paired_inputs import validate_against
from example import replay
from primary_figures import evidence
from pipeline import SOURCE, measured_layout, editable, sync_observed_frames
from xml.etree import ElementTree as ET


def example_checks():
    from assignment import posterior, score
    from primary_figures import matrices

    vals = []
    for p in matrices():
        e, g = evidence(p, [0, 1, 2])
        z = np.log(p)
        mu = (p * z).sum(1)
        q = posterior(z[:, :3], np.arange(3), np.zeros(3), -mu)
        v = score(
            q,
            dict(
                z=z.diagonal(),
                logz=np.zeros(3),
                mu=mu,
                var=(p * (z - mu[:, None]) ** 2).sum(1),
                edelta=np.zeros(3),
            ),
        )[1]
        np.testing.assert_allclose(e, v["reverse"], atol=1e-12)
        np.testing.assert_allclose(q["logq"][:, 1], np.log(g[1][0]), atol=1e-12)
        vals.append(e)
    assert vals[0] < 0 < vals[1]
    d = replay()
    window = d["doc"]["window"]
    counts = d["doc"]["counts"]
    assert len(counts) == len(window) == 6 and all(c >= 1 for c in counts)
    assert counts[1] == counts[-1] == 2 and counts[2] == counts[4] != counts[3]
    assert d["doc"]["first"] + 4 <= d["doc"]["prefixes"] and d["flag"]
    np.testing.assert_allclose(d["q"].sum(), 1, atol=1e-14)
    np.testing.assert_allclose(d["D"], np.mean(np.log(d["total"] / (2 * d["pv"][:2]))), atol=1e-14)
    svg = ET.parse(SOURCE)
    measured_layout(svg.getroot())
    drawing = editable()
    first = ET.tostring(drawing.getroot())
    assert first == ET.tostring(ET.parse(SOURCE.with_suffix(".drawio")).getroot())
    sync_observed_frames(svg, drawing)
    assert first == ET.tostring(drawing.getroot())
    print("Worked examples, passage score and vector marks verified")


def match():
    f = data("panel_comparisons")
    tested = validate_against(f, main("new_aggregate"), follow("external_controls"))
    assert tested == 360 and len(f) == 720
    assert sorted(f.method.unique()) == sorted(CONFIG)
    assert (f.groupby(["split", "category", "method"]).pairs.sum() == 1483).all()
    assert f[["auc", "f1", "order"]].apply(lambda x: x.between(0, 1).all()).all()
    assert (f.tp.between(0, f.pairs) & f.fp.between(0, f.pairs)).all()
    np.testing.assert_allclose(f.f1, 2 * f.tp / (f.pairs + f.tp + f.fp), atol=1e-12)
    for (split, method), s in f.groupby(["split", "method"]):
        counts = s.groupby("category")[["tp", "fp"]].sum()
        assert (counts.nunique() == 1).all()
        np.testing.assert_allclose(
            (s.order * s.pairs).groupby(s.category).sum(),
            s.loc[s.category == "pooled", "order"].item() * 1483,
            atol=1e-8,
            rtol=0,
        )
    for field, names in [("domain", DOMAIN), ("generator", GEN), ("view", OPS)]:
        rank, gap, winner = rank_gap(comparison("matched", field, list(names)))
        if field == "generator":
            assert rank.idxmax() == "gpt3" and rank.max() == 7
            assert gap.idxmin() == "gpt4" and round(gap.min(), 2) == -7.87
        print(
            field,
            int((rank == 1).sum()),
            "of",
            len(rank),
            "first in AUROC, worst margin",
            round(min(gap), 2),
            "pp",
        )
    y = data("panel_policy")
    assert len(y) == 10 and not y.duplicated(["split", "method"]).any()
    np.testing.assert_allclose(y.tp / y.pairs, y.recall)
    np.testing.assert_allclose(y.fp / y.pairs, y.fpr)
    prev = main("risk").query("policy=='DEV05' and split in ['matched','parent']")
    merged = y.merge(prev, on=["method", "split"], validate="one_to_one")
    assert len(merged) == 6
    for key in ("recall", "fpr", "tp", "fp"):
        np.testing.assert_allclose(merged[key + "_x"], merged[key + "_y"], atol=1e-10)
    print(
        len(f), "panel entries,", tested, "overlapping entries and fixed threshold counts verified"
    )


def structure():
    z = data("type_strata")
    hist = data("type_joint")
    assert hist.types.gt(0).all() and hist.types.sum() == z.types.sum() == 234839
    assert not hist.duplicated(["C_bin", "D_bin"]).any() and hist.D_bin.min() >= 0
    assert hist.loc[hist.C_bin < 0, "types"].sum() == 4059
    assert set(z.machine) == {0, 1} and set(z.bin) == set(range(5)) and len(z) == 10
    assert (z["positive"] + z["floor"] <= z.types).all()
    assert z.groupby("machine").passages.nunique().eq(1).all()
    assert z.groupby("machine").passages.first().sum() == 1565
    np.testing.assert_allclose(z.groupby("machine").weight.sum(), 1)
    b = z.pivot(index="bin", columns="machine", values="contribution")
    delta = b[1] - b[0]
    print(
        int(z.types.sum()),
        "passage-type pairs, mean A",
        b.sum().round(6).to_list(),
        "singleton share",
        round(delta.iloc[0] / delta.sum(), 6),
    )
    v = main("version_stats").query("domain=='ALL'").set_index(["version", "statistic"])
    bins = data("edit_distributions")
    for (ver, k), g in bins.groupby(["version", "coordinate"]):
        g = g.sort_values("bin")
        assert g["count"].sum() == 2000
        np.testing.assert_allclose(g.left.values[1:], g.right.values[:-1])
        mean = v.loc[(ver, k), "mean"]
        assert (
            np.average(g.left, weights=g["count"])
            <= mean
            <= np.average(g.right, weights=g["count"])
        )
    t = main("origin_contrasts").query("domain=='ALL'").groupby("method").auc.mean()
    control = main("historical_all").query("domain=='ALL' and task=='H2'").set_index("method")
    np.testing.assert_allclose(t, control.loc[t.index, "auc"], rtol=0, atol=1e-12)
    z = main("pair_changes")
    assert set(z.comparisons) == {4000000}
    np.testing.assert_allclose(
        z.change_pp, 100 * (z.recovered - z.lost) / z.comparisons, atol=1e-10
    )
    np.testing.assert_allclose(z.change_pp / 4, z.contribution_pp, atol=1e-10)
    print("HART distributions, four version blocks and pair reversals verified")


def transition_checks():
    """Resolve all three displays back to counts in the frozen evaluation tables."""
    ops = data("operation_pairs")
    assert len(ops) == len(OPS) * len(CONFIG)
    close = lambda a, b: np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
    for field in ("lost", "won", "parent_correct", "matched_correct"):
        assert ops[field].between(0, ops.pairs).all()
    close(ops.matched_correct, ops.parent_correct - ops.lost + ops.won)
    c = data("panel_comparisons")
    s = ops.merge(
        c.query("category=='view'"), on=["stratum", "method", "pairs"], validate="one_to_one"
    )
    assert len(s) == len(ops)
    close(s.matched_auc, s.auc)
    close(s.matched_correct, s.order * s.pairs)
    parent = c.query("category=='pooled' and split=='parent'").set_index("method")
    close(
        ops.groupby("method").parent_correct.sum().reindex(parent.index),
        parent.order * parent.pairs,
    )
    ctrl = ops.query("stratum=='none'")
    assert len(ctrl) == len(CONFIG) and (ctrl.lost + ctrl.won).eq(0).all()
    close(ctrl.matched_auc, ctrl.parent_auc)
    a = data("edit_changes")
    assert set(a.pairs) == {2000} and len(a) == 48
    assert (a.groupby("method").before.nunique() == 1).all()
    close(a.before - a.lost + a.won, a.after)
    assert a.query("method=='rpa'").ties.eq(0).all()
    d = (
        main("origin_contrasts")
        .query("domain=='ALL'")
        .rename(columns={"negative": "human", "positive": "machine"})
    )
    v = d.merge(
        a,
        on=["method", "human", "machine", "pairs"],
        validate="one_to_one",
        suffixes=("", "_check"),
    )
    assert len(v) == len(d) == 40
    close(v.same_source * v.pairs, v.after)
    close(v.ties, v.ties_check)
    counts = data("threshold_bins")
    assert counts["count"].gt(0).all() and set(counts.label) == {0, 1}
    hist = main("historical_all")
    trans = main("transfer")
    keys = ["split", "domain", "model", "task", "method"]
    assert not counts.duplicated(keys + ["label", "bin"]).any()
    blocks = counts.groupby(keys)
    assert len(blocks) == 2 * (8 + 5 * 3)
    for (split, domain, model, task, method), group in blocks:
        if split == "H_test":
            ref = hist.loc[(hist.task == task) & (hist.method == method) & (hist.domain == domain)]
        else:
            ref = trans.loc[
                (trans.split == split)
                & (trans.calibration == task)
                & (trans.method == method)
                & (trans.model == model)
            ]
            if split == "E_all":
                ref = ref[ref.domain == domain]
        assert len(ref) == 1
        ref = ref.iloc[0]
        assert group["count"].sum() == ref.n
        assert group.loc[group.label == 1, "count"].sum() == ref.positive
        for label, total in [(0, ref.fp), (1, ref.tp)]:
            assert group.loc[(group.bin >= 0) & (group.label == label), "count"].sum() == total, (
                split,
                domain,
                model,
                task,
                method,
                label,
            )
    print(
        len(ops),
        "matched strata,",
        len(a),
        "edit transitions and",
        len(blocks),
        "cutoff histograms verified",
    )


def transfer_comparison():
    """Check the four languages at each of the three English calibrations."""
    t = main("transfer")
    scores = t.loc[t.split.str.startswith("X_") & t.method.isin(["rpa", "reverse"])]
    auc = scores.pivot(index=["split", "calibration"], columns="method", values="auc")
    assert auc.shape == (12, 2) and np.isfinite(auc.to_numpy()).all()
    gap = 100 * (auc["reverse"] - auc["rpa"])
    assert (gap > 0).sum() == 5
    assert round(gap.loc[("X_es", "H2")], 2) == 5.83
    assert round(gap.loc[("X_fr", "H2")], 2) == 2.06
    print("Reverse-only AUROC exceeds T2PA on", int((gap > 0).sum()), "of", len(gap), "transfers")


if __name__ == "__main__":
    example_checks()
    match()
    structure()
    transition_checks()
    transfer_comparison()
