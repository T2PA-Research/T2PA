"""Cross-check inputs to the displays against the exported experimental aggregates."""

import numpy as np
from registry import CONFIG, DOMAIN, GEN, OPS, comparison, rank_gap, data
from records import main, follow
from paired_inputs import validate_against
from example import replay
from primary_figures import evidence
from pipeline import SOURCE, measured_layout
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
    assert d["doc"]["first"] + 4 <= d["doc"]["prefixes"] and d["flag"]
    np.testing.assert_allclose(d["q"].sum(), 1, atol=1e-14)
    np.testing.assert_allclose(d["D"], np.mean(np.log(d["total"] / (2 * d["pv"][:2]))), atol=1e-14)
    measured_layout(ET.parse(SOURCE).getroot())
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


if __name__ == "__main__":
    example_checks()
    match()
    structure()
