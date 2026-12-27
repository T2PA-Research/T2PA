"""Independent consistency checks on all numerical exports. No private samples required."""

from pathlib import Path
import argparse, hashlib, json
from dataclasses import asdict
import pandas as pd
import numpy as np
from tables import read, hist
from confirmed import decide
from original_controls import replay_ledger
from operating import wilson
from historical import old_table
from assignment import Parameters

ROOT = Path(__file__).resolve().parents[1]


def close(x, y):
    np.testing.assert_allclose(x, y, atol=5.0e-12, rtol=0, equal_nan=False)


def counts(t):
    assert t.tp.between(0, t.positive).all() and t.fp.between(0, t.n - t.positive).all()
    assert t.positive.between(1, t.n - 1).all()
    assert t.auc.between(0, 1).all() and t.f1.between(0, 1).all()
    close(t.f1, 2 * t.tp / (t.positive + t.tp + t.fp))
    if "fpr" in t:
        close(t.fpr, t.fp / (t.n - t.positive))
    if "concordance" in t:
        close(t.win + 0.5 * t.ties, t.concordance * t.n_pairs)
        close(t.n, 2 * t.n_pairs)
        close(t.positive, t.n_pairs)
    if "recall" in t:
        close(t.recall, t.tp / t.positive)


def original():
    t = read("historical_all")
    assert len(t) == 936 and t.method.nunique()==39 and not t.duplicated(["task", "domain", "method"]).any()
    counts(t)
    for label, g in hist().groupby(["task", "method"]):
        for k in ["tp", "fp", "n", "positive"]:
            assert (
                g.loc[g.domain == "ALL", k].item() == g.loc[g.domain != "ALL", k].sum()
            )
    for k in ("native_controls", "lrr_bf16", "source_scores", "risk", "transfer"):
        counts(read(k))
    q = read("cuts").set_index(["task", "method"])
    ix = pd.MultiIndex.from_frame(t[["task", "method"]])
    close(t.sign, q.loc[ix, "sign"].values)
    close(t.threshold, q.loc[ix, "cut"].values)
    z, b, m = old_table(t)
    for f, h in zip([z, b, m], ["historical42", "history_gate", "historical_means"]):
        pd.testing.assert_frame_equal(
            f.reset_index(drop=True), read(h), rtol=0, atol=2.0e-12
        )
    assert z.strict_win.all() and b["pass"].all()
    assert (abs(z.r0 - z.reference) <= z.half + 1e-12).all()
    a = read("baseline_provenance")
    d = read("extended_provenance")
    pd.testing.assert_frame_equal(
        d, replay_ledger(a, read("native_controls"), read("lrr_bf16")), check_exact=True
    )
    rows = d[d.distinct_entry]
    assert (
        len(rows) == 336
        and rows.replay_matches_log.all()
        and rows.replay_matches_print.sum() == 292
    )
    tab = hist().set_index(["task", "domain", "method"])
    cross = {
        "Entropy": "entropy_native",
        "LogPPL": "logp_native",
        "LRR": "lrr_bf16",
        "Log-Rank": "rank_native",
        "Fast-DetectGPT": "fast",
        "Binoculars": "binoculars",
        "IRM": "irm",
        "NTS": "r0",
    }
    for r in d.itertuples():
        c = tab.loc[(r.task, r.domain, cross[r.paper_method])]
        close(c[r.metric], r.replay_value)
        assert c.n == r.n and c.positive == r.positives
    assert read("source_groups").shared.eq(892).all()
    plan = json.loads((ROOT / "protocols/comparison.json").read_text())
    assert (
        plan["settings"] == asdict(Parameters())
        and sum(plan["counts"].values()) == 5426
    )
    assert plan["known_reference"] and plan["draws"] == 4096
    for name in ["selection", "confirmation"]:
        r = read(name)
        assert len(r) == 25 and r.endpoint.is_unique
        for m in ("r0", "eq7"):
            gap = r.rpa - r[m]
            for ix in [
                r.endpoint.str.contains("ALL_auc"),
                r.endpoint.str.contains("ALL_f1"),
                ~r.endpoint.str.contains("ALL_"),
            ]:
                assert gap[ix].mean() > 0
    print(
        "PASS aggregate definitions, calibration, 42 source entries, all eight rows and both holdouts"
    )


def files():
    known = set()
    for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
        h, k = line.split("  ", 1)
        p = ROOT / k
        assert (
            p.is_file()
            and p.resolve().is_relative_to(ROOT.resolve())
            and not p.is_symlink()
            and k not in known
        )
        with p.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == h, k
        known.add(k)
    print("PASS manifest", len(known))


def secondary():
    a = read("new_aggregate")
    stats = read("new_intervals")
    counts(a)
    pp = a.query("category=='pooled'").set_index(["split", "method"])
    meta = json.loads((ROOT / "protocols/sample.json").read_text())
    assert sum(meta["pairs_per_domain"].values()) == meta["retained_pairs"] == 1483
    assert meta["old_input_overlap"] == meta["old_normalized_overlap"] == 0
    for (s, m), g in a.query("category=='domain'").groupby(["split", "method"]):
        assert g.set_index("stratum").n_pairs.to_dict() == meta["pairs_per_domain"]
        for k in ["n", "positive", "tp", "fp", "win", "ties"]:
            close(g[k].sum(), pp.loc[(s, m), k])
    gate = json.loads((ROOT / "results/judgement.json").read_text())
    assert (
        gate["historical"]
        and gate["matched"]
        and gate["mechanism"]
        and gate["eligible"]
    )
    pred = decide(a[a.split.eq("matched")], stats[stats.split.eq("matched")])
    assert pred["meets_rule"] and pred["wins"] == 10
    for k, v in [
        ("wins", "wins"),
        ("domains", "domain_wins"),
        ("mean_domain_pp", "macro_delta_pp"),
        ("auc_gain", "auc_delta_pp"),
        ("f1_gain", "f1_delta_pp"),
    ]:
        close(gate[k], pred[v])
    assert (
        gate["locked"]
        == json.loads((ROOT / "protocols/comparison.json").read_text())["stages"][
            "terminal"
        ]
    )
    for name in [
        "historical_intervals",
        "source_intervals",
        "new_intervals",
        "transfer_ci",
    ]:
        z = read(name)
        close(z["delta_pp" if "delta_pp" in z else "gain"], 100 * (z.new - z.old))
        assert np.isfinite(z[["low", "high"]].values).all() and (z.low <= z.high).all()
    h = read("historical_intervals")
    d0 = h.query("task=='macro' and statistic=='auc'").set_index("reference")
    assert d0.loc["r0", "low"] > 0 and d0.loc["forward", "delta_pp"] > 0
    assert (
        stats.query(
            "split=='matched' and reference=='forward' and metric=='auc'"
        ).delta_pp.item()
        > 0
    )
    for task, group in h.groupby(["statistic", "reference"]):
        close(group[group.task == "macro"].new, group[group.task != "macro"].new.mean())
        close(group[group.task == "macro"].old, group[group.task != "macro"].old.mean())
    u = read("historical_all").query("task=='H2' and domain=='ALL'").set_index("method")
    for name, g in read("origin_contrasts").query("domain=='ALL'").groupby("method"):
        assert len(g) == 4
        close(g.auc.mean(), u.loc[name, "auc"])
    c = read("pair_changes")
    close(c.contribution_pp, c.change_pp * 0.25)
    close((c.recovered - c.lost) / c.comparisons, c.new - c.old)
    for name, g in c.groupby("reference"):
        close(g.contribution_pp.sum(), 100 * (u.loc["rpa", "auc"] - u.loc[name, "auc"]))
    s = read("source_scores")
    assert (
        s.query("policy=='excluded' and task=='R2' and domain=='ALL'").n.eq(2955).all()
    )
    r = read("risk")
    assert r.query("policy=='DEV05' and split=='dev'").fpr.le(0.05).all()
    z = r.query("split=='matched' and task=='R2'").set_index(["method", "policy"])
    assert (z.loc[("rpa", "F1"), "tp"], z.loc[("r0", "F1"), "tp"]) == (1229, 1245)
    assert (z.loc[("rpa", "DEV05"), "fp"], z.loc[("r0", "DEV05"), "fp"]) == (66, 55)
    for v in read("human_risk").itertuples():
        close(v.fpr, v.fp / v.n)
        close(wilson(v.fp, v.n), (v.low, v.high))
    t = read("timing_summary")
    assert (
        len(t) == 2 and set(t.method)=={"r0","rpa"}
        and t.n_texts.eq(144).all()
        and t.n_runs.eq(288).all()
        and t.forward_calls.eq(288).all()
    )
    num = read("numeric_audit")
    assert (
        len(num) == 156 and num.method.nunique()==39
        and num.flips.eq(0).all()
        and num.query("method=='rpa'").absolute_max.max() < 9e-15
    )
    print(
        "PASS independent panels, component comparisons, source census, edit counts, human and transfer cohorts"
    )


def uncertainty():
    s = read("simultaneous")
    a = (
        read("historical42")
        .query("section=='main'")
        .set_index(["task", "domain", "metric"])
    )
    b = (
        read("new_aggregate")
        .query("split=='matched' and category in ('domain','pooled')")
        .set_index(["method", "stratum"])
    )
    ci = (
        read("historical_intervals")
        .query("reference=='r0'")
        .set_index(["task", "statistic"])
    )
    fresh = (
        read("new_intervals")
        .query("reference=='r0' and split=='matched'")
        .set_index("metric")
    )
    assert (
        len(s) == 35 and not s.duplicated(["task", "domain", "metric", "panel"]).any()
    )
    close(s.upper, s.gain + s.standard_error * s.critical)
    close(s.lower, s.gain - s.standard_error * s.critical)
    for z in s.itertuples():
        if z.panel == "original":
            close(z.gain, a.at[(z.task, z.domain, z.metric), "gain_pp"])
            if z.domain == "ALL":
                c = ci.loc[z.task, z.metric]
                close([z.low, z.high], [c.low, c.high])
        elif z.panel == "matched":
            close(
                z.gain,
                100
                * (
                    b.loc[("rpa", z.domain), z.metric]
                    - b.loc[("r0", z.domain), z.metric]
                ),
            )
            if z.domain == "ALL":
                c = fresh.loc[z.metric]
                close([z.low, z.high], [c.low, c.high])
        else:
            raise ValueError(z)
    for name, n, i, j in [("original", 25, 24, 22), ("matched", 10, 8, 8)]:
        q = s[s.panel == name]
        assert len(q) == n and (q.low > 0).sum() == i and (q.lower > 0).sum() == j
        assert q.critical.nunique() == 1
    print("PASS paired differences, pointwise intervals and two simultaneous bands")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("use without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--files", action="store_true")
    opt = p.parse_args()
    if opt.files:
        files()
    original()
    secondary()
    uncertainty()
