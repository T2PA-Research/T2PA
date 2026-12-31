"""Supplementary tables. Reported and newly measured rows stay separate."""

from tabstyle import (
    read,
    write,
    num,
    gain,
    bold,
    head,
    group,
    rules,
    best,
    row,
    SEVEN,
    NAME,
    SET,
)
from registry import data, operation_flow, DOMAIN, DN, GEN, OPS, HART, TASKS, MODEL, comparison
import numpy as np
import pandas as pd

ROWS = SEVEN + ["fastsame", "temp07", "r0", "eq7", "rpa"]
shorter = dict(NAME, fastsame="Fast (base)", fast="Fast", eq7="Joint NTS")
source = {
    "entropy_native": "gehrmann2019gltr",
    "logp_native": "ma2026nts",
    "rank_native": "mitchell2023detect",
    "lrr_bf16": "su2023detectllm",
    "fast": "bao2024fast",
    "binoculars": "hans2024bino",
    "irm": "liu2025irm",
    "temp07": "kempton2025temp",
    "r0": "ma2026nts",
}


def compare(name, t, header, marks=None, cites=False, precision=4):
    assert len(header) == t.shape[0] and set(t.columns) == set(ROWS)
    t = t[ROWS]
    assert np.isfinite(t.to_numpy()).all()
    body = (marks or []) + [row("Score", *header)]
    for m in ROWS:
        if m == ROWS[0]:
            body.append(
                r"\midrule"
                if name in ("sample", "samplef", "sampleorder")
                else group(len(header) + 1, "Zero-shot detectors")
            )
        if m == "fastsame":
            body.append(
                r"\midrule"
                if name in ("sample", "samplef", "sampleorder")
                else group(len(header) + 1, "Single-model controls and temperature scores")
            )
        namecol = NAME[m] if cites else shorter[m]
        if cites and m in source:
            namecol += r" \citep{" + source[m] + "}"
        if m == "lrr_bf16" and cites:
            namecol += r"$^{*}$"
        if m == "rpa":
            namecol = bold(namecol)
        v = t[m].to_numpy()
        body.append(
            row(namecol, *best([num(x, precision) for x in v], v, t.max(axis=1).to_numpy()))
        )
    write(name, "l" + "r" * len(header), body)


def blocks():
    # The unit of each column is the original group, never a mean of rounded values.
    for key, metric in [("sample", "auc"), ("samplef", "f1"), ("sampleorder", "order")]:
        t = pd.concat(
            [
                comparison("matched", "domain", DOMAIN, metric),
                comparison("matched", "pooled", ["ALL"], metric),
                comparison("parent", "pooled", ["ALL"], metric),
            ],
            ignore_index=True,
        )
        compare(key, t, DN + [bold("All"), bold("Parent")])
    t = comparison("matched", "generator", list(GEN))
    headers = [
        "GPT-2",
        "Llama-C",
        "Mistral",
        "Mis-C",
        "MPT",
        "MPT-C",
        "Cohere",
        "Coh-C",
        "ChatGPT",
        "GPT-3",
        "GPT-4",
    ]
    compare("generator", t, headers)
    t = comparison("matched", "view", list(OPS))
    headers = [
        "None",
        "Zero",
        "Glyph",
        "Space",
        "Para.",
        "Typo",
        "Num.",
        "Spell",
        "Art.",
        "Case",
        "Reph.",
        "Syn.",
    ]
    display = dict(zip(OPS, headers, strict=True))
    keys = list(operation_flow().index)
    compare("allops", t.loc[keys], [display[k] for k in keys])
    t = pd.concat(
        [
            read("historical_all"),
            read("native_controls").query("method!='lrr_ratio'"),
            read("lrr_bf16"),
        ]
    )
    t = t[t.method.isin(ROWS)]
    assert not t.duplicated(["task", "domain", "method"]).any()

    def panel(k, labs, stat):
        return t[t.task == k].pivot(index="domain", columns="method", values=stat).loc[labs, ROWS]

    for metric, suffix, other in [("auc", "auc", "f1"), ("f1", "f", "auc")]:
        u = pd.concat(
            [panel("R2", DOMAIN + ["ALL"], metric), panel("R2", ["ALL"], other)], ignore_index=True
        )
        compare(
            "raid" + suffix,
            u,
            DN + [bold("All"), bold({"f1": "F1", "auc": "AUC"}[other])],
            cites=metric == "auc",
            precision=3 if metric == "auc" else 4,
        )
        h = pd.concat([panel(k, HART + ["ALL"], metric) for k in TASKS[1:]], ignore_index=True)
        labels = ["ArX.", "Writ.", "News", "Essay", bold("All")] * 3
        marks = [row("", *[head(5, SET[k]) for k in TASKS[1:]]), rules(2, 3, 5)]
        compare("hart" + suffix, h, labels, marks, precision=3)
    body = [
        row("", head(10, "RAID"), head(5, "HART L2")),
        rules(2, 1, 10) + rules(12, 1, 5),
        row(
            "Detector",
            *DN,
            bold("All"),
            bold("F1"),
            "ArX.",
            "Writ.",
            "News",
            bold("All"),
            bold("F1"),
        ),
        group(16, "Supervised detectors, reported"),
    ]
    df = data("supervised_reference")
    assert set(df.method) == {"RADAR", "ImBD", "Ghostbuster", "BiScope", "TS-RF"}
    for r in df.itertuples(index=False):
        v = list(r)[1:-1]
        body.append(row(r.method, *[num(x, 2 if i in (9, 14) else 3) for i, x in enumerate(v)]))
    body.append(group(16, "Frozen evaluator, measured"))
    for m in ["r0", "rpa"]:
        vals = []
        for task, doms in [("R2", DOMAIN), ("H2", HART[:3])]:
            vals += (
                panel(task, doms + ["ALL"], "auc")[m].tolist()
                + panel(task, ["ALL"], "f1")[m].tolist()
            )
        body.append(row(NAME[m], *[num(v, 3) for v in vals]))
    write("supervised", "l" + "r" * 10 + r"@{\extracolsep{\fill}\hspace{5pt}}" + "r" * 5, body)


def transfer_blocks():
    t = read("transfer")
    base = read("historical_all").set_index(["task", "domain", "method"])
    lan = t[t.split != "E_all"].set_index(["split", "calibration", "method"])
    known = data("published_languages").set_index(["detector", "level", "language"])
    ls = ["en", "fr", "es", "zh", "ar"]
    body = [
        row("", *[head(5, SET[k]) for k in TASKS[1:]]),
        rules(2, 3, 5),
        row("Score", *(["EN", "FR", "ES", "ZH", "AR"] * 3)),
        group(16, "Reported AUROC"),
    ]
    for m in ("IRM", "Fast-DetectGPT", "Binoculars", "NTS"):
        values = [known.loc[(m, int(k[-1]), lang), "auroc"] for k in TASKS[1:] for lang in ls]
        body.append(row("Fast" if m.startswith("Fast") else m, *[num(v, 3) for v in values]))
    body.append(group(16, "Measured AUROC"))
    for m, name in [
        ("r0", "NTS"),
        ("eq7", "Joint"),
        ("forward", "Forward"),
        ("reverse", "Reverse"),
        ("rpa", "T2PA"),
    ]:
        values = []
        for k in TASKS[1:]:
            for lang in ls:
                a = base.loc[(k, "news", m)] if lang == "en" else lan.loc[("X_" + lang, k, m)]
                q = known.loc[("NTS", int(k[-1]), lang)]
                assert a.n == q.n and a.positive == q.positive
                values.append(num(a.auc, 3))
        body.append(row(name, *values))
    write("crosslang", "l" + "r" * 15, body)
    a = t[t.split == "E_all"].set_index(["domain", "model", "method"])
    body = [
        row("", "", head(5, "AUROC"), head(5, "F1")),
        rules(3, 2, 5),
        row("Domain", "Model", *(["Fast", "Bino.", "NTS", "T2PA", r"$\Delta$"] * 2)),
    ]
    for d, display in [("writing", "Writing"), ("xsum", "XSum"), ("ALL", "Pooled")]:
        body.append(r"\midrule")
        for j, k in enumerate(([None] if d == "ALL" else list(MODEL) + [None])):
            entries = []
            for metric in ["auc", "f1"]:
                b = [a.loc[(d, k or "ALL", m), metric] for m in ["fast", "binoculars", "r0", "rpa"]]
                entries += best([num(u) for u in b], b, [max(b)] * len(b)) + [
                    gain(100 * (b[-1] - b[-2]))
                ]
            body.append(row(display if j == 0 else "", MODEL.get(k, "All"), *entries))
    write("evobench", "ll" + "r" * 10, body)


def speed():
    body = [
        row("Score", "Passes", "Time", "Mean", "P95", "Peak"),
        group(6, "A40, reported (ms and GB)"),
    ]
    for r in data("timing_reference").itertuples(index=False):
        body.append(row(r.method, "--", f"{1000 * r.seconds:.0f}", "--", "--", f"{r.gb:.2f}"))
    body.append(group(6, "RTX 3090, measured (ms and MiB)"))
    t = read("timing_summary").set_index("method")
    for m in ("r0", "rpa"):
        q = t.loc[m]
        assert q.forward_calls % q.n_runs == 0
        body.append(
            row(
                NAME[m],
                int(q.forward_calls // q.n_runs),
                f"{q.median_ms:.1f}",
                f"{q.mean_ms:.1f}",
                f"{q.p95_ms:.1f}",
                round(q.peak_mib),
            )
        )
    write("timing", "lrrrrr", body, 4)


def counts():
    op = read("risk").query("policy=='DEV05' and split=='test'").set_index(["task", "method"])
    extra = data("panel_policy").set_index(["split", "method"])
    scores = ["r0", "eq7", "fast", "binoculars", "rpa"]
    b = [
        row("", *[head(3, k) for k in ["NTS", "Joint NTS", "Fast", "Binoculars", "T2PA"]]),
        rules(2, 5, 3),
        row("Sample", *["TP", "FP", "Recall"] * 5),
    ]
    for count, task in enumerate(TASKS + ["matched", "parent"]):
        if count in (0, 4):
            b.append(r"\midrule")
        numbers = []
        for m in scores:
            site = (op if task in TASKS else extra).loc[(task, m)]
            numbers.extend([f"{int(site.tp):,}", int(site.fp), f"{100 * site.recall:.1f}"])
        b.append(row(SET[task], *numbers))
    write("op_counts", "l" + "r" * 15, b)


def pairbreak():
    frame = read("pair_changes").set_index(["reference", "negative", "positive"])
    rows = [
        row(
            "Reference",
            "Human",
            "Machine",
            "Before",
            "After",
            "Won",
            "Lost",
            r"$\Delta$",
            r"$\Delta/4$",
        )
    ]
    for m, lab in [("r0", "NTS"), ("forward", "Forward"), ("rotate", "Rotated")]:
        rows.append(r"\midrule")
        for i, (h, g) in enumerate(
            [("H", "G"), ("H-edit", "G"), ("H", "G-edit"), ("H-edit", "G-edit")]
        ):
            r = frame.loc[m, h, g]
            assert r.comparisons == 4000000
            np.testing.assert_allclose(
                (r.recovered - r.lost) / r.comparisons, r.new - r.old, atol=1e-12
            )

            def labstr(k):
                return "$" + k.replace("-edit", r"^{\ast}") + "$"

            rows.append(
                row(
                    lab if i == 0 else "",
                    labstr(h),
                    labstr(g),
                    num(r.old),
                    num(r.new),
                    f"{r.recovered:,.0f}",
                    f"{r.lost:,.0f}",
                    gain(r.change_pp),
                    gain(r.contribution_pp),
                )
            )
    write("pairbreak", "lllrrrrrr", rows)


def rank_summary():
    """All strata, including sparse groups and strata where an alternative leads."""
    from registry import LABEL, rank_gap
    from appendix_tables import VIEW, MODEL as GENERATORS, DOMAINS

    src = data("panel_comparisons").query("split=='matched' and method=='rpa'")
    for name, factor, lab, category in [
        ("strata_domain", "domain", DOMAINS, "Domain"),
        ("strata_generator", "generator", GENERATORS, "Generator"),
        ("strata_view", "view", VIEW, "Operation"),
    ]:
        tt = src[src.category == factor].set_index("stratum", verify_integrity=True)
        tags = (
            list(operation_flow().index)
            if factor == "view"
            else sorted(tt.index, key=lambda k: lab.get(k, k).lower())
        )
        assert len(tags) == {"domain": 8, "generator": 11, "view": 12}[factor]
        b = [
            row("", "", head(6, "AUROC"), head(4, "F1")),
            rules(3, 1, 6) + rules(9, 1, 4),
            row(
                category,
                "Pairs",
                "NTS",
                "T2PA",
                r"$\Delta$",
                "Rank",
                "Best other",
                r"$\Delta^*$",
                "T2PA",
                "Rank",
                "Best other",
                r"$\Delta^*$",
            ),
            r"\midrule",
        ]
        auc = comparison("matched", factor, tags, "auc")
        f = comparison("matched", factor, tags, "f1")
        for k in tags:
            fields = [
                lab.get(k, k),
                int(tt.loc[k, "pairs"]),
                num(auc.loc[k, "r0"]),
                num(auc.loc[k, "rpa"]),
                gain(100 * (auc.loc[k, "rpa"] - auc.loc[k, "r0"])),
            ]
            for s in (auc, f):
                if s is f:
                    fields.append(num(f.loc[k, "rpa"]))
                rank, gap, win = rank_gap(s)
                fields.extend([int(rank[k]), LABEL[win[k]], gain(gap[k])])
            b.append(row(*fields))
        write(name, "lr" + "rrrrlr" + "rrlr", b)


def build():
    blocks()
    rank_summary()
    counts()
    transfer_blocks()
    speed()
    pairbreak()
