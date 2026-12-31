"""Appendix tables. Every entry is read from an aggregate record."""

import numpy as np
from records import NAME, TASK, TASKS, follow, main, one
from make_tables import ci, d, f, original, matched, row, rules, span, write

DOMAINS = {
    "news": "News",
    "books": "Books",
    "wiki": "Wiki",
    "abstracts": "Abstracts",
    "reddit": "Reddit",
    "recipes": "Recipes",
    "poetry": "Poetry",
    "reviews": "Reviews",
    "arxiv": "arXiv",
    "writing": "Writing",
    "essay": "Essay",
    "ALL": "Pooled",
}
SCORES = ["r0", "rpa"]


def domains():
    t = original().set_index(["method", "task", "domain"])
    p = main("extended_provenance").query("score_key=='r0' and distinct_entry")
    p = p.set_index(["task", "domain", "metric"]).printed
    b = [
        row("", "", "", span(5, "AUROC"), span(5, "F1")),
        rules((4, 8), (9, 13)),
        row("Task", "Domain", "$n$", *["Print", "NTS", "Joint", "T2PA", r"$\Delta$"] * 2),
    ]
    order = {"R2": list(DOMAINS)[:8], "H3": ["arxiv", "writing", "news", "essay"]}
    for q in TASKS:
        b.append(r"\midrule")
        for i, k in enumerate(order.get(q, order["H3"]) + ["ALL"]):
            cells = [TASK[q] if i == 0 else "", DOMAINS[k], int(t.loc[("rpa", q, k), "n"])]
            for m, digits in (("auc", 3), ("f1", 2)):
                x = [t.loc[(v, q, k), m] for v in ("r0", "eq7", "rpa")]
                printed = f(p[(q, k, m)], digits) if (q, k, m) in p.index else "---"
                cells += [printed, *map(f, x), d(100 * (x[2] - x[0]))]
            b.append(row(*cells))
    write("domains", "llrrrrrrrrrrr", b, 2.5)


def provenance():
    p = main("extended_provenance").query("distinct_entry")
    b = [
        row("", span(3, "Agrees with log"), "With print"),
        rules((2, 4), (5, 5)),
        row("Detector", "Print", "First", "Replay", "Replay"),
        r"\midrule",
    ]
    total = np.zeros(4, int)
    for name, g in p.groupby("paper_method", sort=False):
        first = g.native_matches_log.where(g.native_matches_log.notna(), g.measured_in_log_interval)
        c = [
            g.paper_matches_log.sum(),
            first.sum(),
            g.replay_matches_log.sum(),
            g.replay_matches_print.sum(),
        ]
        total += np.array(c, int)
        b.append(row(str(name).replace("&", r"\&"), *map(int, c)))
    b += [r"\midrule", row("Total of 336", *total)]
    write("provenance", "lrrrr", b, 2.5)
    return total


def extra_controls():
    t = original().query("domain=='ALL'").set_index(["method", "task"])
    m = matched()
    b = [
        row("Detector", *[TASK[q].replace("HART ", "") for q in TASKS], "Mean", "Matched"),
        r"\midrule",
    ]
    for k in ["fastsame", "temp07", "self_repeat", None, "r0", "meanstd", "eq7"]:
        if k is None:
            b.append(r"\midrule")
            continue
        x = [t.loc[(k, q), "auc"] for q in TASKS]
        b.append(
            row(
                dict(NAME, fastsame="Fast (1)", eq7="Joint", meanstd="NTS (32)")[k],
                *map(f, x),
                f(np.mean(x)),
                f(m.loc[k, "auc"]),
            )
        )
    write("extra_controls", "lrrrrrr", b, 2)


def ablation():
    a = main("historical_means").set_index("method")
    m, p = matched(), matched("parent")
    rows = [
        ("T2PA", "rpa"),
        ("Forward only", "forward"),
        ("Reverse only", "reverse"),
        None,
        ("Flat $q_w$", "uniform_prior"),
        ("Rotated $q_w$", "rotate"),
        ("Reversed $q_w$", "backward"),
        None,
        ("Raw $C_w-D_w$", "vanilla"),
        ("Linear link", "linear"),
        ("No floor", "no_cap"),
        None,
        ("Count weights", "unweighted"),
        ("Equal types", "single_type"),
        None,
        ("$-D_w$ only", "no_slack"),
        (r"$\lambda C_w$ only", "slack_only"),
        None,
        (r"$\lambda=1$", "full_slack"),
        (r"$\lambda=.5$", "half_slack"),
        (r"$b_0/2$", "lower_cost"),
        ("$2b_0$", "higher_cost"),
        (r"$\gamma/2$", "lower_strength"),
        (r"$2\gamma$", "higher_strength"),
    ]
    b = [
        row("", span(2, "Original mean"), "Matched", "Parents"),
        rules((2, 3), (4, 4), (5, 5)),
        row("Variant", "AUC", "F1", "AUC", "AUC"),
        r"\midrule",
    ]
    for r in rows:
        b.append(
            r"\midrule"
            if r is None
            else row(
                r[0],
                f(a.loc[r[1], "auc"]),
                f(a.loc[r[1], "f1"]),
                f(m.loc[r[1], "auc"]),
                f(p.loc[r[1], "auc"]),
            )
        )
    write("ablation", "lrrrr", b, 3)


def paired():
    h = main("historical_intervals").query("reference=='r0'")
    n = main("new_intervals").query("reference=='r0'")
    b = [
        row("", span(2, "AUROC"), span(2, "F1")),
        rules((2, 3), (4, 5)),
        row("Sample", r"$\Delta$", r"95\% CI", r"$\Delta$", r"95\% CI"),
        r"\midrule",
    ]
    for q in TASKS + ["macro", "matched", "parent"]:
        if q in ("macro", "matched"):
            b.append(r"\midrule")
        if q in ("matched", "parent"):
            x, y = one(n, split=q, metric="auc"), one(n, split=q, metric="f1")
        else:
            x, y = one(h, task=q, statistic="auc"), one(h, task=q, statistic="f1")
        b.append(row(TASK[q], d(x.delta_pp), ci(x), d(y.delta_pp), ci(y)))
    write("paired", "lrrrr", b, 1.5)


def identity():
    c, a = follow("identity_ci"), follow("identity_arms").set_index(["task", "method"]).auc
    seeds = [718061, 886307, 478741]
    b = [
        row("", "", span(4, "Free permutation"), span(4, "Equal count")),
        rules((3, 6), (7, 10)),
        row("Sample", "Intact", *["AUC", "Seed range", r"$\Delta$", r"95\% CI"] * 2),
        r"\midrule",
    ]
    for q in TASKS + ["macro", "matched"]:
        if q in ("macro", "matched"):
            b.append(r"\midrule")
        cells = []
        for m in ("free", "frequency"):
            r = one(c, task=q, reference=m)
            s = [
                np.mean([a[(t, f"{m}_{k}")] for t in TASKS]) if q == "macro" else a[(q, f"{m}_{k}")]
                for k in seeds
            ]
            cells += [f(r.old), f"{f(min(s))}--{f(max(s))}", d(r.delta_pp), ci(r)]
        b.append(row(TASK[q], f(r.new), *cells))
    write("identity", "lrrrrrrrrr", b, 2.5)


def native():
    i = follow("external_intervals")
    names = [
        "entropy_native",
        "logp_native",
        "rank_native",
        "lrr_bf16",
        "lrr_ratio",
        "fast",
        "binoculars",
        "irm",
        None,
        "r0",
        "eq7",
        "rpa",
    ]
    label = dict(NAME, lrr_ratio="LRR, float mean")
    n = main("new_intervals")
    b = [
        row("", span(5, "Matched operation"), span(5, "Unmodified parents")),
        rules((2, 6), (7, 11)),
        row("Detector", *["AUC", "F1", "Pair", r"$\Delta$AUC", r"95\% CI"] * 2),
        r"\midrule",
    ]
    m = {s: matched(s) for s in ("matched", "parent")}
    for k in names:
        if k is None:
            b.append(r"\midrule")
            continue
        cells = []
        for s in m:
            v = m[s].loc[k]
            cells += [f(v.auc), f(v.f1), f(v.concordance)]
            if k == "rpa":
                cells += ["", ""]
            else:
                src = n if k in ("r0", "eq7") else i
                r = one(src, split=s, reference=k, metric="auc")
                cells += [d(r.delta_pp), ci(r)]
        b.append(row(label[k], *cells))
    write("native", "l" + "r" * 10, b, 2)


def thresholds():
    t = main("risk")
    pol = {p: g for p, g in t.groupby("policy")}
    keys = ["F1", next(k for k in pol if k != "F1")]
    b = [
        row("", "", span(4, "Development F1 maximum"), span(4, r"Development FPR at most 5\%")),
        rules((3, 6), (7, 10)),
        row("Sample", "Detector", *["Cut", "FPR", "Recall", "F1"] * 2),
    ]
    for split, q in [("test", x) for x in TASKS] + [("matched", "R2"), ("parent", "R2")]:
        b.append(r"\midrule")
        for i, m in enumerate(["r0", "rpa"]):
            cells = []
            for k in keys:
                g = pol[k]
                g = g[(g.split == split) & (g.task == q) & (g.method == m)]
                if g.empty:
                    break
                r = one(g)
                cells += [f"{r.cut:.4f}", f"{100 * r.fpr:.2f}", f"{100 * r.recall:.2f}", f(r.f1)]
            if cells:
                b.append(
                    row(
                        (TASK[q] if split == "test" else TASK[split]) if i == 0 else "",
                        NAME[m],
                        *cells,
                    )
                )
    write("thresholds", "llrrrrrrrr", b, 3)


def languages():
    from tabstyle import head

    t = (
        main("transfer")
        .query("split!='E_all'")
        .set_index(["split", "calibration", "method"], verify_integrity=True)
    )
    names = [("X_fr", "French"), ("X_es", "Spanish"), ("X_zh", "Chinese"), ("X_ar", "Arabic")]
    body = [
        row("", *[head(4, TASK[k]) for k in TASKS[1:]]),
        rules((2, 5), (6, 9), (10, 13)),
        row("Language", *[head(2, s) for _ in range(3) for s in ["AUROC", "F1"]]),
        row("", *["NTS", "T2PA"] * 6),
        r"\midrule",
    ]
    for k, label in names:
        body.append(
            row(
                label,
                *[
                    f(t.loc[k2, metric])
                    for task in TASKS[1:]
                    for metric in ["auc", "f1"]
                    for k2 in [(k, task, "r0"), (k, task, "rpa")]
                ],
            )
        )
    write("languages", "l" + "r" * 12, body)


def essays():
    a, s = main("human_risk"), follow("small_essay")
    b = [
        row("", "", span(2, "TOEFL (91)"), span(2, "Hewlett (88)")),
        rules((3, 4), (5, 6)),
        row("Calibration", "Rule", "NTS", "T2PA", "NTS", "T2PA"),
    ]
    for t, title in ((a, "Falcon-7B"), (s, "Qwen2.5-0.5B")):
        b += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
        for q in ("R2", "H1"):
            for i, (p, lab) in enumerate((("F1", "F1"), (None, r"5\%"))):
                g = t[(t.task == q) & (t.policy == "F1" if p else t.policy != "F1")]
                b.append(
                    row(
                        TASK[q] if i == 0 else "",
                        lab,
                        *[
                            int(one(g, cohort=c, method=m).fp)
                            for c in ("TOEFL", "Hewlett")
                            for m in ("r0", "rpa")
                        ],
                    )
                )
    write("essays", "llrrrr", b, 4)


VIEW = {
    "alternative_spelling": "Alternative spelling",
    "article_deletion": "Article deletion",
    "homoglyph": "Homoglyph",
    "insert_paragraphs": "Inserted paragraphs",
    "none": "No change",
    "number": "Number swap",
    "paraphrase": "Paraphrase",
    "perplexity_misspelling": "Misspelling",
    "synonym": "Synonym",
    "upper_lower": "Case swap",
    "whitespace": "Whitespace",
    "zero_width_space": "Zero-width space",
}
MODEL = {
    "chatgpt": "ChatGPT",
    "cohere": "Cohere",
    "cohere-chat": "Cohere-chat",
    "gpt2": "GPT-2",
    "gpt3": "GPT-3",
    "gpt4": "GPT-4",
    "llama-chat": "Llama-chat",
    "mistral": "Mistral",
    "mistral-chat": "Mistral-chat",
    "mpt": "MPT",
    "mpt-chat": "MPT-chat",
}


def small():
    p = follow("small_intervals")
    b = [
        row("", span(4, "AUROC"), span(4, "F1")),
        rules((2, 5), (6, 9)),
        row("Sample", *["NTS", "T2PA", r"$\Delta$", r"95\% CI"] * 2),
        r"\midrule",
    ]
    for q in TASKS + ["macro", "matched", "parent", "E_all"]:
        if q in ("macro", "matched"):
            b.append(r"\midrule")
        cells = []
        for m in ("auc", "f1"):
            r = one(p, split=q, reference="r0", metric=m)
            cells += [f(r.old), f(r.new), d(r.delta_pp), ci(r)]
        b.append(row(TASK[q], *cells))
    write("small", "lrrrrrrrr", b, 3)


def versions():
    names = dict(
        NAME,
        fast="Fast",
        binoculars="Binoculars",
        rotate="Rotated",
        no_cap="No floor",
        unweighted="Count",
        no_slack="No spread",
        uniform_prior="Uniform",
    )
    from registry import data

    d = data("edit_changes").set_index(["method", "human", "machine"], verify_integrity=True)
    pairs = [("H", "G"), ("H-edit", "G"), ("H", "G-edit"), ("H-edit", "G-edit")]
    b = [
        row("Detector", "$H, G$", r"$H^{\ast}, G$", r"$H, G^{\ast}$", r"$H^{\ast}, G^{\ast}$"),
        r"\midrule",
    ]
    for m in [
        "fast",
        "binoculars",
        "r0",
        "eq7",
        None,
        "forward",
        "reverse",
        "rotate",
        "no_cap",
        "unweighted",
        "no_slack",
        "uniform_prior",
        None,
        "rpa",
    ]:
        if m is None:
            b.append(r"\midrule")
            continue
        vals = [d.loc[(m, *pair)] for pair in pairs]
        assert all(r.pairs == 2000 for r in vals)
        cells = []
        for r, pair in zip(vals, pairs, strict=True):
            text = f"{100 * r.after / r.pairs:.2f}"
            high = d.xs(pair, level=["human", "machine"]).after.max()
            cells.append(r"\textbf{" + text + "}" if r.after == high else text)
        b.append(row(names[m], *cells))
    write("versions", "lrrrr", b, 4)


def run():
    print("provenance totals", provenance())
    for g in (
        domains,
        extra_controls,
        ablation,
        paired,
        identity,
        native,
        thresholds,
        languages,
        essays,
        small,
        versions,
    ):
        g()
