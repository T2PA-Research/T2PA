"""Appendix tables. Every entry is read from an aggregate record."""
import numpy as np
import pandas as pd
from records import NAME, TASK, TASKS, follow, main, one
from make_tables import ci, d, f, original, matched, row, rules, span, write

DOMAINS = {"news": "News", "books": "Books", "wiki": "Wiki", "abstracts": "Abstracts", "reddit": "Reddit",
           "recipes": "Recipes", "poetry": "Poetry", "reviews": "Reviews", "arxiv": "arXiv",
           "writing": "Writing", "essay": "Essay", "ALL": "Pooled"}
SCORES = ["r0", "rpa"]


def domains():
    t = original().set_index(["method", "task", "domain"])
    p = main("extended_provenance").query("score_key=='r0' and distinct_entry")
    p = p.set_index(["task", "domain", "metric"]).printed
    b = [row("", "", "", span(5, "AUROC"), span(5, "F1")), rules((4, 8), (9, 13)),
         row("Task", "Domain", "$n$", *["Print", "NTS", "Joint", "T2PA", r"$\Delta$"] * 2)]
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
    b = [row("", span(3, "Agrees with log"), "With print"), rules((2, 4), (5, 5)),
         row("Detector", "Print", "First", "Replay", "Replay"), r"\midrule"]
    total = np.zeros(4, int)
    for name, g in p.groupby("paper_method", sort=False):
        first = g.native_matches_log.where(g.native_matches_log.notna(), g.measured_in_log_interval)
        c = [g.paper_matches_log.sum(), first.sum(), g.replay_matches_log.sum(), g.replay_matches_print.sum()]
        total += np.array(c, int)
        b.append(row(str(name).replace("&", r"\&"), *map(int, c)))
    b += [r"\midrule", row("Total of 336", *total)]
    write("provenance", "lrrrr", b, 2.5)
    return total


def extra_controls():
    t = original().query("domain=='ALL'").set_index(["method", "task"])
    m = matched()
    b = [row("Detector", *[TASK[q].replace("HART ", "") for q in TASKS], "Mean", "Matched"), r"\midrule"]
    for k in ["fastsame", "temp07", "self_repeat", None, "r0", "meanstd", "eq7"]:
        if k is None:
            b.append(r"\midrule")
            continue
        x = [t.loc[(k, q), "auc"] for q in TASKS]
        b.append(row(NAME[k], *map(f, x), f(np.mean(x)), f(m.loc[k, "auc"])))
    write("extra_controls", "lrrrrrr", b, 2)


def ablation():
    a = main("historical_means").set_index("method")
    m, p = matched(), matched("parent")
    rows = [("T2PA", "rpa"), ("Forward only", "forward"), ("Reverse only", "reverse"), None,
            ("Flat $q_w$", "uniform_prior"), ("Rotated $q_w$", "rotate"), ("Reversed $q_w$", "backward"), None,
            ("Raw $C_w-D_w$", "vanilla"), ("Linear link", "linear"), ("No floor", "no_cap"), None,
            ("Count weights", "unweighted"), ("Equal types", "single_type"), None,
            ("$-D_w$ only", "no_slack"), (r"$\lambda C_w$ only", "slack_only"), None,
            (r"$\lambda=1$", "full_slack"), (r"$\lambda=.5$", "half_slack"),
            (r"$b_0/2$", "lower_cost"), ("$2b_0$", "higher_cost"),
            (r"$\gamma/2$", "lower_strength"), (r"$2\gamma$", "higher_strength")]
    b = [row("", span(2, "Original mean"), "Matched", "Parents"), rules((2, 3), (4, 4), (5, 5)),
         row("Variant", "AUC", "F1", "AUC", "AUC"), r"\midrule"]
    for r in rows:
        b.append(r"\midrule" if r is None else
                 row(r[0], f(a.loc[r[1], "auc"]), f(a.loc[r[1], "f1"]), f(m.loc[r[1], "auc"]), f(p.loc[r[1], "auc"])))
    write("ablation", "lrrrr", b, 3)


def paired():
    h = main("historical_intervals").query("reference=='r0'")
    n = main("new_intervals").query("reference=='r0'")
    b = [row("", span(2, "AUROC"), span(2, "F1")), rules((2, 3), (4, 5)),
         row("Sample", r"$\Delta$", r"95\% CI", r"$\Delta$", r"95\% CI"), r"\midrule"]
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
    b = [row("", "", span(4, "Free permutation"), span(4, "Equal count")), rules((3, 6), (7, 10)),
         row("Sample", "Intact", *["AUC", "Seed range", r"$\Delta$", r"95\% CI"] * 2), r"\midrule"]
    for q in TASKS + ["macro", "matched"]:
        if q in ("macro", "matched"):
            b.append(r"\midrule")
        cells = []
        for m in ("free", "frequency"):
            r = one(c, task=q, reference=m)
            s = [np.mean([a[(t, f"{m}_{k}")] for t in TASKS]) if q == "macro" else a[(q, f"{m}_{k}")] for k in seeds]
            cells += [f(r.old), f"{f(min(s))}--{f(max(s))}", d(r.delta_pp), ci(r)]
        b.append(row(TASK[q], f(r.new), *cells))
    write("identity", "lrrrrrrrrr", b, 2.5)


def native():
    i = follow("external_intervals")
    names = ["entropy_native", "logp_native", "rank_native", "lrr_bf16", "lrr_ratio", "fast", "binoculars", "irm",
             None, "r0", "rpa"]
    label = dict(NAME, lrr_ratio="LRR, float mean")
    n = main("new_intervals")
    b = [row("", span(5, "Matched operation"), span(5, "Unmodified parents")), rules((2, 6), (7, 11)),
         row("Detector", *["AUC", "F1", "Pair", r"$\Delta$AUC", r"95\% CI"] * 2), r"\midrule"]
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
                src = n if k == "r0" else i
                r = one(src, split=s, reference=k, metric="auc")
                cells += [d(r.delta_pp), ci(r)]
        b.append(row(label[k], *cells))
    write("native", "l" + "r" * 10, b, 2)


def thresholds():
    t = main("risk")
    pol = {p: g for p, g in t.groupby("policy")}
    keys = ["F1", next(k for k in pol if k != "F1")]
    b = [row("", "", span(4, "Development F1 maximum"), span(4, r"Development FPR at most 5\%")),
         rules((3, 6), (7, 10)), row("Sample", "Detector", *["Cut", "FPR", "Recall", "F1"] * 2)]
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
                cells += [f"{r.cut:.4f}", f"{100*r.fpr:.2f}", f"{100*r.recall:.2f}", f(r.f1)]
            if cells:
                b.append(row((TASK[q] if split == "test" else TASK[split]) if i == 0 else "", NAME[m], *cells))
    write("thresholds", "llrrrrrrrr", b, 3)


def evobench():
    t = main("transfer").query("split=='E_all'").set_index(["method", "domain", "model"])
    g = {"Meta-Llama-3.3-70B-Instruct": "Llama 3.3", "chatgpt-4o-latest": "ChatGPT-4o",
         "claude-3-5-sonnet-20241022": "Claude 3.5", "gemini-1.5-flash-latest": "Gemini 1.5", "ALL": "All"}
    ms = ["r0", "rpa"]
    b = [row("", "", span(3, "AUROC"), span(3, "F1")), rules((3, 5), (6, 8)),
         row("Domain", "Generator", *[NAME[ms[0]], NAME[ms[1]], r"$\Delta$"] * 2)]
    for dom, lab in (("writing", "Writing"), ("xsum", "XSum"), ("ALL", "Both")):
        b.append(r"\midrule")
        for i, k in enumerate(g if dom != "ALL" else ["ALL"]):
            cells = []
            for v in ("auc","f1"):
                old,new = [t.loc[(m,dom,k),v] for m in ms]
                cells += [f(old), f(new), d(100*(new-old))]
            b.append(row(lab if i == 0 else "", g[k], *cells))
    write("evobench", "ll" + "r" * 6, b, 3)


def languages():
    keys = ["split", "calibration", "method"]
    t = main("transfer")
    t = t[t.split.isin(["X_ar", "X_es", "X_fr", "X_zh"])]
    t = t.set_index(keys, verify_integrity=True).sort_index()
    b = [row("", "", span(2, "AUROC"), span(2, "F1")), rules((3, 4), (5, 6)),
         row("Language", "Level", "NTS", "T2PA", "NTS", "T2PA")]
    for k, lab in (("X_ar", "Arabic"), ("X_es", "Spanish"), ("X_fr", "French"), ("X_zh", "Chinese")):
        b.append(r"\midrule")
        for i, q in enumerate(TASKS[1:]):
            b.append(row(lab if i == 0 else "", q[1], *[f(t.loc[(k, q, m), v]) for v in ("auc", "f1") for m in ("r0", "rpa")]))
    write("languages", "lrrrrr", b, 4)


def essays():
    a, s = main("human_risk"), follow("small_essay")
    b = [row("", "", span(2, "TOEFL (91)"), span(2, "Hewlett (88)")), rules((3, 4), (5, 6)),
         row("Calibration", "Rule", "NTS", "T2PA", "NTS", "T2PA")]
    for t, title in ((a, "Falcon-7B"), (s, "Qwen2.5-0.5B")):
        b += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
        for q in ("R2", "H1"):
            for i, (p, lab) in enumerate((("F1", "F1"), (None, r"5\%"))):
                g = t[(t.task == q) & (t.policy == "F1" if p else t.policy != "F1")]
                b.append(row(TASK[q] if i == 0 else "", lab,
                             *[int(one(g, cohort=c, method=m).fp) for c in ("TOEFL", "Hewlett") for m in ("r0", "rpa")]))
    write("essays", "llrrrr", b, 4)


def timing():
    t = main("timing_summary").set_index("method")
    b = [row("Detector", "Median", "Mean", "P95", "Peak MiB"), r"\midrule"]
    for m in SCORES:
        r = t.loc[m]
        b.append(row(NAME[m], f"{r.median_ms:.1f}", f"{r.mean_ms:.1f}", f"{r.p95_ms:.1f}", f"{r.peak_mib:,.0f}"))
    write("timing", "lrrrr", b, 4)


VIEW = {"alternative_spelling": "Alternative spelling", "article_deletion": "Article deletion",
        "homoglyph": "Homoglyph", "insert_paragraphs": "Inserted paragraphs", "none": "No change", "number": "Number swap",
        "paraphrase": "Paraphrase", "perplexity_misspelling": "Misspelling", "synonym": "Synonym",
        "upper_lower": "Case swap", "whitespace": "Whitespace", "zero_width_space": "Zero-width space"}
MODEL = {"chatgpt": "ChatGPT", "cohere": "Cohere", "cohere-chat": "Cohere-chat", "gpt2": "GPT-2", "gpt3": "GPT-3",
         "gpt4": "GPT-4", "llama-chat": "Llama-chat", "mistral": "Mistral", "mistral-chat": "Mistral-chat",
         "mpt": "MPT", "mpt-chat": "MPT-chat"}


def strata():
    t = main("new_aggregate").query("split=='matched'")
    for name, cat, lab in (("strata_domain", "domain", DOMAINS), ("strata_view", "view", VIEW),
                           ("strata_generator", "generator", MODEL)):
        g = t[t.category == cat].set_index(["stratum", "method"])
        keys = sorted(set(g.index.get_level_values(0)), key=lambda k: lab.get(k, k).lower())
        head = {"domain": "Domain", "view": "Operation", "generator": "Generator"}[cat]
        b = [row(head, "Pairs", *[NAME[m] for m in SCORES], r"$\Delta$"), r"\midrule"]
        for k in keys:
            b.append(row(lab.get(k, k), int(g.loc[(k, "rpa"), "n_pairs"]), *[f(g.loc[(k, m), "auc"]) for m in SCORES], d(100*(g.loc[(k,"rpa"), "auc"]-g.loc[(k,"r0"), "auc"]))))
        write(name, "lrrrr", b, 2.5)


def small():
    p = follow("small_intervals")
    b = [row("", span(4, "AUROC"), span(4, "F1")), rules((2, 5), (6, 9)),
         row("Sample", *["NTS", "T2PA", r"$\Delta$", r"95\% CI"] * 2), r"\midrule"]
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
    t = main("origin_contrasts").query("domain=='ALL'").set_index(["method", "negative", "positive"])
    pairs = [("H", "G"), ("H", "G-edit"), ("H-edit", "G"), ("H-edit", "G-edit")]
    b = [row("Detector", "$H, G$", r"$H, G^{\ast}$", r"$H^{\ast}, G$", r"$H^{\ast}, G^{\ast}$"), r"\midrule"]
    for m in ["r0", None, "forward", "reverse", "rpa"]:
        b.append(r"\midrule" if m is None else row(NAME[m], *[f"{100*t.loc[(m, *q), 'same_source']:.2f}" for q in pairs]))
    write("versions", "lrrrr", b, 4)


def run():
    print("provenance totals", provenance())
    for g in (domains, extra_controls, ablation, paired, identity, native, thresholds, evobench, languages, essays,
              timing, strata, small, versions):
        g()
