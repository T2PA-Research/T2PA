"""Write every manuscript table from the frozen aggregate records."""

import numpy as np
import pandas as pd
from records import NAME, SEVEN, TASK, TASKS, follow, main, one


def f(x, n=4):
    s = f"{x:.{n}f}"
    return s[1:] if s.startswith("0.") else s


def d(x, n=2):
    return f"${x:+.{n}f}$"


def ci(r, n=2):
    return f"$[{r.low:.{n}f}, {r.high:.{n}f}]$"


def row(*c):
    return " & ".join(str(x) for x in c) + r" \\"


def rules(*pairs):
    return "".join(rf"\cmidrule(lr){{{a}-{b}}}" for a, b in pairs)


from tabstyle import head as span, group, write, TABLES as DEST


def original():
    t = pd.concat(
        [
            main("historical_all"),
            main("native_controls").query("method!='lrr_ratio'"),
            main("lrr_bf16"),
        ]
    )
    assert not t.duplicated(["task", "method", "domain"]).any()
    return t


def matched(split="matched"):
    a = main("new_aggregate")
    b = follow("external_controls")
    t = pd.concat([a[a.method != "lrr_mid"], b[b.method != "rpa"]])
    return t[(t.split == split) & (t.category == "pooled")].set_index("method")


def comparison():
    t = original().query("domain=='ALL'").set_index(["method", "task"])
    m = matched()
    names = SEVEN + ["fastsame", "temp07", "r0", "eq7", "rpa"]
    vals = []
    for k in names:
        x = np.array([[t.loc[(k, q), "auc"], t.loc[(k, q), "f1"]] for q in TASKS])
        vals.append([*x.ravel(), *x.mean(0), m.loc[k, "auc"], m.loc[k, "f1"]])
    vals = np.array(vals)
    order = np.sort(vals, axis=0)
    b = [
        row("", *[span(2, TASK[q]) for q in TASKS], span(2, "Mean"), span(2, "Matched")),
        rules(*[(i, i + 1) for i in range(2, 14, 2)]),
        row("Detector", *["AUC", "F1"] * 6),
        group(13, "Zero-shot baselines"),
    ]
    for k, line in zip(names, vals):
        if k == "fastsame":
            b.append(group(13, "Single-model controls and temperature scores"))
        if k == "rpa":
            b.append(r"\midrule")
        cells = []
        for j, x in enumerate(line):
            s = f(x)
            if x == order[-1, j]:
                s = rf"\textbf{{{s}}}"
            elif x == order[-2, j]:
                s = rf"\underline{{{s}}}"
            cells.append(s)
        b.append(row(NAME[k], *cells))
    write("comparison", "l" + "r" * 12, b)


def contrasts():
    h = main("historical_intervals")
    n = main("new_intervals")
    i = follow("identity_ci")
    rows = [
        ("NTS", "r0"),
        ("Joint NTS", "eq7"),
        None,
        ("Forward", "forward"),
        ("Reverse", "reverse"),
        None,
        ("Free", "free"),
        ("Equal count", "frequency"),
        None,
        ("Flat $q_w$", "uniform_prior"),
        ("Rotated $q_w$", "rotate"),
        None,
        ("$C_w-D_w$", "vanilla"),
        ("No floor", "no_cap"),
        (r"No discount", "full_slack"),
        ("Linear link", "linear"),
        ("Counts", "unweighted"),
    ]
    b = [
        row("T2PA minus", span(2, "Original mean"), span(2, "Matched sources")),
        rules((2, 3), (4, 5)),
        row("", r"$\Delta$", r"95\% CI", r"$\Delta$", r"95\% CI"),
        r"\midrule",
    ]
    for r in rows:
        if r is None:
            b.append(r"\midrule")
            continue
        label, key = r
        if key in ("free", "frequency"):
            x, y = one(i, task="macro", reference=key), one(i, task="matched", reference=key)
        else:
            x = one(h, task="macro", reference=key, statistic="auc")
            y = one(n, split="matched", reference=key, metric="auc")
        delta = lambda a: f"${a:.2f}$"
        b.append(row(label, delta(x.delta_pp), ci(x), delta(y.delta_pp), ci(y)))
    write("contrasts", "lrrrr", b, 1.0)


def evaluators():
    t = original().query("domain=='ALL'").set_index(["method", "task"])
    s = follow("small_operating")
    s = s[s.policy == "F1"]
    p = follow("small_intervals")
    evo = main("transfer")
    evo = evo[(evo.split == "E_all") & (evo.domain == "ALL") & (evo.model == "ALL")].set_index(
        "method"
    )
    small = {}
    for m in ["r0", "rpa"]:
        q = []
        for split in ["macro", "matched", "parent", "E_all"]:
            g = p[(p.split == split) & (p.metric == "auc")]
            q.append(g.new.iloc[0] if m == "rpa" else one(g, reference=m).old)
        small[m] = q
    big = {
        m: [
            np.mean([t.loc[(m, q), "auc"] for q in TASKS]),
            matched().loc[m, "auc"],
            matched("parent").loc[m, "auc"],
            evo.loc[m, "auc"],
        ]
        for m in small
    }
    b = [row("Detector", "Mean", "Matched", "Parents", "EvoBench")]
    for title, block in (("Falcon-7B", big), ("Qwen2.5-0.5B", small)):
        b += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
        top = np.max(list(block.values()), axis=0)
        for m, q in block.items():
            b.append(
                row(NAME[m], *[rf"\textbf{{{f(x)}}}" if x == y else f(x) for x, y in zip(q, top)])
            )
    write("evaluators", "lrrrr", b, 4)


if __name__ == "__main__":
    comparison()
    contrasts()
    evaluators()
    import appendix_tables

    appendix_tables.run()
    import expanded

    expanded.build()
    print("tables written to", DEST.name)
