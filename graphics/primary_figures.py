"""Row exchanges, paired comparisons, draft edits and threshold transfer."""

from style import np, canvas, TEXT, axes, letter, save, table, BLUE, SLOPE, CONTR, INK, MID
from registry import COLOR, MARK, DOMAIN, DN, TASKS, TASK, data, comparison
from panels import ALERT, TRACE_DASH, frame, key, put, sym, signed, blend, cell, short
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def quiet(ax):
    frame(ax)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def edits():
    """Original/edited per-text distributions, crossed pair scores and AUROC decomposition."""
    fig = canvas(TEXT, 148)
    old, rev = "#6d54ac", "#b27612"
    hues = ["#cabde5", "#f7dca3"]
    t = data("edit_distributions")
    key(
        fig,
        [Patch(fc=hues[0], ec=old, lw=0.84), Patch(fc=hues[1], ec=rev, lw=0.84)],
        ["Original", "Edited"],
        14,
        204,
        134.6,
        length=1.57,
        spacing=1.4,
    )
    for j, (k, title, at, xt, xtlabel) in enumerate(
        [
            ("location", "(a) Forward", 31.4, [0, 0.2, 0.4], ["0", ".2", ".4"]),
            ("reverse", "(b) Reverse", 119.4, [-0.2, -0.1, 0, 0.1], ["−.2", "−.1", "0", ".1"]),
        ]
    ):
        for i, role in enumerate(["H", "G"]):
            a = axes(fig, at, 83.3 - i * 51.1, 81.1, 46.6)
            frame(a, box=True, edge="#778999")
            for v, suffix in enumerate(["", "-edit"]):
                s = t[t.version.eq(role + suffix) & t.coordinate.eq(k)].sort_values("bin")
                assert len(s) == s.bin.max() + 1 and s["count"].sum() == 2000
                edges = np.r_[s.left, s.right.iloc[-1]]
                pct = s["count"].to_numpy() / 20
                assert max(pct) < 19
                a.stairs(pct, edges, fill=True, facecolor=hues[v], alpha=0.72, linewidth=0)
                a.stairs(
                    pct,
                    edges,
                    edgecolor=[old, rev][v],
                    lw=0.94,
                    linestyle=["-", (0, (2.6, 1.05))][v],
                )
            a.axvline(0, color=INK, ls=(0, (1.4, 1.4)), lw=0.62)
            a.set(xlim=(edges[0], edges[-1]), ylim=(0, 20), yticks=[0, 8, 16])
            a.set_xticks(xt, xtlabel)
            if i == 0:
                a.tick_params(axis="x", bottom=False, labelbottom=False)
            if j:
                a.tick_params(axis="y", left=False, labelleft=False)
            else:
                a.set_ylabel("H (%)" if not i else "G (%)", labelpad=0.84)
        letter(fig, a, title, 1.46)
    labels = ["H,G", "H′,G", "H,G′", "H′,G′"]
    order = [("H", "G"), ("H-edit", "G"), ("H", "G-edit"), ("H-edit", "G-edit")]
    methods = ["r0", "eq7", "forward", "reverse", "rotate", "unweighted", "no_cap", "rpa"]
    text = ["NTS", "Joint", "Fwd.", "Rev.", "Rotate", "Count", "No cap", "T2PA"]
    o = (
        table("origin_contrasts")
        .query("domain=='ALL'")
        .set_index(["negative", "positive", "method"])
    )
    x0 = 249.8
    step = 25.8
    for x, lab in enumerate(labels):
        put(fig, x0 + x * step, 140.3, lab)
    for i, (m, name) in enumerate(zip(methods, text)):
        yy = 128 - i * 14.8
        put(fig, 234.2, yy, name, ha="right")
        for j, (n, p) in enumerate(order):
            v = o.loc[(n, p, m), "same_source"]
            x = x0 + step * j
            cell(
                fig,
                x,
                yy,
                step - 0.8,
                14,
                blend("#35809a", 0.04 + 0.57 * max(0, (v - 0.50) / 0.5) ** 1.45),
            )
            put(fig, x, yy, short(v))
    put(fig, 281, 7.14, "(c) Same-source order")
    q = table("pair_changes").query("reference=='r0'").set_index(["negative", "positive"])
    b = axes(fig, 353, 32.2, 96.5, 97.7)
    quiet(b)
    b.set(xlim=(-3.2, 15.25), ylim=(-0.55, 3.55))
    b.axvline(0, color=INK, lw=0.68, zorder=3)
    b.set_xticks([0, 5, 10, 15])
    b.set_yticks([])
    key(
        fig,
        [Patch(fc=ALERT), Patch(fc=BLUE)],
        ["Lost", "Won"],
        352,
        451,
        134.6,
        length=0.85,
        spacing=0.8,
    )
    for i, pair in enumerate(order):
        r = q.loc[pair]
        y = 3.29 - i
        for v, col in [(r.recovered, BLUE), (-r.lost, ALERT)]:
            b.barh(y, 100 * v / r.comparisons, height=0.31, color=col)
        b.text(0.6, y - 0.437, labels[i], ha="left", va="center")
        b.text(15.1, y - 0.437, signed(r.contribution_pp, 2), color=BLUE, ha="right", va="center")
    put(fig, 401, 7.14, "(d) Reversals (%)")
    save(fig, "fig5_edits")


def risk():
    """Transfer a development policy without imposing a test-set FPR."""
    fig = canvas(TEXT, 182)
    methods = ["rpa", "r0", "binoculars", "fast"]
    d = table("risk").query("split in ['test','matched'] and policy=='DEV05'").copy()
    from records import pd

    d = d[d.split == "test"]
    m = data("panel_policy").query("split=='matched'").copy()
    m["task"] = "matched"
    d = pd.concat([d, m], ignore_index=True)
    d = d.set_index(["task", "method"])
    h = (
        table("human_risk")
        .query("task=='R2' and cohort!='TOEFL-distinct'")
        .set_index(["cohort", "policy", "method"])
    )
    gold = "#825238"
    key(
        fig,
        [sym(m, 4.6 if m != "fast" else 3.8) for m in methods]
        + [Line2D([], [], ls=TRACE_DASH, lw=0.78, color=gold)],
        ["T2PA", "NTS", "Binoculars", "Fast-DetectGPT", "5% dev target"],
        0,
        fig.W,
        168,
        spacing=1.48,
        length=1.18,
    )
    ht, y0 = 132, 31.5

    def base(left, w, span, ticks, rows=5):
        a = axes(fig, left, y0, w, ht)
        frame(a, edge="#617080")
        a.spines["left"].set_visible(False)
        a.set(xlim=span, xticks=ticks, ylim=(rows - 0.5, -0.5), yticks=range(rows))
        a.set_yticklabels([""] * rows)
        a.tick_params(axis="y", length=0, pad=3.3)
        for j in range(0, rows, 2):
            a.axhspan(j - 0.5, j + 0.5, fc="#ecf2f7", lw=0, zorder=-3)
        return a

    a = base(43.3, 77.7, (3.46, 6.29), [4, 5, 6])
    b = base(132, 95, (38, 68), [40, 50, 60])
    cases = ["R2", "matched", "H3", "H2", "H1"]
    a.set_yticklabels([TASK[k] for k in cases])
    a.axvline(5, ls=TRACE_DASH, color=gold, lw=0.77)

    def spot(p, m, x, y):
        assert p.get_xlim()[0] < x < p.get_xlim()[1]
        p.scatter(
            x,
            y,
            s=17.4 if m != "fast" else 11.2,
            fc="white" if m in ("fast", "r0") else COLOR[m],
            ec=COLOR[m],
            lw=0.83 if m in ("fast", "r0") else 0.51,
            marker=MARK[m],
            zorder=4,
        )

    for j, task in enumerate(cases):
        for i, m in enumerate(methods):
            r = d.loc[(task, m)]
            yy = j + (i - 1.5) * 0.255
            a.plot([5, r.fpr * 100], [yy, yy], lw=1.12, c=COLOR[m])
            spot(a, m, r.fpr * 100, yy)
            spot(b, m, r.recall * 100, yy)
    c = base(289.6, 122.9, (-4, 80), [0, 20, 40, 60, 80], 4)
    for j, (cohort, policy) in enumerate(
        [("TOEFL", "F1"), ("TOEFL", "DEV05"), ("Hewlett", "F1"), ("Hewlett", "DEV05")]
    ):
        ym = y0 + ht - (j + 0.5) * ht / 4
        put(fig, 283.7, ym + 5.54, "TOEFL" if cohort == "TOEFL" else "US school", ha="right")
        put(fig, 283.7, ym - 5.65, "Max F1" if policy == "F1" else "5% cap", ha="right", color=MID)
        if policy == "DEV05":
            c.plot([5, 5], [j - 0.5, j + 0.5], color=gold, ls=TRACE_DASH, lw=0.82)
        for i, m in enumerate(methods[:2]):
            v = h.loc[(cohort, policy, m)]
            yy = j + (i - 0.5) * 0.445
            c.errorbar(
                100 * v.fpr,
                yy,
                xerr=[[100 * (v.fpr - v.low)], [100 * (v.high - v.fpr)]],
                capsize=1.68,
                capthick=0.8,
                lw=1.08,
                color=COLOR[m],
                fmt="none",
            )
            spot(c, m, 100 * v.fpr, yy)
            put(
                fig, 433, ym + (0.5 - i) * ht * 0.445 / 4, f"{int(v.fp)}/{int(v.n)}", color=COLOR[m]
            )
    letter(fig, a, "(a) Test FPR (%)", 1.33)
    letter(fig, b, "(b) Recall (%)", 1.33)
    put(fig, 351, 7.2, "(c) Human essays flagged with RAID cuts (%)")
    save(fig, "fig6_risk")


def evidence(p, targets, lam=0.75, floor=0.375, eps=0.25):
    """Reverse evidence for a full probability matrix, straight from the definitions."""
    h = -(p * np.log(p)).sum(1)
    num = den = 0
    out = {}
    for w in dict.fromkeys(targets):
        at = np.array([t == w for t in targets])
        q = p[:, w] / p[:, w].sum()
        c = at.sum()
        C = -(q * np.log(q)).sum() - np.log(c)
        D = -np.log(q[at]).mean() - np.log(c)
        g = max(-floor, lam * C - D)
        a = c * (eps + h[at].mean())
        num, den = num + a * g, den + a
        out[w] = (q, C, D, g)
    return num / den, out


def matrices():
    a = np.array([[0.45, 0.40, 0.10, 0.05], [0.10, 0.45, 0.40, 0.05], [0.40, 0.10, 0.45, 0.05]])
    b = a.copy()
    b[0, [1, 2]] = a[0, [2, 1]]
    np.testing.assert_array_equal(np.sort(a, axis=1), np.sort(b, axis=1))
    np.testing.assert_array_equal(a.diagonal(), b.diagonal())
    return a, b


def witness():
    """Exchange two off-diagonal cells and follow one column to the prefix posterior."""
    from style import COLUMN
    from matplotlib.patches import Rectangle

    a, b = matrices()
    fig = canvas(COLUMN, 182)
    key(
        fig,
        [
            Patch(fc="#e9f2f7", ec=BLUE, lw=1.13),
            Patch(fc="#faedf1", ec=CONTR, lw=0.83, ls=(0, (2, 1.35))),
        ],
        ["Observed", "Exchanged"],
        0,
        fig.W,
        168.5,
        spacing=1.4,
        length=1.2,
    )
    for k, m in enumerate([a, b]):
        x = 19 + 101.35 * k
        w = 95.4
        net, terms = evidence(m, [0, 1, 2])
        for j, t in enumerate("abcd"):
            xx = x + (j + 0.5) * w / 4
            put(fig, xx, 161.42, t, color=SLOPE if j == 1 else INK)
            for i in range(3):
                y = 146.91 - i * 16
                val = m[i, j]
                col = SLOPE if j == 1 else BLUE
                cell(fig, xx, y, w / 4 - 0.76, 15.3, blend(col, 0.027 + 1.13 * val))
                if i == j or (not i and j in (1, 2)):
                    fig.add_artist(
                        Rectangle(
                            ((xx - w / 8 + 1.17) / fig.W, (y - 7.08) / fig.H),
                            (w / 4 - 2.34) / fig.W,
                            14.16 / fig.H,
                            lw=1.07 if i == j else 0.9,
                            ec=BLUE if i == j else CONTR,
                            fc="none",
                            ls="-" if i == j else (0, (2.4, 1.05)),
                            transform=fig.transFigure,
                            zorder=7,
                        )
                    )
                put(fig, xx, y, f"{val:.2f}"[1:], color=INK)
                if k == 0 and j == 0:
                    put(fig, 12.46, y, str(i + 1))
        q = terms[1][0]
        # Bar length is conditional probability. The middle interval is the observed position.
        put(fig, x + w / 2, 98.1, "Prefix 2 given b")
        left = x + 0.35
        for j, v in enumerate(q):
            dx = v * (w - 0.7)
            cell(fig, left + dx / 2, 86.7, dx - 0.73, 7.2, ["#bdcfdd", SLOPE, "#e2e9ef"][j])
            left += dx
        put(
            fig,
            x + w / 2,
            75.23,
            f"{m[1, 1]:.2f}/{m[:, 1].sum():.2f} = {q[1]:.3f}".replace("0.", "."),
        )
        pos = x + 32.0
        cell(fig, pos, 52.0, 0.61, 32.0, MID)
        for j in range(3):
            g = terms[j][-1]
            y = 63.4 - 11.8 * j
            width = 110 * g
            if k == 0:
                put(fig, 12.46, y, "abc"[j])
            cell(fig, pos + width / 2, y, abs(width), 6.25, BLUE if g > 0 else ALERT)
            put(fig, x + w - 2, y, signed(g, 3).replace("0.", "."), ha="right")
        color = BLUE if net > 0 else ALERT
        cell(fig, x + w / 2, 26.49, w - 0.9, 15.05, blend(color, 0.105))
        put(fig, x + w / 2, 26.49, "A = " + signed(net, 4).replace("0.", "."), color=color)
        put(fig, x + w / 2, 7.5, ["(a) Original", "(b) Exchanged"][k])
    save(fig, "fig1_witness")


def domains():
    """A common set of detectors in every task and stratum."""
    from registry import CONFIG
    from records import pd

    f = pd.concat(
        [table(k) for k in ("historical_all", "native_controls", "lrr_bf16")], ignore_index=True
    )
    z = f[f.method.isin(CONFIG)].set_index(["task", "domain", "method"], verify_integrity=True)
    assert len(z) == 24 * len(CONFIG)
    return z


def contrasts():
    from registry import HART, HN, CONFIG
    from panels import STEEL

    fig = canvas(TEXT, 197)
    f = domains()
    u = table("simultaneous").set_index(
        ["panel", "task", "domain", "metric"], verify_integrity=True
    )
    assert len(u) == 35
    key(
        fig,
        [
            Line2D([], [], color=MID, lw=0.8),
            Line2D([], [], color=SLOPE, lw=2.68, marker="o", ms=4.4),
            Patch(fc=BLUE),
            Patch(fc=STEEL),
            Patch(fc=ALERT),
        ],
        ["Simultaneous 95%", "Pointwise 95%", "AUROC", "F1", "Deficit"],
        0,
        fig.W,
        183.4,
        length=1.41,
        spacing=1.5,
    )
    x0 = 32.6
    unit = (fig.W - x0 - 1.35 - 4 * 5.3) / 38
    for j, case in enumerate(["R2", "matched", "H3", "H2", "H1"]):
        is_matched = case == "matched"
        task = "R2" if is_matched else case
        doms, labels = (DOMAIN, DN) if task == "R2" else (HART, HN)
        entries = [(d, "auc") for d in doms] + [("ALL", "auc"), ("ALL", "f1")]
        n = len(entries)
        width = n * unit
        top = axes(fig, x0, 122.8, width, 56.7)
        a = axes(fig, x0, 58.25, width, 57.9)
        for graph, lo, hi, ticks in [
            (top, -3.7, 11.65, [-3, 0, 5, 10]),
            (a, -2.85, 9.58, [0, 4, 8]),
        ]:
            frame(graph, True, "#8a9ca9")
            graph.set(xlim=(-0.5, n - 0.5), ylim=(lo, hi), yticks=ticks)
            graph.axhspan(lo, 0, fc="#f9eeed", ec="none", zorder=-3)
            graph.axvspan(n - 2.5, n - 0.5, fc="#e3ecf4", ec="none", zorder=-2)
            graph.axhline(0, color="#677481", lw=0.59, zorder=1)
            if j:
                graph.tick_params(axis="y", left=False, labelleft=False)
        if not j:
            top.set_ylabel("vs. NTS (pp)", labelpad=1.1)
            a.set_ylabel("vs. best (pp)", labelpad=1.1)
        top.set_xticks([])
        a.set_xticks(range(n))
        a.set_xticklabels(
            labels + ["All A", "All F"],
            rotation=72,
            rotation_mode="anchor",
            va="center",
            ha="right",
        )
        a.tick_params(axis="x", length=0, pad=4.37)
        for ix, (dom, k) in enumerate(entries):
            row = ("matched" if is_matched else "original", task, dom, k)
            if row in u.index:
                r = u.loc[row]
                assert -3.7 < r.lower < r.gain < r.upper < 11.65
                top.plot([ix, ix], [r.lower, r.upper], lw=0.8, c=MID)
                for y in (r.lower, r.upper):
                    top.plot([ix - 0.21, ix + 0.21], [y, y], lw=0.74, c=MID)
                top.plot([ix, ix], [r.low, r.high], lw=2.48, c=SLOPE)
                clear = r.lower > 0
                top.scatter(
                    ix, r.gain, fc=SLOPE if clear else "white", ec=SLOPE, lw=0.72, s=16.8, zorder=4
                )
            else:
                assert dom == "essay"
                top.text(ix, 4.35, "–", ha="center", va="center", color=MID)
            for k2 in [k] if dom == "ALL" else ["auc", "f1"]:
                if is_matched:
                    if dom == "ALL":
                        row0 = (
                            data("panel_comparisons")
                            .query("split=='matched' and category=='pooled'")
                            .set_index("method")[k2]
                        )
                    else:
                        row0 = comparison("matched", "domain", [dom], k2).iloc[0]
                else:
                    row0 = f.loc[(case, dom, slice(None)), k2].droplevel([0, 1])
                assert set(row0.index) == set(CONFIG)
                if k2 == k and row in u.index:
                    np.testing.assert_allclose(
                        100 * (row0.rpa - row0.r0), r.gain, atol=1e-8, rtol=0
                    )
                g = 100 * (row0.rpa - row0.drop("rpa").max())
                assert -2.38 < g < 9.58
                x = ix if dom == "ALL" else ix + (-0.211 if k2 == "auc" else 0.211)
                co = ALERT if g < 0 else (BLUE if k2 == "auc" else STEEL)
                a.bar(x, g, 0.624 if dom == "ALL" else 0.365, fc=co, lw=0, zorder=3)
                if g < 0:
                    a.plot(
                        [x - 0.183, x + 0.183],
                        [g, g],
                        color=co,
                        lw=0.9,
                        solid_capstyle="butt",
                        zorder=4,
                    )
        letter(fig, a, "(" + chr(97 + j) + ") " + TASK[case], 1.32)
        x0 += width + 5.3
    save(fig, "fig3_contrasts")


def identity():
    """Raw AUROC, paired losses on shuffling and gains remaining over forward only."""
    from records import follow

    order = TASKS + ["macro", "matched"]
    base = (
        table("historical_all")
        .query("method=='forward' and domain=='ALL'")
        .set_index("task")
        .auc.to_dict()
    )
    base["macro"] = np.mean(list(base.values()))
    base["matched"] = (
        table("new_aggregate")
        .query("method=='forward' and category=='pooled' and split=='matched'")
        .auc.item()
    )
    q = follow("identity_ci").set_index(["task", "reference"], verify_integrity=True)
    col = [BLUE, CONTR, SLOPE, "#68727d"]
    markers = ["o", "s", "^", "D"]
    fig = canvas(TEXT, 175)
    key(
        fig,
        [
            Line2D(
                [],
                [],
                ls="",
                marker=m,
                ms=4.45,
                markerfacecolor=c if j in (0, 2) else "white",
                markeredgecolor=c,
                markeredgewidth=0.82,
            )
            for j, (c, m) in enumerate(zip(col, markers))
        ],
        ["Intact T2PA", "Equal count", "Free permutation", "Forward only"],
        0,
        fig.W,
        161.45,
        length=1.3,
        spacing=1.83,
    )
    panels = []
    for k, (left, w, limits, ticks) in enumerate(
        [
            (43.4, 146.3, (0.786, 0.92), [0.8, 0.84, 0.88, 0.92]),
            (206, 110, (-0.34, 7.54), [0, 2, 4, 6]),
            (333.6, 117.6, (-0.43, 8.55), [0, 2, 4, 6, 8]),
        ]
    ):
        ax = axes(fig, left, 31, w, 126.8)
        panels.append(ax)
        frame(ax)
        ax.spines["left"].set_visible(False)
        ax.set(xlim=limits, ylim=(5.5, -0.5), yticks=range(6))
        ax.set_yticklabels(["RAID", "L3", "L2", "L1", "Mean", "Matched"] if k == 0 else [""] * 6)
        ax.tick_params(axis="y", length=0, pad=2.3)
        ax.set_xticks(ticks, [f"{v:.2f}"[1:] if k == 0 else str(v) for v in ticks])
        for j in [0, 2, 4]:
            ax.axhspan(
                j - 0.5, j + 0.5, color=("#dbeaf5" if j == 4 else "#edf2f6"), lw=0, zorder=-3
            )
        if k:
            ax.axvline(0, color=MID, lw=0.66, zorder=0.12)
    a, b, c = panels
    for i, t in enumerate(order):
        r = [q.loc[(t, name)] for name in ("frequency", "free")]
        assert r[0].new == r[1].new
        vals = [r[0].new, r[0].old, r[1].old, base[t]]
        yy = i + np.array([-0.37, -0.12, 0.13, 0.38])
        a.plot(vals, yy, color="#96a8ba", lw=0.78, zorder=1)
        for j, x in enumerate(vals):
            a.scatter(
                x,
                yy[j],
                marker=markers[j],
                s=[15.8, 12.2, 14.3, 9.45][j],
                fc=col[j] if j in (0, 2) else "white",
                ec=col[j],
                lw=0.33 if j in (0, 2) else 0.73,
                zorder=3,
            )
        for j, v in enumerate(r):
            y = i + (j - 0.5) * 0.4
            assert 0 < v.low <= v.delta_pp <= v.high < 7.54
            co = col[j + 1]
            b.errorbar(
                v.delta_pp,
                y,
                xerr=[[v.delta_pp - v.low], [v.high - v.delta_pp]],
                fmt="none",
                ecolor=co,
                capthick=0.76,
                capsize=1.88,
                lw=1.02,
            )
            b.scatter(
                v.delta_pp,
                y,
                marker=markers[j + 1],
                ec=co,
                fc="white" if j == 0 else co,
                s=15.75,
                lw=0.74,
                zorder=4,
            )
        for j, v in enumerate(vals[:3]):
            gain = 100 * (v - vals[-1])
            assert 0 < gain < 8.55
            c.barh(i - 0.24 + j * 0.24, gain, 0.193, fc=col[j], lw=0)
    for ax, title in zip(
        panels, ["(a) AUROC", "(b) Loss vs. intact (pp)", "(c) Over forward (pp)"]
    ):
        letter(fig, ax, title, 1.45)
    save(fig, "fig4_identity")


def response():
    """Link the example column to a development-only decomposition by type count."""
    from credits import BINS, Parameters
    from example import replay

    p = Parameters()
    v = replay()
    fig = canvas(TEXT, 163)
    pos, neg, zero = "#217e83", "#ae3b59", "#b7c3cc"
    orig, machine = "#6d54ac", "#a86612"
    key(
        fig,
        [Patch(fc=c) for c in (pos, zero, neg, orig, machine)],
        ["Positive", "Between floor and zero", "At floor", "Human", "Machine"],
        0,
        fig.W,
        149.4,
        length=1.25,
        spacing=1.94,
    )
    a = axes(fig, 31, 46.4, 102, 97)
    frame(a, True, "#81919d")
    a.set(xlim=(0, 1.2), ylim=(0, 1.2))
    a.set_xticks([0, 0.4, 0.8, 1.2], ["0", ".4", ".8", "1.2"])
    a.set_yticks([0, 0.4, 0.8, 1.2], ["0", ".4", ".8", "1.2"])
    a.set_xlabel("Spread C", labelpad=1.15)
    a.set_ylabel("Misplacement D", labelpad=0.64)
    x = np.linspace(0, 1.2, 121)
    low = x * p.slack
    high = low + p.abstain
    a.fill_between(x, 0, low, color=blend(pos, 0.225), lw=0)
    a.fill_between(x, low, high, color=blend(zero, 0.43), lw=0)
    a.fill_between(x, high, 1.3, color=blend(neg, 0.185), lw=0)
    a.plot(x, low, lw=0.97, c=pos)
    a.plot(x, high, lw=0.97, c=neg)
    a.text(0.24, 0.915, "Floor", ha="center", color=neg)
    a.text(0.855, 0.262, "Positive", ha="center", color=pos)
    a.scatter([v["C"]], [v["D"]], s=17.2, ec=INK, fc=INK, lw=0.34, zorder=4)
    a.text(0.328, 0.094, "“" + v["doc"]["window"][1] + "”", color=INK)
    z = data("type_strata")
    assert len(z) == 2 * len(BINS)
    b = axes(fig, 168, 46.4, 119, 97)
    c = axes(fig, 329, 46.4, 122, 97)
    for ax in [b, c]:
        frame(ax, True, "#81919d")
        ax.set_xticks(range(5), BINS)
        ax.set_xlim(-0.55, 4.55)
        ax.set_xlabel("Count per passage", labelpad=1.25)
    b.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    b.set_ylabel("Types (%)", labelpad=0.85)
    c.set(ylim=(-0.060, 0.056))
    c.set_yticks([-0.05, -0.025, 0, 0.025, 0.05], ["−.05", "−.025", "0", ".025", ".05"])
    c.axhline(0, color=INK, lw=0.69)
    c.set_ylabel("Contribution to A", labelpad=0.31)
    for i, (col, name) in enumerate([(orig, "Human"), (machine, "Machine")]):
        y = z[z.machine == i].sort_values("bin")
        xx = np.arange(len(BINS)) + (i - 0.5) * 0.407
        at = np.zeros_like(xx)
        for prop, ink in [
            (y.positive, pos),
            (y.types - y.positive - y.floor, zero),
            (y.floor, neg),
        ]:
            b.bar(xx, 100 * prop / y.types, width=0.365, bottom=at, color=ink, lw=0)
            at += 100 * np.array(prop / y.types)
        np.testing.assert_allclose(at, 100)
        c.bar(xx, y.contribution, width=0.362, color=col, lw=0)
    for ax, title in zip(
        [a, b, c], ["(a) Type credit", "(b) Human then machine", "(c) Weighted evidence"]
    ):
        letter(fig, ax, title, 1.22)
    save(fig, "fig7_response")
