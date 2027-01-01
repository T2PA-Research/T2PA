"""Row exchanges, paired comparisons, draft edits and threshold transfer."""

from style import np, canvas, TEXT, axes, save, table, BLUE, SLOPE, CONTR, INK, MID
from registry import COLOR, MARK, DOMAIN, TASKS, TASK, data, comparison
from panels import ALERT, label_ink, TRACE_DASH, frame, key, put, sym, signed, blend, cell, short
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def quiet(ax):
    frame(ax)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def edits():
    """Conserve HART families across revision, then vary which draft is edited."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    fig = canvas(TEXT, 149)
    z = data("edit_changes").set_index(["method", "human", "machine"], verify_integrity=True)
    r = z.loc["rpa", "H-edit", "G-edit"]
    m = int(r.pairs)
    assert z.loc["rpa"].ties.eq(0).all()
    stable = int(r.before - r.lost)
    wrong = int(m - r.before - r.won)
    lost, won = int(r.lost), int(r.won)
    assert stable + won == r.after and wrong + lost == m - r.after
    a = axes(fig, 0, 0, 186, fig.H)
    a.set(xlim=(0, 186), ylim=(0, fig.H))
    a.axis("off")
    # Show each cell of the original-by-revised table as a band of true width.
    x0, x1 = 32.5, 152
    hi = 124.5
    scale = 79.0 / m
    gap = 10.0
    col = [BLUE, "#b44436", SLOPE, "#697685"]

    def flow(start, end, n, c):
        h = n * scale
        mid = (x0 + x1) / 2
        xy = [
            (x0, start),
            (mid, start),
            (mid, end),
            (x1, end),
            (x1, end - h),
            (mid, end - h),
            (mid, start - h),
            (x0, start - h),
            (x0, start),
        ]
        a.add_patch(PathPatch(Path(xy, [1, 4, 4, 4, 2, 4, 4, 4, 79]), ec="none", fc=c, lw=0))

    before = hi - scale * r.before - gap
    after = hi - scale * r.after - gap
    flow(hi, hi, stable, blend(col[0], 0.87))
    flow(hi - scale * stable, after, lost, col[1])
    flow(before, hi - scale * stable, won, col[2])
    flow(before - scale * won, after - scale * lost, wrong, col[3])
    for j, (x, count) in enumerate(((x0, r.before), (x1, r.after))):
        xx = x + (-1.7 if j == 0 else 1.7)
        for i, num in enumerate([count, m - count]):
            top = hi if not i else hi - count * scale - gap
            cell(fig, xx, top - 0.5 * scale * num, 3.4, scale * num, col[0] if not i else col[1])
            put(
                fig,
                x + (-6 if j == 0 else 6),
                top - 0.5 * scale * num,
                f"{num:,.0f}",
                color=BLUE if not i else ALERT,
                ha="right" if not j else "left",
            )
    put(fig, 32, 141.8, "Original")
    put(fig, 152, 141.8, "Both edited")
    put(fig, 92.5, 132.2, "Correct order", color=BLUE)
    put(fig, 92.5, hi - stable * scale / 2, f"{stable:,} kept", color="white")
    put(fig, 54.7, hi - stable * scale - 10.2, f"{lost} lost", color="white")
    put(fig, 40, 20.6, f"{won} recovered", color=col[2])
    put(fig, 139, 20.6, f"{wrong} still wrong", color=MID)
    put(fig, 92.5, 6.2, "(a) T2PA on the same pairs")
    cell(fig, 189, 81, 0.52, 127, "#b9cbd8")
    # Display the same four versions for all methods. Count ties as half a pair.
    names = [
        ("reverse", "Reverse"),
        ("rpa", "T2PA"),
        ("unweighted", "Count"),
        ("r0", "NTS"),
        ("forward", "Forward"),
        ("fast", "Fast"),
        ("binoculars", "Binoculars"),
    ]
    ax = axes(fig, 245.5, 29, 128, 102.5)
    quiet(ax)
    ax.set(
        xlim=(25.5, 101),
        ylim=(len(names) - 0.5, -0.5),
        xticks=[30, 50, 75, 100],
        yticks=range(len(names)),
    )
    ax.set_yticklabels([b for _, b in names])
    ax.tick_params(axis="y", pad=2.2)
    key(
        fig,
        [
            Line2D([], [], ls="", marker="o", mec=MID, mfc="white", ms=4.35, mew=0.89),
            Line2D([], [], ls="", marker="o", mec=MID, mfc=MID, ms=4.55, mew=0.45),
        ],
        ["Original", "Both edited"],
        242,
        375,
        136,
        length=1.03,
        spacing=0.94,
    )
    ax.axvline(50, ls=(0, (2, 1.65)), c="#aebdc7", lw=0.69, zorder=-2)
    put(fig, 396, 141.9, "H only")
    put(fig, 435, 141.9, "G only")
    for i, (name, label) in enumerate(names):
        b = z.loc[name, "H-edit", "G-edit"]
        c = BLUE if name == "rpa" else CONTR if name == "reverse" else "#516f88"
        x, y = b.before * 100 / m, b.after * 100 / m
        if name == "rpa":
            ax.axhspan(i - 0.44, i + 0.44, lw=0, fc="#e6f1fa", zorder=-3)
        assert y < x
        ax.plot([y, x], [i, i], color=blend(c, 0.62), lw=1.62, zorder=0)
        ax.scatter(x, i, s=17.7, fc="white", ec=MID, lw=0.84, zorder=3)
        ax.scatter(y, i, s=19.2, fc=c, ec=c, lw=0.44, zorder=3)
        ax.text(
            y - 2.95,
            i,
            f"{y:.2f}",
            ha="right",
            va="center",
            color=c,
            bbox=None if name == "rpa" else dict(fc="white", pad=0.12, ec="none"),
        )
        for xx, nn in [(396, ("H-edit", "G")), (435, ("H", "G-edit"))]:
            yy = 29 + 102.5 * (len(names) - 0.5 - i) / len(names)
            pct = z.loc[(name, *nn)].after * 100 / m
            fill = blend(BLUE, 0.075 + 0.38 * (pct - 60) / 35)
            cell(fig, xx, yy, 36, 13.5, fill)
            put(fig, xx, yy, f"{pct:.2f}", color=label_ink(fill))
    put(fig, 321.2, 6.2, "(b) Generated draft ranked higher (%)")
    save(fig, "fig5_edits")


def risk():
    """Each marker is an observed operating point on precisely the same matched sources."""
    fig = canvas(TEXT, 181)
    methods = ["rpa", "r0", "binoculars", "fast"]
    d = (
        data("panel_comparisons")
        .query("split=='matched' and category=='pooled'")
        .set_index("method")
    )
    m = data("panel_policy").query("split=='matched'").set_index("method")
    h = (
        table("human_risk")
        .query("task=='R2' and cohort!='TOEFL-distinct'")
        .set_index(["cohort", "policy", "method"])
    )
    gold = "#885735"
    key(
        fig,
        [sym(t, 5.1 if t != "fast" else 4.3) for t in methods]
        + [Line2D([], [], ls=TRACE_DASH, lw=0.83, c=gold)],
        ["T2PA", "NTS", "Binoculars", "Fast-DetectGPT", "5% dev target"],
        0,
        fig.W,
        167.5,
        spacing=1.65,
        length=1.28,
    )

    label_color = dict(COLOR, r0="#a3440d")

    def spot(p, name, x, y):
        assert p.get_xlim()[0] <= x < p.get_xlim()[1]
        p.scatter(
            x,
            y,
            s=25.2 if name != "fast" else 15.1,
            fc="white" if name in ("fast", "r0") else COLOR[name],
            ec=COLOR[name],
            lw=0.98 if name in ("fast", "r0") else 0.5,
            marker=MARK[name],
            zorder=5,
        )

    for j, tab in enumerate((d, m)):
        x0 = [30.7, 159.5][j]
        a = axes(fig, x0, 57, 94.5, 102)
        frame(a, True, "#98aeba")
        if j == 0:
            a.set(xlim=(18.9, 31.3), xticks=[20, 25, 30], ylim=(73, 86), yticks=[75, 80, 85])
            a.set_ylabel("Recall (%)", labelpad=1.53)
        else:
            a.set(
                xlim=(3.43, 5.13), xticks=[3.5, 4, 4.5, 5], ylim=(49.5, 64.3), yticks=[50, 55, 60]
            )
            a.set_xticklabels(["3.5", "4", "4.5", "5"])
            a.axvline(5, ls=TRACE_DASH, c=gold, lw=0.86, zorder=1)
        a.set_xlabel("Test FPR (%)", labelpad=2.6)
        z = tab.loc[methods]
        assert (z.pairs == 1483).all()
        xx = 100 * z.fp / z.pairs
        yy = 100 * z.tp / z.pairs
        # The only connecting lines measure the two coordinates against NTS.
        x, y = xx.rpa, yy.rpa
        xt, yt = xx.r0, yy.r0
        a.plot([xt, x, x], [yt, yt, y], lw=0.84, color="#607d92", ls=(0, (2.4, 1.48)), zorder=2)
        for t in methods:
            assert a.get_ylim()[0] < yy[t] < a.get_ylim()[1]
            spot(a, t, xx[t], yy[t])
        # Direct readouts are percentages at the marked point (not estimates of a curve).
        for k, (dx, dy, align) in enumerate(
            (
                [(4.5, -8, "left"), (-1, 8, "right"), (4.5, 0.5, "left"), (4.5, -3.5, "left")]
                if not j
                else [(-5, 1, "right"), (-1, 9.5, "left"), (-1, 7.2, "center"), (4.5, -2.8, "left")]
            )
        ):
            name = methods[k]
            a.annotate(
                f"{yy[name]:.1f}",
                (xx[name], yy[name]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=align,
                va="center",
                color=label_color[name],
            )
        f, g = z.fp.rpa - z.fp.r0, z.tp.rpa - z.tp.r0
        put(fig, x0 + 47, 18.9, f"{signed(f, 0)} FP, {signed(g, 0)} TP", color=BLUE)
        put(fig, x0 + 47, 6.7, ["(a) F1-optimal cutoff", "(b) 5% FPR cap"][j])
    cell(fig, 264.8, 96, 0.5, 133, "#c6d3dc")
    left = 322
    c = axes(fig, left, 35.8, 91.9, 125)
    quiet(c)
    c.set(xlim=(-4.7, 80), ylim=(3.52, -0.56), xticks=[0, 20, 40, 60, 80], yticks=[])
    for j, (cohort, policy) in enumerate(
        [("TOEFL", "F1"), ("TOEFL", "DEV05"), ("Hewlett", "F1"), ("Hewlett", "DEV05")]
    ):
        yy = 35.8 + 125 * (3.52 - j) / 4.08
        if j < 2:
            c.axhspan(j - 0.48, j + 0.48, lw=0, fc="#edf3f8", zorder=-2)
        if policy == "DEV05":
            c.plot([5, 5], [j - 0.46, j + 0.46], ls=TRACE_DASH, lw=0.81, c=gold)
        put(fig, 317.7, yy + 5.7, ["TOEFL", "US school"][j >= 2], ha="right")
        put(fig, 317.7, yy - 5.65, ["Max F1", "5% cap"][j % 2], ha="right", color=MID)
        for k, name in enumerate(methods[:2]):
            r = h.loc[cohort, policy, name]
            yw = j + (k - 0.5) * 0.424
            c.hlines(yw, 100 * r.low, 100 * r.high, color=COLOR[name], lw=1.1)
            c.vlines(
                [100 * r.low, 100 * r.high], yw - 0.083, yw + 0.083, color=COLOR[name], lw=0.84
            )
            spot(c, name, 100 * r.fpr, yw)
            put(
                fig,
                451,
                yy + (0.5 - k) * 0.424 * 125 / 4.08,
                f"{r.fp:.0f}/{r.n:.0f}",
                ha="right",
                color=label_color[name],
            )
    put(fig, 366.7, 6.7, "(c) Human essays flagged (%)")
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
    """Keep the observed row entries fixed and track one word through the exchange."""
    from style import COLUMN
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    from matplotlib.transforms import Affine2D

    plt_bp = lambda fig: Affine2D().scale(1 / fig.W, 1 / fig.H) + fig.transFigure
    fig = canvas(COLUMN, 187.5)
    a, b = matrices()
    names = ["let", "it", "cool", "we"]
    swap = [0, 2, 1, 3]
    ys = [164.0, 147.4, 130.8, 114.2]
    col = [BLUE, SLOPE, "#AC4946", "#8399AB"]

    def flow(x0, y0, x1, y1, h, c):
        r = h / 2
        u = x0 + 0.46 * (x1 - x0)
        v = x1 - 0.46 * (x1 - x0)
        p = [
            [x0, y0 - r],
            [u, y0 - r],
            [v, y1 - r],
            [x1, y1 - r],
            [x1, y1 + r],
            [v, y1 + r],
            [u, y0 + r],
            [x0, y0 + r],
            [x0, y0 - r],
        ]
        shape = PathPatch(
            Path(p, [1, 4, 4, 4, 2, 4, 4, 4, 79]), fc=blend(c, 0.78), ec="white", lw=0.67
        )
        shape.set_transform(plt_bp(fig))
        fig.add_artist(shape)

    put(fig, 35, 181.0, "Before")
    put(fig, 183.8, 181.0, "After")
    put(fig, 109.3, 181.0, "Next after “we”", color=MID)
    for i in [0, 3, 2, 1]:
        j = swap[i]
        assert a[0, i] == b[0, j]
        flow(58.0, ys[i], 160.0, ys[j], 30 * a[0, i] + 0.67, col[i])
        for x, y in [(57.0, ys[i]), (161.0, ys[j])]:
            cell(fig, x, y, 2.4, 30 * a[0, i], col[i])
    for i, (word, y) in enumerate(zip(names, ys)):
        for x, xval, val, c, k in [
            (15, 42.4, a[0, i], col[i], 0),
            (203, 175.4, b[0, i], col[swap[i]], 1),
        ]:
            if i == 0:
                cell(
                    fig,
                    28.7 if k == 0 else 189.4,
                    y,
                    51.5,
                    14.1,
                    blend(BLUE, 0.10),
                    ec=BLUE,
                    lw=0.68,
                )
            put(fig, x, y, word, color=INK if i != 0 else BLUE)
            put(fig, xval, y, short(val, 2), color=c if i < 3 else MID)
    put(fig, 109.0, 99.12, "(a) Exchange two alternatives")
    cell(fig, 109.0, 88.27, 214.0, 0.48, "#afc1d1")
    swatches = ["#B7C9DA", SLOPE, "#E6EDF1"]
    key(
        fig,
        [Patch(fc=c, ec="#7994a7" if j == 2 else "none", lw=0.45) for j, c in enumerate(swatches)],
        ["we", "we let", "we let it"],
        37.0,
        159.0,
        69.4,
        length=1.0,
        spacing=0.90,
    )
    bar_left, bar_w = 37.0, 122.0
    for i, p in enumerate([a, b]):
        y = 53.4 - 20.0 * i
        net, w = evidence(p, [0, 1, 2])
        put(fig, 32.0, y, ("Before", "After")[i], ha="right")
        left = bar_left
        for j, (q, co) in enumerate(zip(w[1][0], swatches)):
            x = left + q * bar_w / 2
            cell(fig, x, y, q * bar_w - 0.5, 15.45, co)
            if j == 1:
                put(fig, x, y, short(q), color="white")
            left += q * bar_w
        put(
            fig,
            195.5,
            y,
            signed(net, 4).replace("0.", "."),
            color=ALERT if net < 0 else BLUE,
        )

    put(fig, 195.5, 74.55, "A (all 3)")
    put(fig, 109.05, 9.05, "(b) Prefix probability given “it”")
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
    """Align both RAID samples on domain, HART levels on genre and three views on source."""
    from registry import HART, HN, CONFIG, GEN, OPS, rank_gap

    fig = canvas(TEXT, 196)
    u = table("simultaneous").set_index(
        ["panel", "task", "domain", "metric"], verify_integrity=True
    )
    assert len(u) == 35
    f = domains()
    clear = BLUE
    muted = "#6b8497"
    key(
        fig,
        [
            Line2D([], [], color=clear, lw=2.5, marker="o", ms=4.1),
            Line2D([], [], color=muted, lw=0.85, marker="|", ms=5),
            Line2D(
                [], [], ls="", marker="o", markeredgecolor=clear, markerfacecolor="white", ms=4.6
            ),
        ],
        ["Pointwise 95%", "Simultaneous 95%", "Band includes zero"],
        0,
        fig.W,
        182.6,
        length=2,
        spacing=2.8,
    )

    # Rows are shared across samples. All five panels have the same x limits.
    def forest(case, left, width, labels):
        ra = case in ("R2", "matched")
        orig = case != "matched"
        sample = "original" if orig else "matched"
        task = case if orig else "R2"
        domains_wanted = DOMAIN if ra else HART[:3]
        tags = (
            ["News", "Books", "Wiki", "Abstracts", "Reddit", "Recipes", "Poetry", "Reviews"]
            if ra
            else HN[:3]
        )
        entries = [(d, "auc") for d in domains_wanted] + [("ALL", "auc"), ("ALL", "f1")]
        stride = 13.15 if ra else 11.96
        a = axes(fig, left, 163 - stride * len(entries), width, stride * len(entries))
        a.set(xlim=(-3.6, 11.35), ylim=(len(entries) - 0.5, -0.5))
        quiet(a)
        a.set_yticks([])
        a.set_xticks([-3, 0, 5, 10] if ra else [0, 5, 10])
        a.axvline(0, color="#8295a4", lw=0.76, ls=(0, (2, 1.45)), zorder=0)
        a.axhspan(len(entries) - 2.5, len(entries) - 0.5, facecolor="#e6f0f8", lw=0, zorder=-2)
        a.axvspan(-4, 0, facecolor="#fbf0ec", lw=0, zorder=-3)
        put(
            fig,
            left + width / 2,
            171.9,
            {"R2": "Original", "matched": "Matched"}.get(case, TASK[case]),
        )
        for i, (dom, k) in enumerate(entries):
            if labels:
                put(
                    fig,
                    left - 4.5,
                    163 - stride * (i + 0.5),
                    (tags + ["All AUROC", "All F1"])[i],
                    ha="right",
                )
            r = u.loc[(sample, task, dom, k)]
            if orig:
                row = f.loc[(task, dom, slice(None)), k].droplevel([0, 1])
            elif dom == "ALL":
                row = (
                    data("panel_comparisons")
                    .query("split=='matched' and category=='pooled'")
                    .set_index("method")[k]
                )
            else:
                row = comparison("matched", "domain", [dom], k).iloc[0]
            assert set(row.index) == set(CONFIG)
            np.testing.assert_allclose(100 * (row.rpa - row.r0), r.gain, atol=1e-8, rtol=0)
            assert -3.6 < r.lower <= r.low < r.gain < r.high <= r.upper < 11.35
            ok = r.lower > 0
            a.plot([r.lower, r.upper], [i, i], lw=0.89, c=muted, solid_capstyle="butt", zorder=1)
            a.vlines([r.lower, r.upper], i - 0.145, i + 0.145, lw=0.76, color=muted)
            a.plot(
                [r.low, r.high],
                [i, i],
                lw=2.55,
                c=blend(clear, 0.72),
                solid_capstyle="round",
                zorder=2,
            )
            a.scatter(r.gain, i, fc=clear if ok else "white", ec=clear, lw=0.81, s=16.8, zorder=4)

    forest("R2", 56.2, 72.6, True)
    forest("matched", 138.3, 72.6, False)
    for j, case in enumerate(TASKS[1:]):
        forest(case, 276.8 + j * 60, 54.4, j == 0)
    cell(fig, 217.8, 96, 0.48, 155, "#bccdd8")
    put(fig, 108, 6.9, "(a) RAID gain over NTS (pp)")
    put(fig, 342.1, 79.2, "(b) HART gain over NTS (pp)")
    cell(fig, 341.7, 69.7, 218, 0.45, "#bccdd8")
    # The minimum margin need not correspond to the worst rank.
    left, step = 270.8, 7.35
    put(fig, 266.4, 60.3, "Group", ha="right", color=MID)
    put(fig, left + 6 * step, 60.3, "Rank of 12", color=MID)
    put(fig, 372.0, 60.3, "First", color=MID)
    put(fig, 405.0, 60.3, "Case", color=MID)
    put(fig, 440.0, 60.3, "Min Δ", color=MID)
    for j, (name, category, labels) in enumerate(
        [
            ("Domain", "domain", {d: d.capitalize() for d in DOMAIN}),
            ("Generator", "generator", GEN),
            ("Operation", "view", OPS),
        ]
    ):
        y = 46 - j * 13.05
        scores = comparison("matched", category, list(labels))
        rank, gap, _ = rank_gap(scores)
        assert (gap != 0).all() and ((rank == 1) == (gap > 0)).all()
        put(fig, 266.4, y, name, ha="right")
        for i, k in enumerate(sorted(labels, key=lambda k: (rank[k], -gap[k]))):
            x = left + step * (i + 0.5)
            win = rank[k] == 1
            col = BLUE if win else ALERT
            cell(fig, x, y, step - 0.58, 11.9, blend(col, 0.92 if win else 0.15))
            put(fig, x, y, str(rank[k]), color="white" if win else ALERT)
        worst = gap.idxmin()
        put(fig, 372.0, y, f"{(rank == 1).sum()}/{len(labels)}")
        put(fig, 405.0, y, labels[worst])
        put(fig, 452.2, y, signed(gap[worst]), ha="right", color=BLUE if gap[worst] > 0 else ALERT)
    put(fig, 337.5, 6.9, "(c) Matched AUROC and worst gap (pp)")
    save(fig, "fig3_contrasts")


def identity():
    """Show which score entries may move, and partition each gain into lost and retained."""
    from records import follow
    from example import replay
    from matplotlib.patches import Arc, Rectangle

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
    fig = canvas(TEXT, 177)
    v = replay()["doc"]
    # Permitted transpositions among the displayed token types only. Neither the
    # observed token nor the preceding token can move, even if its count matches.
    freq, free, rest = SLOPE, "#76539b", "#bdd6ed"
    key(
        fig,
        [
            Patch(fc=freq),
            Patch(fc=free),
            Patch(fc=rest),
            Line2D([], [], lw=1.1, color=INK, marker="|", ms=5.5),
        ],
        ["Equal count", "Free shuffle", "Retained gain", "95% interval for loss"],
        0,
        384,
        164.6,
        length=1.4,
        spacing=1.5,
    )
    a = axes(fig, 0, 0, 137, fig.H)
    a.set(xlim=(0, 137), ylim=(0, fig.H))
    a.axis("off")
    ids = [0, 1, 2, 4, 3]
    counts = np.array(v["counts"])[ids]
    assert counts[2] == counts[3] != counts[4] and len(set(v["window"][:5])) == 5
    slots = np.array([130.0, 110.2, 90.4, 70.6, 50.8])

    put(fig, 1, 150.5, "Type", ha="left", color=MID)
    put(fig, 44, 150.5, "Count", color=MID)
    for i, x in enumerate((72, 105)):
        col = (freq, free)[i]
        put(fig, x + 6, 150.5, ["Equal", "Free"][i], color=col)
        for u in range(5):
            y = slots[u]
            if u < 2:
                a.add_patch(Arc((x, y + 1), 4.3, 6, theta1=0, theta2=180, lw=0.9, edgecolor=INK))
                a.add_patch(Rectangle((x - 3.4, y - 3.65), 6.8, 5.25, fc=INK, lw=0))
                continue
            for t in range(u + 1, 5):
                if i == 0 and counts[u] != counts[t]:
                    continue
                a.add_patch(
                    Arc(
                        (x, (slots[u] + slots[t]) / 2),
                        1.07 * (slots[u] - slots[t]),
                        slots[u] - slots[t],
                        theta1=-90,
                        theta2=90,
                        lw=1.46,
                        edgecolor=col,
                    )
                )
            a.scatter(
                x,
                y,
                s=21.2,
                ec=col,
                lw=0.88,
                fc=col if i or (counts[2:] == counts[u]).sum() > 1 else "white",
                zorder=4,
            )

    for j, k in enumerate(ids):
        if j < 2:
            a.axhspan(slots[j] - 8.8, slots[j] + 8.8, color="#e9f1f7", lw=0, zorder=-3)
        put(fig, 1, slots[j], v["window"][k], ha="left", color=INK)
        put(fig, 44, slots[j], str(counts[j]))

    a.scatter(5.5, 34.4, s=21.2, ec=freq, fc="white", lw=0.88, zorder=4)
    put(fig, 12.7, 34.4, "No equal-count match shown", ha="left", color=MID)
    put(fig, 68.0, 19.6, f"Row {v['first']} after “{v['window'][0]}”")
    put(fig, 68.0, 6.45, "(a) Allowed exchanges")

    cell(fig, 141.5, 92, 0.52, 136, "#c8d6e1")

    left, bottom, width, height = 187, 28.0, 192, 132.0
    ax = axes(fig, left, bottom, width, height)
    quiet(ax)
    ax.set(xlim=(0, 8.37), ylim=(5.5, -0.5), yticks=range(6), xticks=[0, 2, 4, 6, 8])
    ax.set_yticklabels(["RAID", "L3", "L2", "L1", "Mean", "Matched"])
    ax.tick_params(axis="y", pad=3)
    ax.axvline(0, lw=0.58, c=MID)
    put(fig, 411, 170.5, "Lost")
    put(fig, 441, 170.5, "Kept")

    for i, t in enumerate(order):
        r = [q.loc[t, method] for method in ("frequency", "free")]
        assert r[0].new == r[1].new
        g = 100 * (r[0].new - base[t])
        if i == 4:
            ax.axhspan(i - 0.5, i + 0.5, fc="#ecf3f8", lw=0, zorder=-2)
        for j, b in enumerate(r):
            y = i + (j - 0.5) * 0.495
            col = (freq, free)[j]
            keep = 100 * (b.old - base[t])
            assert 0 < b.low < b.delta_pp < b.high < 8.37 and keep > 0
            np.testing.assert_allclose(g, keep + b.delta_pp, atol=1e-10)
            ax.barh(y, g, height=0.34, lw=0, fc=rest, zorder=1)
            ax.barh(y, b.delta_pp, height=0.34, lw=0, fc=col, zorder=2)
            ax.plot(
                [b.low, b.high], [y, y], lw=2.15, color="white", solid_capstyle="butt", zorder=3
            )
            ax.plot([b.low, b.high], [y, y], lw=0.92, color=INK, solid_capstyle="butt", zorder=4)
            ax.vlines([b.low, b.high], y - 0.10, y + 0.10, lw=1.85, color="white", zorder=3)
            ax.vlines([b.low, b.high], y - 0.098, y + 0.098, lw=0.83, color=INK, zorder=5)
            ax.vlines(g, y - 0.17, y + 0.17, lw=1.08, color=BLUE, zorder=4)
            yp = bottom + height * (5.5 - y) / 6.0
            put(fig, 411, yp, f"{b.delta_pp:.2f}", color=col)
            put(fig, 441, yp, f"{keep:.2f}", color=BLUE)

    put(fig, 300, 6.45, "(b) AUROC gain over the forward term (pp)")
    save(fig, "fig4_identity")


def response():
    """Overlay the credit rule on observed types, then decompose the mean reverse-evidence gap."""
    from credits import BINS, GRID_PER_NAT, Parameters
    from example import replay
    from style import OCHRE, PURPLE
    from matplotlib.patches import Rectangle
    from matplotlib.colors import LinearSegmentedColormap

    p = Parameters()
    fig = canvas(TEXT, 166)
    v = replay()
    z = data("type_strata")
    joint = data("type_joint")
    pos, mid, neg = SLOPE, "#ccd7df", CONTR
    # The two axes are D in nats and C in nats. The disjoint top strip counts D >= 5.
    a = axes(fig, 24, 44.5, 125, 86.2)
    frame(a, True, "#8398ab")
    a.set(xlim=(-1, 5.5), ylim=(0, 5), xticks=[-1, 0, 1, 2, 3, 4, 5], yticks=[0, 1, 2, 3, 4, 5])
    a.tick_params(axis="x", pad=2.67)
    a.set_xlabel("Spread C", labelpad=2.5)
    a.set_ylabel("D", labelpad=0.16)
    tail = axes(fig, 24, 137.2, 125, 9.3)
    tail.set(xlim=(-1, 5.5), ylim=(0, 1))
    tail.axis("off")
    put(fig, 19, 141.85, "≥5", ha="right")
    step = 1 / GRID_PER_NAT
    clipped = (
        joint.assign(top=np.minimum(joint.D_bin, 5 * GRID_PER_NAT))
        .groupby(["C_bin", "top"])
        .types.sum()
    )
    assert clipped.sum() == z.types.sum() and len(joint) == len(
        joint.drop_duplicates(["C_bin", "D_bin"])
    )
    ramp = LinearSegmentedColormap.from_list(
        "mass", ["#edf3fa", "#d8e6f1", "#739bbf", "#1f4f80", "#0e2c4e"]
    )

    def shade(n):
        return ramp(min(1.0, np.log10(n) / 4.4))

    for (i, j), count in clipped.items():
        assert -1 <= i * step < 5.5 and j >= 0
        last = j == 5 * GRID_PER_NAT
        (tail if last else a).add_patch(
            Rectangle(
                (i * step, 0 if last else j * step),
                step,
                1 if last else step,
                fc=shade(count),
                lw=0,
            )
        )
    x = np.linspace(-1, 5.5, 200)
    for dy, col in [(0, pos), (p.abstain, neg)]:
        a.plot(x, x * p.slack + dy, c="white", lw=2.07, zorder=3)
        a.plot(x, x * p.slack + dy, c=col, lw=1.15, zorder=3)
    # A leader links the actual positive-credit type to the displayed example.
    a.scatter(v["C"], v["D"], s=22, ec="white", fc=INK, lw=0.92, zorder=6, clip_on=False)
    a.annotate(
        "“" + v["doc"]["window"][1] + "”",
        xy=(v["C"], v["D"]),
        xytext=(3.10, 0.46),
        va="center",
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.85, shrinkA=1.1, shrinkB=2),
        color=INK,
        zorder=7,
    )
    key(
        fig,
        [Patch(fc=shade(n), ec="#abc0d1", lw=0.35) for n in [1, 100, 10000]],
        ["1", "100", "10,000"],
        0.2,
        155,
        152.3,
        length=0.98,
        spacing=1.12,
    )
    key(
        fig,
        [Patch(fc=col) for col in (pos, mid, neg)],
        ["Positive", "Middle", "Floor"],
        158,
        301,
        152.3,
        length=0.92,
        spacing=0.73,
    )
    key(
        fig,
        [
            Line2D([], [], marker=m, ms=4.45, mfc=fc, mew=0.86, ls="", mec=ec)
            for m, ec, fc in [("s", OCHRE, "white"), ("o", PURPLE, PURPLE)]
        ],
        ["Human", "Generated"],
        305,
        451,
        152.3,
        length=0.83,
        spacing=1.05,
    )
    # Use the same human and generated markers as the adjacent contribution panel.
    y0, hh = 44.5, 90.0
    b = axes(fig, 190.0, y0, 97.5, hh)
    quiet(b)
    b.set(
        xlim=(0, 100),
        ylim=(4.5, -0.5),
        xticks=[0, 25, 50, 75, 100],
        yticks=range(5),
        yticklabels=BINS,
    )
    b.tick_params(axis="y", pad=10.5)
    b.set_xlabel("Types (%)", labelpad=2.5)
    put(fig, 170.5, 141.8, "Count")

    mg = axes(fig, 180.5, y0, 8.5, hh)
    mg.set(xlim=(0, 1), ylim=(4.5, -0.5))
    mg.axis("off")

    c = axes(fig, 310.0, y0, 98.0, hh)
    quiet(c)
    c.set(xlim=(-0.058, 0.049), ylim=(4.5, -0.5), yticks=[])
    c.set_xticks([-0.05, 0, 0.04], ["−.05", "0", ".04"])
    c.axvline(0, color="#607387", ls=(0, (2.5, 1.8)), lw=0.76, zorder=0)
    c.set_xlabel("Contribution to A", labelpad=2.5)
    put(fig, 431.4, 141.8, "Gap share")

    groups = [z[z.machine == i].set_index("bin").sort_index() for i in range(2)]
    change = groups[1].contribution - groups[0].contribution
    assert len(change) == len(BINS) and (change > 0).all()

    for i in range(len(BINS)):
        ends = []
        for j, frame0 in enumerate(groups):
            r = frame0.loc[i]
            ends.append(r.contribution)
            left = 0.0
            ybar = i + (j - 0.5) * 0.411
            for n, col in [
                (r.positive, pos),
                (r.types - r.positive - r.floor, mid),
                (r.floor, neg),
            ]:
                width = 100 * n / r.types
                b.barh(ybar, width, height=0.347, left=left, color=col, lw=0)
                left += width
            np.testing.assert_allclose(left, 100)
            mg.scatter(
                0.55,
                ybar,
                fc=["white", PURPLE][j],
                ec=[OCHRE, PURPLE][j],
                marker=["s", "o"][j],
                s=[11.5, 12.5][j],
                lw=[0.82, 0.40][j],
                zorder=4,
            )
        if i == 0:
            c.axhspan(-0.43, 0.43, color="#eaf2f8", lw=0, zorder=-4)
        c.plot(ends, [i, i], lw=2.15, color="#99aebe", zorder=1)
        for j, value in enumerate(ends):
            c.scatter(
                value,
                i,
                fc=["white", PURPLE][j],
                ec=[OCHRE, PURPLE][j],
                marker=["s", "o"][j],
                s=[17, 18.5][j],
                lw=[1, 0.46][j],
                zorder=4,
            )
        share = 100 * change.iloc[i] / change.sum()
        yp = y0 + hh * (4.5 - i) / 5
        fill = blend(BLUE, 0.094 + 0.88 * share / 50)
        cell(fig, 432.5, yp, 36, 14.4, fill)
        put(fig, 432.5, yp, f"{share:.1f}%", color=label_ink(fill))
    for x, t in [
        (82, "(a) Types per bin"),
        (237, "(b) Credit by count"),
        (376, "(c) Mean gap by count"),
    ]:
        put(fig, x, 6.85, t)
    save(fig, "fig7_response")
