"""Where rankings change across operations, generators and languages."""

from style import np, canvas, TEXT, axes, save, table, BLUE, MID
from registry import TASK, OPS, LANG, MODEL, comparison, rank_gap
from panels import ALERT, label_ink, frame, key, put, sym, blend, cell
from matplotlib.lines import Line2D


def operations():
    """Contrast each operation with its own unmodified parents, not a global control."""
    from panels import signed
    from matplotlib.patches import Patch
    from style import INK

    fig = canvas(TEXT, 187)
    from registry import operation_flow

    z = operation_flow()
    assert len(z) == len(OPS) and z.pairs.sum() == 1483
    order = list(z.index)
    top = z.iloc[:4]
    assert set(top.index) == {"synonym", "zero_width_space", "homoglyph", "paraphrase"}
    light = "#6a7b8a"
    accent = "#d69672"
    key(
        fig,
        [
            Line2D([], [], ls="", marker="s", mfc="white", mec=light, mew=0.84, ms=3.9),
            sym("rpa", 4.3),
        ],
        ["Parent", "Matched"],
        85,
        196,
        173.4,
        spacing=1.18,
        length=0.85,
    )
    for x, name in [(29, "Operation"), (70, "Pairs"), (217, "Δ pp"), (251.5, "Lost"), (282, "Won")]:
        put(fig, x, 180.1, name)
    bottom, height = 41.3, 129.5
    a = axes(fig, 88.5, bottom, 106, height)
    frame(a)
    a.set(xlim=(0.641, 1.011), ylim=(11.5, -0.5), yticks=[])
    a.set_xticks([0.7, 0.8, 0.9, 1], [".7", ".8", ".9", "1"])
    a.spines["left"].set_visible(False)
    a.axhspan(-0.47, 3.48, lw=0, fc="#f9eee8", zorder=-2)
    for j, k in enumerate(order):
        y = bottom + height * (11.5 - j) / 12
        r = z.loc[k]
        put(fig, 55, y, OPS[k], ha="right")
        put(fig, 70, y, str(int(r.pairs)), color=MID)
        # Separate the two handles vertically even if AUROCs coincide (no operation).
        a.plot(
            [r.parent_auc, r.matched_auc],
            [j - 0.238, j + 0.238],
            color="#9baebc",
            lw=1.29,
            zorder=1,
        )
        a.scatter(
            r.parent_auc, j - 0.238, s=11.2, marker="s", ec=light, fc="white", lw=0.76, zorder=3
        )
        a.scatter(r.matched_auc, j + 0.238, s=13.2, marker="o", ec=BLUE, fc=BLUE, lw=0.4, zorder=3)
        put(fig, 231.2, y, signed(r["shift"]), ha="right", color=ALERT if j < 4 else INK)
        for x, name, col in [(251.5, "lost", ALERT), (282, "won", BLUE)]:
            n = r[name]
            assert int(n) == n
            color = blend(col, 0.04 + 0.91 * n / z.lost.max())
            cell(fig, x, y, 27.9, 10.24, color)
            put(fig, x, y, str(int(n)), color=label_ink(color))
    a.set_xlabel("T2PA AUROC", labelpad=1.10)
    put(fig, 149, 6.7, "(a) Same-source changes by operation")
    cell(fig, 301, 97, 0.5, 166, "#b9cedd")
    # These are descriptive shares for the four largest loss counts, not selected interventions.
    key(
        fig,
        [Patch(fc=accent), Patch(fc="#dfe8ef")],
        ["First four", "Others"],
        305,
        452,
        173.4,
        length=1.25,
        spacing=1.16,
    )
    for i, (label, f) in enumerate([("Pairs", "pairs"), ("Lost", "lost")]):
        y = 157.6 - 18.2 * i
        part = top[f].sum() / z[f].sum()
        put(fig, 331.5, y, label, ha="right")
        cell(fig, 375.6, y, 81.8, 10.9, "#dfe8ef")
        cell(fig, 334.7 + 40.9 * part, y, 81.8 * part, 10.9, accent)
        put(fig, 452.4, y, f"{100 * part:.1f}%", ha="right")
    put(fig, 378.2, 121.6, "(b) Share of all pairs and losses")
    cell(fig, 379, 111.6, 140, 0.5, "#b9cedd")
    # On the same matched sample, display both the absolute AUROC and rank vs all 11 alternatives.
    for xx, t in [(346, "Group"), (371, "AUROC"), (406.5, "Rank"), (439, "Gap")]:
        put(fig, xx, 100.4, t, ha="right" if t == "Group" else "center")
    for q, (category, labels) in enumerate(
        [
            ("decoding", {"greedy": "Greedy", "sampling": "Sampling"}),
            ("repeat", {"no": "Off", "yes": "On"}),
        ]
    ):
        s = comparison("matched", category, list(labels))
        rank, gap, _ = rank_gap(s)
        for j, (k, name) in enumerate(labels.items()):
            y = 84.7 - 31.4 * q - 13.2 * j
            put(fig, 346, y, name, ha="right")
            put(fig, 371, y, f"{s.loc[k, 'rpa']:.3f}"[1:])
            c = BLUE if rank[k] == 1 else ALERT
            cell(fig, 406.5, y, 21, 11.7, blend(c, 0.17))
            put(fig, 406.5, y, str(rank[k]), color=c)
            put(fig, 439, y, signed(gap[k]), color=c)
    cell(fig, 379, 62.25, 140, 0.46, "#b9cedd")
    put(fig, 380, 21, "(c) Decoding and")
    put(fig, 380, 7.3, "repetition penalty")
    save(fig, "fig8_operations")


def evolution():
    """Margins explain why a good ranking can still yield false alarms at the RAID cutoff."""
    from registry import data
    from style import INK
    from matplotlib.patches import Patch

    t = table("transfer").query("split=='E_all' and domain!='ALL' and model!='ALL'")
    f = t.set_index(["model", "domain", "method"], verify_integrity=True)
    raw = data("threshold_bins").query("method=='rpa' and split=='E_all'")
    names = [("rpa", "T2PA"), ("r0", "NTS"), ("fast", "Fast"), ("binoculars", "Bino.")]
    fig = canvas(TEXT, 252)
    human = "#a55b10"
    gen = "#73509e"
    key(
        fig,
        [
            Patch(fc=blend(gen, 0.40)),
            Patch(fc=gen),
            Patch(fc=blend(human, 0.39)),
            Patch(fc=human),
            Line2D([], [], ls=(0, (2.4, 1.6)), lw=0.91, c=INK),
        ],
        ["Detected", "Missed", "True negative", "False alarm", "RAID cutoff"],
        0,
        fig.W,
        238.45,
        length=1.2,
        spacing=1.54,
    )
    y0, gh = 44.5, 38.9
    stride = 40.7
    first = 68.4
    w = 101.4
    xs = [first, first + w + 6.7]
    put(fig, first - 12.8, 220, "Count", color=MID)
    # Each panel keeps all 150 human and all 150 generated passages. Adjacent
    # hundredths form one bin without moving an observation across the cutoff.
    for j, (model, label) in enumerate(MODEL.items()):
        yy = y0 + (3 - j) * stride
        put(fig, 53, yy + gh / 2, label, ha="right")
        for h, (d, title) in enumerate([("writing", "Writing"), ("xsum", "XSum")]):
            a = axes(fig, xs[h], yy, w, gh)
            frame(a, False)
            a.spines["left"].set_visible(False)
            a.spines["bottom"].set_visible(j == 3)
            a.set(xlim=(-0.16, 0.48), ylim=(-34, 34), yticks=[])
            if j == 0:
                put(fig, xs[h] + w / 2, 220, title)
            if j == 3:
                a.set_xticks([-0.1, 0, 0.2, 0.4], ["−.1", "0", ".2", ".4"])
            else:
                a.set_xticks([])
            g = raw[(raw.model == model) & (raw.domain == d)]
            for label_id, co in enumerate((human, gen)):
                part = g[g.label == label_id]
                counts = part.groupby(part.bin // 2)["count"].sum()
                assert counts.sum() == 150 and counts.max() <= 33
                x = counts.index.to_numpy() * 0.02
                assert x.min() >= -0.16 and x.max() <= 0.46 + 1e-8
                values = (2 * label_id - 1) * counts.values
                errors = (x < 0) if label_id else (x >= 0)
                a.bar(
                    x,
                    values,
                    width=0.02,
                    align="edge",
                    color=[co if bad else blend(co, 0.4) for bad in errors],
                    lw=0,
                )
                r = f.loc[model, d, "rpa"]
                assert counts.values[errors].sum() == (150 - r.tp if label_id else r.fp)
            if h == 0 and j == 0:
                a.set_yticks([-30, 0, 30], ["30", "0", "30"])
            a.axhline(0, c="#8492a0", lw=0.58)
            a.axvline(0, c=INK, ls=(0, (2.45, 1.4)), lw=0.81)
            # AUROC uses all scores before their display binning.
            a.text(0.467, -19.4, "AUC " + f"{r.auc:.4f}"[1:], ha="right", va="center", color=INK)
        # One count scale within all eight rows and four detectors.
        for k, (name, title) in enumerate(names):
            x0 = 310.6 + 41.23 * k
            if j == 0:
                put(fig, x0, 226, title, color=BLUE if k == 0 else INK)
                put(fig, x0 - 9, 212.8, "FP", color=human)
                put(fig, x0 + 9, 212.8, "FN", color=gen)
            for h, d in enumerate(["writing", "xsum"]):
                r = f.loc[model, d, name]
                assert r.positive == r.n - r.positive == 150
                y = yy + gh * (0.75 - 0.5 * h)
                if k == 0:
                    put(fig, 289.8, y, ["W", "X"][h], ha="right", color=MID)
                for sign, n, co in [(-1, int(r.fp), human), (1, int(150 - r.tp), gen)]:
                    x = x0 + sign * 9

                    assert 0 <= n <= 55
                    fill = blend(co, 0.07 + 0.84 * n / 55)
                    cell(fig, x, y, 16, 16, fill)
                    put(fig, x, y, str(n), color=label_ink(fill))
        if j < 3:
            cell(fig, 260.4, yy - 0.9, 384, 0.43, "#d4e1e8")
    put(fig, 173.2, 19.2, "T2PA score minus RAID cutoff")
    put(fig, 173.2, 6.7, "(a) Passages per score bin")
    put(fig, 372, 19.2, "FP = false alarms, FN = misses")
    put(fig, 372, 6.7, "(b) Errors per 150")
    save(fig, "fig9_evolution")


def languages():
    """Pair the two metrics on each language with the English-to-Arabic cutoff transfer."""
    from registry import data
    from panels import signed
    from style import INK

    fig = canvas(TEXT, 251)
    u = (
        table("transfer_ci")
        .query("split.str.startswith('X_')", engine="python")
        .set_index(["split", "task", "metric"], verify_integrity=True)
    )
    assert set(u.reference) == {"r0"} and len(u) == 24
    legend = [
        Line2D([], [], c=BLUE, lw=1.08, ms=4.15, marker="o"),
        Line2D([], [], c=ALERT, lw=1.08, ms=4.15, marker="o"),
        Line2D([], [], ls="", mec=MID, ms=4.35, marker="o", mfc="white"),
    ]
    key(
        fig,
        legend,
        ["Gain", "Loss", "95% interval spans zero"],
        0,
        290,
        237.45,
        length=1.46,
        spacing=1.35,
    )
    human, gen = "#954d0a", "#73509e"
    key(
        fig,
        [Line2D([], [], c=gen, lw=1.26), Line2D([], [], c=human, ls=(0, (2.7, 1.25)), lw=1.26)],
        ["Generated", "Human"],
        303,
        452,
        237.45,
        length=1.5,
        spacing=1.15,
    )
    low, h = 38, 193.8
    langs = ["fr", "es", "zh", "ar"]
    # Interval lengths in the two metrics have very different ranges.
    for j, (metric, x, w, limits, xticks) in enumerate(
        [("auc", 57.8, 78.3, (-3, 14.7), [0, 5, 10]), ("f1", 177, 87, (-57, 15), [-55, -40, 0, 12])]
    ):
        a = axes(fig, x, low, w, h)
        frame(a)
        a.spines["left"].set_visible(False)

        # No estimate or interval crosses the omitted range. Equal units on
        # either side of the break keep the lengths of all confidence bars intact.
        def coord(value):
            if metric == "auc" or value >= -5:
                return value
            assert value <= -35
            return value + 26

        a.set(xlim=tuple(map(coord, limits)), ylim=(12.4, -0.59), yticks=[])
        a.set_xticks(list(map(coord, xticks)), [str(t).replace("-", "−") for t in xticks])
        if j:
            a.axvspan(-9, -5, fc="white", lw=0, zorder=-1)
            a.plot([-9, -5], [12.4, 12.4], clip_on=False, lw=1.6, c="white", zorder=4)
            for xc in [-7.9, -6.1]:
                a.plot(
                    [xc - 0.6, xc + 0.6], [12.55, 12.25], clip_on=False, c=INK, lw=0.74, zorder=5
                )
        a.axvline(0, color="#728698", lw=0.62, ls=(0, (2.7, 1.6)), zorder=0)
        for k, lang in enumerate(langs):
            start = k * 3.27
            if k in (0, 2, 3):
                a.axhspan(
                    start - 0.47,
                    start + 2.48,
                    xmin=(-5 - coord(limits[0])) / (limits[1] - coord(limits[0]))
                    if j and k != 3
                    else 0,
                    lw=0,
                    color=("#eef3f7" if k != 3 else "#f9efea"),
                    zorder=-2,
                )
            for i, task in enumerate(["H3", "H2", "H1"]):
                y = start + i
                h0 = low + h * (12.4 - y) / 12.99
                if j == 0:
                    put(fig, 54, y=h0, text=TASK[task], ha="right", color=MID)
                    if i == 1:
                        put(fig, 34.9, h0, LANG[lang], ha="right")
                b = u.loc["X_" + lang, task, metric]
                assert limits[0] < b.low < b.gain < b.high < limits[1]
                c = BLUE if b.gain > 0 else ALERT
                filled = b.low > 0 or b.high < 0
                np.testing.assert_allclose(coord(b.high) - coord(b.low), b.high - b.low, atol=1e-11)
                a.plot([coord(b.low), coord(b.high)], [y, y], color=c, lw=1.12)
                a.vlines([coord(b.low), coord(b.high)], y - 0.153, y + 0.153, lw=0.78, color=c)
                a.scatter(
                    coord(b.gain), y, s=13.25, fc=c if filled else "white", ec=c, lw=0.84, zorder=4
                )
                put(fig, x + w + 28.4, h0, signed(b.gain), ha="right", color=c)
    put(fig, 100, 7.85, "(a) ΔAUROC (pp)")
    put(fig, 232.5, 7.85, "(b) ΔF1 (pp)")
    cell(fig, 299, 130, 0.56, 204, "#c7d5df")
    # At each displayed hundredth the fraction at or above it is exact.
    margins = data("threshold_bins").query("method=='rpa' and task=='H3'")
    put(fig, 306.8, low + 93.25, "Share at or above margin (%)", rotation=90)
    for k, split in enumerate(["H_test", "X_ar"]):
        part = margins[margins.split == split]
        ax = axes(fig, 334.3, low + (1 - k) * 100.5, 113.7, 86)
        frame(ax)
        ax.set(xlim=(-0.34, 0.38), ylim=(-3, 105), yticks=[0, 50, 100])
        if k == 1:
            ax.set_xticks([-0.3, -0.15, 0, 0.15, 0.3], ["−.3", "−.15", "0", ".15", ".3"])
        else:
            ax.set_xticks([])
        ax.axvline(0, color=INK, lw=0.91, ls=(0, (2.85, 1.82)))
        ax.axvspan(0, 0.38, fc="#eef4fa", lw=0, zorder=-3)
        xs = np.arange(-34, 39)
        vals = []
        at = []
        for i in (1, 0):
            d = part[part.label == i].set_index("bin")["count"]
            assert d.sum() == 500 and d.index.min() >= xs.min() and d.index.max() < xs.max()
            counts = d.reindex(xs, fill_value=0).to_numpy()[::-1].cumsum()[::-1]
            vals.append(counts / 5)
            at.append(counts[xs == 0].item())
        ax.fill_between(xs / 100, *vals, color=blend("#758ca5", 0.155), step="pre", lw=0, zorder=-1)
        for j, vv in enumerate(vals):
            ax.step(
                xs / 100,
                vv,
                where="pre",
                lw=1.22,
                c=[gen, human][j],
                ls=["-", (0, (2.8, 1.48))][j],
                zorder=2 + j,
            )
        ax.text(0.367, 99, ["English", "Arabic"][k], ha="right", va="top")
        ylab = [69, 67]
        for j, col in enumerate([gen, human]):
            ax.text(0.363, ylab[k] - j * 16, f"{at[j]}/500", ha="right", va="center", color=col)
    put(fig, 381, 7.65, "(c) L3 score minus cutoff")
    save(fig, "fig10_languages")
