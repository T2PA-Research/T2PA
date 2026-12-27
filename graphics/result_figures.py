"""Figures that report measurements."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from records import TASK, TASKS, follow, main, one
from style import BLUE, COLUMN, GREEN, GREY, INK, LIGHT, ORANGE, PAGE, axes, below, figure, save

NAMES = {"news": "News", "books": "Books", "wiki": "Wiki", "abstracts": "Abstracts", "reddit": "Reddit",
         "recipes": "Recipes", "poetry": "Poetry", "reviews": "Reviews", "arxiv": "arXiv", "writing": "Writing",
         "ALL": "Pooled"}


def interval(ax, r, y, color, marker):
    ax.plot([r.lower, r.upper], [y, y], color=color, lw=.8, solid_capstyle="butt")
    ax.plot([r.low, r.high], [y, y], color=color, lw=2.6, solid_capstyle="butt")
    clear = r.lower > 0
    ax.plot(r.gain, y, marker=marker, ms=5, color=color, mfc=color if clear else "white", mew=1.1, zorder=4)


def gains():
    t = main("simultaneous")
    H = 214
    fig = figure(PAGE, H)
    base, height = 40, 142
    plain = [(k, "auc") for k in ("news", "books", "wiki", "abstracts", "reddit", "recipes", "poetry", "reviews")]
    plain += [("ALL", "auc"), ("ALL", "f1")]
    labels = [NAMES[k] + (" F1" if m == "f1" else "") for k, m in plain]
    for tag, x, w, sel in (("a", 52, 92, "original"), ("c", 360, 92, "additional")):
        ax = axes(fig, x, base, w, height)
        g = t[t.panel == "original"] if sel == "original" else t[t.panel != "original"]
        g = g[g.task == "R2"] if sel == "original" else g
        for i, (k, m) in enumerate(plain):
            interval(ax, one(g, domain=k, metric=m), i, BLUE, "o")
        ax.set(ylim=(len(plain) - .4, -.6), xlim=(-4.2, 12.2), xticks=[0, 5, 10])
        ax.set_yticks(range(len(plain)), labels)
        ax.axvline(0, color=INK, lw=.7, ls=(0, (3, 2)), zorder=0)
        ax.axhline(7.5, color=LIGHT, lw=.7, zorder=0)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Gain over NTS (pp)")
        below(fig, ax, f"({tag})", 4)
    ax = axes(fig, 200, base, 100, height)
    rows = [("arxiv", "auc"), ("writing", "auc"), ("news", "auc"), ("ALL", "auc"), ("ALL", "f1")]
    levels = (("H3", BLUE, "o"), ("H2", ORANGE, "s"), ("H1", GREEN, "^"))
    for i, (k, m) in enumerate(rows):
        for j, (q, c, mk) in enumerate(levels):
            interval(ax, one(t[t.panel == "original"], task=q, domain=k, metric=m), i + .27 * (j - 1), c, mk)
    ax.set(ylim=(4.55, -.55), xlim=(-1.4, 13.2), xticks=[0, 5, 10])
    ax.set_yticks(range(5), [NAMES[k] + (" F1" if m == "f1" else "") for k, m in rows])
    ax.axvline(0, color=INK, lw=.7, ls=(0, (3, 2)), zorder=0)
    ax.axhline(2.5, color=LIGHT, lw=.7, zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Gain over NTS (pp)")
    below(fig, ax, "(b)", 4)
    k = dict(ls="none", ms=5, mew=1.1)
    fig.legend(handles=[Line2D([], [], color=INK, lw=2.6), Line2D([], [], color=INK, lw=.8),
                        Line2D([], [], color=INK, marker="o", mfc="white", **k)],
               labels=["95% interval", "Simultaneous band", "Band includes zero"],
               loc="lower center", bbox_to_anchor=(.5, 200 / H), ncol=3)
    fig.legend(handles=[Line2D([], [], color=c, marker=mk, **k) for _, c, mk in levels],
               labels=["RAID and HART L3", "HART L2", "HART L1"],
               loc="lower center", bbox_to_anchor=(.5, 186 / H), ncol=3)
    save(fig, "gains")


def identity():
    a = follow("identity_arms")
    h, n = main("historical_all"), main("new_aggregate")
    get = lambda q, m: one(a, task=q, method=m).auc
    fwd = {q: one(h, task=q, method="forward", domain="ALL").auc for q in TASKS}
    fwd["matched"] = one(n, split="matched", category="pooled", method="forward").auc
    data = {q: [fwd[q], get(q, "free"), get(q, "frequency"), get(q, "rpa")] for q in TASKS + ["matched"]}
    data["macro"] = np.mean([data[q] for q in TASKS], axis=0)
    order = TASKS + ["macro", "matched"]
    H = 166
    fig = figure(COLUMN, H)
    ax = axes(fig, 48, 27, 164, 104)
    marks = [("Forward only", GREY, "x"), ("Free permutation", ORANGE, "^"), ("Equal count", GREEN, "s"), ("Intact T2PA", BLUE, "o")]
    for i, q in enumerate(order):
        v = data[q]
        ax.plot([min(v), max(v)], [i, i], color=LIGHT, lw=1.4, zorder=1)
        for x, (_, c, m) in zip(v, marks):
            ax.plot(x, i, marker=m, ms=5.6, color=c, mew=1.4 if m == "x" else .6, zorder=3, ls="none")
    ax.axhline(3.5, color=LIGHT, lw=.7, zorder=0)
    ax.set(ylim=(5.5, -.5), xlim=(.785, .925), xticks=[.80, .85, .90])
    ax.set_xticklabels([".80", ".85", ".90"])
    ax.set_yticks(range(6), [TASK[q] for q in order])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("AUROC")
    fig.legend(handles=[Line2D([], [], color=c, marker=m, ls="none", ms=5.6, mew=1.4 if m == "x" else .6) for _, c, m in marks],
               labels=[m[0] for m in marks], loc="lower center", bbox_to_anchor=((48 + 82) / COLUMN, 137 / H), ncol=2, handlelength=1)
    save(fig, "identity")


MITER = {"D": 2 ** .5, "^": 5 ** .5}     # how far a stroked corner extends beyond the half width


def separate(ax, clearance=.5):
    """Require a vertical or horizontal gap (bp) between the drawn boxes of all markers."""
    boxes = []
    for line in ax.lines:
        name = line.get_marker()
        if name in ("None", "", " ", None):
            continue
        style = MarkerStyle(name)
        shape = style.get_path().transformed(style.get_transform()).get_extents()
        size, edge = line.get_markersize(), line.get_markeredgewidth() / 2 * MITER.get(name, 1)
        x, y = ax.transData.transform((line.get_xdata()[0], line.get_ydata()[0])) * 72 / ax.figure.dpi
        boxes.append((x + size * shape.x0 - edge, x + size * shape.x1 + edge,
                      y + size * shape.y0 - edge, y + size * shape.y1 + edge))
    gaps = [max(p[0] - q[1], q[0] - p[1], p[2] - q[3], q[2] - p[3]) for i, p in enumerate(boxes) for q in boxes[i + 1:]]
    assert len(boxes) == 16 and min(gaps) >= clearance, min(gaps)
    print(f"  revision: smallest gap between marker boxes {min(gaps):.2f} bp")


def revision():
    t = main("origin_contrasts").query("domain=='ALL'")
    pairs = [("H", "G", "Neither"), ("H-edit", "G", "Human draft"), ("H", "G-edit", "Machine draft"), ("H-edit", "G-edit", "Both")]
    marks = [("Forward only", "forward", GREY, "x"), ("Reverse only", "reverse", ORANGE, "^"), ("T2PA", "rpa", BLUE, "o"), ("CPD", "cpd", INK, "D")]
    lane_gap, row = 8.8, 37.0        # bp, wide enough to separate all marker boxes
    H = 62 + 4 * row
    fig = figure(COLUMN, H)
    ax = axes(fig, 68, 27, 144, 4 * row)
    for i, (a, b, _) in enumerate(pairs):
        v = [100 * one(t, negative=a, positive=b, method=m).same_source for _, m, _, _ in marks]
        for lane, (x, (_, _, c, mk)) in enumerate(zip(v, marks)):
            y = i + lane_gap / row * (lane - 1.5) - .02
            ax.plot(x, y, marker=mk, ms=5.6, color=c, mew=1.4 if mk == "x" else 1, ls="none", zorder=3,
                    mfc="none" if mk == "D" else c)
    for y in (.5, 1.5, 2.5):
        ax.axhline(y, color=LIGHT, lw=.7, zorder=0)
    ax.set(ylim=(3.5, -.5), xlim=(57, 101), xticks=[60, 70, 80, 90, 100])
    ax.set_yticks(range(4), [p[2] for p in pairs])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Pairs ordered correctly (%)")
    fig.legend(handles=[Line2D([], [], color=c, marker=mk, ls="none", ms=5.6, mew=1.4 if mk == "x" else 1, mfc="none" if mk == "D" else c)
                        for _, _, c, mk in marks],
               labels=[m[0] for m in marks], loc="lower center", bbox_to_anchor=((68 + 72) / COLUMN, (33 + 4 * row) / H), ncol=2, handlelength=1)
    separate(ax)
    save(fig, "revision")


def run():
    gains()
    identity()
    revision()
