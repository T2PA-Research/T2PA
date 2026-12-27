"""Draw all manuscript figures. Worked examples are computed, results are read."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from records import TASK, TASKS, follow, main, one
from style import BLUE, COLUMN, GREEN, GREY, INK, LIGHT, ORANGE, PAGE, axes, below, figure, plt, save
from appendix_tables import DOMAINS

SHADE = plt.matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#F4F7FA", "#BCD3E8", "#5C93C4"])


def short(x, n=2):
    s = f"{x:.{n}f}"
    return s[1:] if s.startswith("0") else s


def cells(ax, m, top):
    """Vector cells in matrix orientation. Missing values are neutral grey."""
    for (i, j), v in np.ndenumerate(m):
        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc="#EDEDED" if np.isnan(v) else SHADE(v / top), ec="none", lw=0))
    ax.set(xlim=(-.5, m.shape[1] - .5), ylim=(m.shape[0] - .5, -.5))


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


def witness():
    a = np.array([[.45, .40, .10, .05], [.10, .45, .40, .05], [.40, .10, .45, .05]])
    b = a.copy()
    b[0, [1, 2]] = a[0, [2, 1]]
    fig = figure(COLUMN, 143)
    for k, m in enumerate((a, b)):
        ax = axes(fig, 25 + 101 * k, 49, 90, 62)
        cells(ax, m, .5)
        for i in range(3):
            for j in range(4):
                ax.text(j, i, short(m[i, j]), ha="center", va="center")
            ax.add_patch(Rectangle((i - .46, i - .46), .92, .92, fill=False, ec=ORANGE, lw=1.6))
        for j in (1, 2):
            ax.add_patch(Rectangle((j - .42, -.42), .84, .84, fill=False, ec=INK, lw=.9, ls=(0, (2.2, 1.6))))
        ax.set_xticks(range(4), list("abcd"))
        ax.set_yticks(range(3), ["1", "2", "3"] if k == 0 else [])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        if k == 0:
            ax.set_ylabel("Prefix")
        v = evidence(m, [0, 1, 2])[0]
        ax.set_xlabel("Token type\nEvidence A = " + f"{v:+.4f}".replace("0.", ".").replace("-", "−"), linespacing=1.05)
        below(fig, ax, f"({'ab'[k]})", 3)
        print("  witness", round(v, 5))
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fill=False, ec=ORANGE, lw=1.6),
                        Rectangle((0, 0), 1, 1, fill=False, ec=INK, lw=.9, ls=(0, (2.2, 1.6)))],
               labels=["Observed token", "Exchanged entries"], loc="lower center",
               bbox_to_anchor=((25 + 95.5) / COLUMN, 117 / 143), ncol=2, handlelength=1.1, handleheight=.8)
    save(fig, "witness")


WORDS = ["the", "cat", "saw", "dog"]
SEEN = [0, 1, 2, 0, 3]
TOY = np.array([[.40, .04, .01, .04], [.02, .30, .01, .25], [.05, .02, .20, .02], [.45, .05, .02, .05], [.02, .15, .01, .35]])


def overview():
    p = np.column_stack([TOY, 1 - TOY.sum(1)])
    A, parts = evidence(p, SEEN)
    q, C, D, g = parts[0]
    print("  overview the: q", q.round(3), "C D g", round(C, 3), round(D, 3), round(g, 3), "A", round(A, 3))
    H = 184
    fig = figure(PAGE, H)
    bg = axes(fig, 0, 0, PAGE, H)
    bg.set(xlim=(0, PAGE), ylim=(0, H))
    bg.axis("off")
    x0, y0, cw, ch = 34, 42, 24.5, 17
    ax = axes(fig, x0, y0, 5 * cw, 5 * ch)
    cells(ax, np.column_stack([TOY, np.full(5, np.nan)]), .6)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, short(p[i, j]), ha="center", va="center")
        ax.add_patch(Rectangle((SEEN[i] - .45, i - .45), .9, .9, fill=False, ec=ORANGE, lw=1.6))
    ax.add_patch(Rectangle((-.5, -.5), 1, 5, fill=False, ec=BLUE, lw=1.4, clip_on=False))
    ax.set_xticks(range(5), WORDS + ["rest"])
    ax.set_yticks(range(5), [f"{i + 1} {WORDS[k]}" for i, k in enumerate(SEEN)])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Token type")
    below(fig, ax, "(a)", 4)
    bx = axes(fig, 208, y0, 60, 5 * ch)
    y = np.arange(5)
    bx.barh(y, q, height=.58, color=BLUE)
    u = np.array([k == 0 for k in SEEN]) / 2
    bx.plot(u[u > 0], y[u > 0], ls="none", marker="D", ms=5, mfc="white", mec=ORANGE, mew=1.4, clip_on=False, zorder=4)
    bx.set(xlim=(0, .6), ylim=(4.5, -.5))
    bx.set_xticks([0, .5], ["0", ".5"])
    bx.set_yticks(y, [str(i + 1) for i in y])
    bx.set_xlabel("Share of “the”")
    below(fig, bx, "(b)", 4)

    def box(x, y, w, h, text, edge=INK, fill="white"):
        bg.add_patch(Rectangle((x, y), w, h, fc=fill, ec=edge, lw=1.0))
        bg.text(x + w / 2, y + h / 2, text, ha="center", va="center", linespacing=1.08)

    def arrow(*pts, color=INK):
        xs, ys = zip(*pts)
        if len(pts) > 2:
            bg.plot(xs[:-1], ys[:-1], color=color, lw=1.1, solid_joinstyle="miter", solid_capstyle="butt")
        bg.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=8, color=color, lw=1.1,
                                     shrinkA=0, shrinkB=0))

    mid = y0 + 5 * ch / 2
    right = x0 + 5 * cw
    top = 157
    box(x0, 147, 4 * cw + 6, 20, "Frozen model, 1 pass")
    arrow((x0 + 2 * cw, 147), (x0 + 2 * cw, y0 + 5 * ch + 1))
    bg.text(x0 + 2 * cw + 5, 136.5, "n × vocabulary", ha="left", va="center")
    arrow((right + 2, mid), (196, mid), color=BLUE)
    bg.text(right + 18.5, mid + 9, "column", ha="center", va="center", color=BLUE)
    # forward branch
    arrow((right + 2, y0 + 4.5 * ch), (186, y0 + 4.5 * ch), (186, top), (208, top), color=GREEN)
    bg.text(182, top - 1, "rows", ha="right", va="center", color=GREEN)
    box(208, top - 16, 122, 32, "Forward: contrast of two\ntemperatures, L and v", GREEN)
    # reverse branch
    c0, cwid = 289, 84
    arrow((272, mid), (c0, mid), color=BLUE)
    box(c0, mid - 40, cwid, 80, "For d types:\nspread C\nmisplacement D\ncredit g", BLUE)
    box(388, mid - 27, 65, 54, "Weighted\nmean over\ntypes, A", BLUE)
    arrow((c0 + cwid, mid), (388, mid), color=BLUE)
    box(388, top - 16, 65, 32, "Score s\n(scalar)", INK, "#F1F1F1")
    arrow((330, top), (388, top), color=GREEN)
    arrow((420.5, mid + 27), (420.5, top - 16), color=BLUE)
    bg.text((c0 + 453) / 2, 4, "(c)", ha="center", va="baseline")
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=BLUE), Line2D([], [], ls="none", marker="D", ms=5, mfc="white", mec=ORANGE, mew=1.4)],
               labels=["model q", "text u"], loc="lower center", bbox_to_anchor=(238 / PAGE, 129 / H), ncol=2,
               handlelength=.8, handleheight=.6, columnspacing=.8)
    save(fig, "overview")


if __name__ == "__main__":
    witness()
    overview()
    import result_figures
    result_figures.run()
