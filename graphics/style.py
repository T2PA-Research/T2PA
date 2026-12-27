"""Print-size style. One font, one size, no titles, no grid, no scaling in LaTeX."""
import os
import matplotlib as mpl
mpl.use("agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from records import OUT

SIZE = 10.4                 # bp, equal to the placed size
COLUMN, PAGE = 218.27, 453.54   # bp, ACL column and text widths
BLUE, ORANGE, GREEN, GREY, INK, LIGHT = "#1F5C99", "#C4581B", "#2E8B7A", "#6E7781", "#1A1A1A", "#C9CFD6"
FACE = os.environ.get("T2PA_FONT", "Times New Roman")
font_manager.findfont(font_manager.FontProperties(family=FACE), fallback_to_default=False)
mpl.rcParams.update({
    "font.family": FACE, "font.size": SIZE, "font.weight": "normal",
    "mathtext.fontset": "custom", "mathtext.rm": FACE, "mathtext.it": FACE, "mathtext.bf": FACE,
    "axes.labelsize": SIZE, "xtick.labelsize": SIZE, "ytick.labelsize": SIZE, "legend.fontsize": SIZE,
    "axes.titlesize": SIZE, "figure.titlesize": SIZE, "axes.grid": False, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "axes.edgecolor": INK,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 1.5, "pdf.fonttype": 42,
    "legend.handletextpad": 0.4, "legend.columnspacing": 1.1, "legend.labelspacing": 0.15,
    "legend.borderpad": 0, "legend.borderaxespad": 0, "legend.handlelength": 1.5,
})


def figure(width, height):
    return plt.figure(figsize=(width / 72, height / 72))


def axes(fig, x, y, w, h):
    W, H = fig.get_size_inches() * 72
    return fig.add_axes([x / W, y / H, w / W, h / H])


def below(fig, ax, tag, y):
    """Centre a panel tag under the axis, y in bp from the figure bottom."""
    W, H = fig.get_size_inches() * 72
    b = ax.get_position()
    fig.text((b.x0 + b.x1) / 2, y / H, tag, ha="center", va="baseline")


def save(fig, name):
    fig.canvas.draw()
    box = fig.bbox
    r = fig.canvas.get_renderer()
    shown = []
    for t in fig.findobj(mpl.text.Text):
        if not (t.get_visible() and t.get_text().strip()):
            continue
        assert abs(t.get_fontsize() - SIZE) < 1e-9, (t.get_text(), t.get_fontsize())
        assert t.get_fontname() == FACE and t.get_fontweight() in ("normal", 400) and t.get_fontstyle() == "normal"
        b = t.get_window_extent(r)
        if t.axes is not None and not t.get_clip_on() and b.width == 0:
            continue
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > box.width + 0.5 or b.y1 > box.height + 0.5:
            raise ValueError(f"{name}: label outside the page: {t.get_text()!r} {b.bounds}")
        shown.append((t.get_text(), b))
    for i, (s, a) in enumerate(shown):
        for u, b in shown[i + 1:]:
            if min(a.x1, b.x1) - max(a.x0, b.x0) > 0.8 and min(a.y1, b.y1) - max(a.y0, b.y0) > 2.2:
                print(f"  overlap in {name}: {s!r} / {u!r}")
    path = OUT / "figures" / f"{name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)
    print("wrote", path.name)
