"""Inspect the delivered PDFs themselves: font, printed size, width and vector content.

python inspect_figures.py
"""

import sys
import fitz
from style import OUT as FIGURES, LOW, HIGH

WIDTH = {
    name: 218.27 if name == "fig1_witness" else 453.54
    for name in (
        "fig1_witness",
        "fig2_assignment",
        "fig3_contrasts",
        "fig4_identity",
        "fig5_edits",
        "fig6_risk",
        "fig7_response",
        "fig8_operations",
        "fig9_evolution",
        "fig10_languages",
    )
}


def comparison_clearance(page):
    """One dot per paired endpoint, five of them with bands containing zero."""
    markers = []
    for path in page.get_drawings():
        box = path["rect"]
        if (
            17 < box.y0 < 77
            and abs(box.width - 16.8**0.5) < 0.003
            and path["fill"]
            and abs(box.height - box.width) < 0.05
        ):
            markers.append(
                (box.x0 - path["width"] / 2, box.x1 + path["width"] / 2, min(path["fill"]) > 0.99)
            )
    assert len(markers) == 35 and sum(m[2] for m in markers) == 5, markers
    markers.sort()
    return min(b[0] - a[1] for a, b in zip(markers, markers[1:]))


def main():
    found = {p.stem for p in FIGURES.glob("*.pdf")}
    assert found == set(WIDTH), found ^ set(WIDTH)
    for name, width in WIDTH.items():
        doc = fitz.open(FIGURES / f"{name}.pdf")
        assert len(doc) == 1
        page = doc[0]
        assert abs(page.rect.width - width) < 0.05, (name, page.rect.width)
        spans = [
            s
            for b in page.get_text("dict")["blocks"]
            for l in b.get("lines", [])
            for s in l["spans"]
            if s["text"].strip()
        ]
        fonts, sizes = {s["font"] for s in spans}, {round(s["size"], 2) for s in spans}
        assert fonts == {"TimesNewRomanPSMT"}, (name, fonts)
        assert sizes and min(sizes) >= LOW and max(sizes) <= HIGH, (name, sizes)
        embedded = page.get_fonts()
        assert embedded and all(f[1] == "ttf" for f in embedded), (name, embedded)
        assert not page.get_images() and page.get_drawings(), name
        assert all(page.rect.contains(fitz.Rect(s["bbox"]) + (0, 3, 0, -3)) for s in spans), name
        print(
            f"{name}: {page.rect.width:.2f} x {page.rect.height:.2f} bp, {len(spans)} labels, Times New Roman regular at {min(sizes):g}..{max(sizes):g} bp, vector"
        )
    with fitz.open(FIGURES / "fig3_contrasts.pdf") as doc:
        gap = comparison_clearance(doc[0])
    assert gap >= 0.8, gap
    print(f"Paired intervals: minimum horizontal marker clearance {gap:.2f} bp")


if __name__ == "__main__":
    sys.exit(main())
