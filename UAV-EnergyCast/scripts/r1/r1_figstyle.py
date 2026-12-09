"""Shared helpers for the R1 figures: the article style (scripts/final/fp_figures.py and the V5 style module it carries, imported,
never edited), the label check of the article figures, a text colour chosen by contrast, and a deterministic save with the
printed-width check of scripts/polish/pl_print_figures.py (plot width 123 mm, at most 130.5 mm with margins)."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "final"))
import _fppath  # noqa: E402,F401
import fp_figures as FP  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
from matplotlib.colors import to_rgb  # noqa: E402

F = FP.F
C, INK, INK2, SMALL = F.C, F.INK, F.INK2, F.SMALL
ART_W = 123 / 25.4                     # inches, as pl_print_figures.py
MAX_W_MM = 130.5
# sequential blue ramp of the article palette (dataviz reference, steps 100-700); light = small value
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _lum(rgb):
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a, b) -> float:
    la, lb = sorted((_lum(to_rgb(a)), _lum(to_rgb(b))), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def ink_on(fill) -> str:
    """White or the primary ink, whichever contrasts more with the fill (WCAG ratio)."""
    return "#ffffff" if contrast("#ffffff", fill) >= contrast(INK, fill) else INK


def save(fig, stem: Path, letter=True, tight=True) -> dict:
    """Letter the panels, check the labels as the article figures are checked, save PDF/SVG/PNG without timestamps."""
    if letter:
        F.letter_panels(fig)
    FP.relabel_and_check(fig)
    fig.canvas.draw()
    kw = dict(bbox_inches="tight", pad_inches=0.02) if tight else {}
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None}, **kw)
    fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None}, **kw)
    fig.savefig(stem.with_suffix(".png"), dpi=300, **kw)
    w, h = pdf_size_mm(stem.with_suffix(".pdf"))
    assert w <= MAX_W_MM, (stem.name, w)
    return dict(width_mm=round(w, 1), height_mm=round(h, 1))


def pdf_size_mm(path: Path):
    """Width and height of the saved PDF page in mm (read with the standard library: the MediaBox of the first page)."""
    import re
    raw = path.read_bytes()
    m = re.search(rb"/MediaBox\s*\[\s*([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s*\]", raw)
    x0, y0, x1, y1 = (float(v) for v in m.groups())
    return (x1 - x0) / 72 * 25.4, (y1 - y0) / 72 * 25.4
