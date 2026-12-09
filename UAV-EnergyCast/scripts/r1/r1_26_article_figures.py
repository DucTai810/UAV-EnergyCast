"""R1 Phase 4, WP4.2 and WP4.9: the three new figures of the restructured article, with the article's vocabulary.

Fig. A (accuracy over horizons) and Fig. C (within- against cross-dataset error) are drawn again by the unchanged functions of
scripts/r1/r1_13_accuracy_exhibits.py (imported, never edited) with two legend names changed (WP4.2): "Source-selected MA"
becomes "MA" (the moving average whose window is chosen on validation flights) and "Source-selected speed model" becomes
"Selected speed model". The plotted values must equal those of results/R1_accuracy_exhibits (checked below). Fig. B (source
test) is drawn again by the unchanged fig_b of scripts/r1/r1_12_distance_decomposition.py from the stored matrix, with vector
cells instead of embedded raster images (vector_fig_b); its labels already use those names.

Writes results/R1_article_figures/{fig_A_horizons, fig_B_source_test, fig_C_tradeoff}.{pdf,svg,png}, the two data files and
figure_manifest.csv (read by Paper_JINT_refocused/build_paper.py). No model is fitted (R3).
Run: .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_26_article_figures.py
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "r1"))
import r1_13_accuracy_exhibits as R13  # noqa: E402  (its functions are reused unchanged)
import matplotlib.pyplot as plt  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = R13.RESULTS / "R1_article_figures"
OLD = R13.RESULTS / "R1_accuracy_exhibits"
DEC = R13.RESULTS / "R1_distance_decomposition"
RENAME = {"Source-selected MA": "MA", "Source-Selected Speed Model": "Selected speed model"}
MAX_W, MAX_H = 174.0, 234.0          # JINT: figures at most 174 mm wide and 234 mm high


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def vector_fig_b(mat: pd.DataFrame) -> dict:
    """Fig. B (source test) drawn by the unchanged fig_b of scripts/r1/r1_12_distance_decomposition.py, with vector cells (WP4.9:
    vector PDF). Its imshow embedded the two matrices and the colour bar as raster images; here imshow is replaced, for this call
    only, by the equivalent pcolormesh (cell centres at integer positions, first row on top, same colour map and norm), and the
    colour bar is not rasterised. Values, labels, layout and size are those of fig_b."""
    import matplotlib.colorbar as mcb
    from matplotlib.axes import Axes
    import r1_12_distance_decomposition as R12

    def mesh(self, z, cmap=None, norm=None, aspect=None, **kw):
        assert aspect == "auto" and not kw, kw
        nr, nc = z.shape
        qm = self.pcolormesh(np.arange(nc + 1) - 0.5, np.arange(nr + 1) - 0.5, z, cmap=cmap, norm=norm, shading="flat")
        self.set_xlim(-0.5, nc - 0.5)
        self.set_ylim(nr - 0.5, -0.5)
        return qm

    keep = (Axes.imshow, mcb.Colorbar.n_rasterize, R12.OUT)
    Axes.imshow, mcb.Colorbar.n_rasterize, R12.OUT = mesh, 10 ** 9, OUT
    try:
        size = R12.fig_b(mat, "source_test", "fig_B_source_test")
    finally:
        Axes.imshow, mcb.Colorbar.n_rasterize, R12.OUT = keep
    assert b"/Subtype /Image" not in (OUT / "fig_B_source_test.pdf").read_bytes(), "Fig. B still holds a raster image"
    return size


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for model, new in RENAME.items():
        name, col, mk = R13.STY[model]
        R13.STY[model] = (new, col, mk)
    R13.OUT = OUT                     # the reused functions save into this folder
    allh, pairs = pd.read_csv(R13.ALLH), pd.read_csv(R13.PAIRS)
    a_df, a_size = R13.fig_a(allh)
    c_df, c_size, _ = R13.fig_c(pairs, allh)
    a_old, c_old = pd.read_csv(OLD / "fig_A_data.csv"), pd.read_csv(OLD / "fig_C_data.csv")
    # the plotted values are those of Phase 2; only the legend names differ
    for new, old in ((a_df, a_old), (c_df, c_old)):
        assert len(new) == len(old) and list(new.columns) == list(old.columns)
        num = [c for c in new.columns if pd.api.types.is_numeric_dtype(new[c])]
        assert np.allclose(new[num].to_numpy(float), old[num].to_numpy(float), rtol=1e-12, atol=0, equal_nan=True)   # CSV round trip: last-bit differences only
        assert (new.model == old.model).all() and (new.label == old.label.replace({"Source-selected MA": "MA",
                                                                                   "Source-selected speed model": "Selected speed model"})).all()
    a_df.to_csv(OUT / "fig_A_data.csv", index=False, lineterminator="\n")
    c_df.to_csv(OUT / "fig_C_data.csv", index=False, lineterminator="\n")
    vector_fig_b(pd.read_csv(DEC / "matrix.csv"))
    b_w, b_h = R13.FS.pdf_size_mm(OUT / "fig_B_source_test.pdf")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for fid, stem, size, src in (("R1_fig_A", "fig_A_horizons", a_size, "results/final_phase/all_horizon_results.csv"),
                                 ("R1_fig_B", "fig_B_source_test", dict(width_mm=round(b_w, 1), height_mm=round(b_h, 1)),
                                  "results/R1_distance_decomposition/matrix.csv"),
                                 ("R1_fig_C", "fig_C_tradeoff", c_size, "results/final_phase/all_horizon_paired_vs_ma.csv")):
        pdf = OUT / f"{stem}.pdf"
        rows.append(dict(figure=fid, file=stem, kind="result", status="CREATED", origin=f"scripts/r1/r1_26_article_figures.py",
                         width_mm=size["width_mm"], height_mm=size["height_mm"],
                         jint_size_ok=bool(size["width_mm"] <= MAX_W and size["height_mm"] <= MAX_H), sources=src,
                         source_sha256=sha(PROJECT / src), pdf_sha256=sha(pdf), created_utc=now, caption=""))
    pd.DataFrame(rows).to_csv(OUT / "figure_manifest.csv", index=False, lineterminator="\n")
    print(pd.DataFrame(rows)[["figure", "width_mm", "height_mm", "jint_size_ok"]].to_string(index=False))


if __name__ == "__main__":
    main()
