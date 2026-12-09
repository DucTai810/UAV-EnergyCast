"""R1, checkpoint F (answer 5, 8 Dec 2026): Figs. 1, 5 and 7 of the article with three labels reworded; every value is kept.

    Fig. 1 (figures/print_width/PW_framework):   "(Power-CS, earlier stage)" -> "(Power-CS, reference pipeline)"
                                                  "(frozen ensemble)"         -> "(pre-trained ensemble)", on two lines
                                                  (one line would leave its 26-mm box; the box is not changed)
    Fig. 5 (figures/print_width/PW_fold_forest):  "selected MA"               -> "fold MA"            (panels d and e)
    Fig. 7 (manuscript/figures/smart_city_final/SC_mission_tradeoff), x label:
        "Reserve-violation rate over truth-evaluable assignments" -> "Reserve-violation rate (assignments with a determinable outcome)"

Each figure is drawn by its own function, imported and called unchanged (scripts/polish/pl_print_figures.py fig_framework and
fig_fold_forest; scripts/smart_city/sc_figures.py fig_tradeoff), each in a fresh Python process so that no other module's style
is active. Only the save step is wrapped: the label text is replaced (each old label must occur the stated number of times), the
output folder is results/R1_relabelled_figures, and the files are named R1R_<name>. The stored figures and their folders are not
written (figures/print_width and the smart-city folder stay as they are).

Checks, recorded in figure_manifest.csv:
  - geometry_equal: every SVG element outside text (paths, markers, clip paths, axes, legends' handles), with its attributes,
    equals that of the stored figure; the SVG text elements differ only in the reworded labels (text_diff lists them);
  - every reworded label lies inside its figure, and in Fig. 1 inside the box that holds it.
No model is fitted and no stored result is read other than by the unchanged drawing functions (R2, R3).

Run: .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_28_relabelled_figures.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "results" / "R1_relabelled_figures"
FIGS = {   # name: (module folder, module, function, stored figure stem, new labels, captions are written by the article)
    "framework": ("polish", "pl_print_figures", "fig_framework", PROJECT / "figures" / "print_width" / "PW_framework",
                  [("(Power-CS, earlier stage)", "(Power-CS, reference pipeline)", 1), ("(frozen ensemble)", "(pre-trained\nensemble)", 1)]),
    "fold_forest": ("polish", "pl_print_figures", "fig_fold_forest", PROJECT / "figures" / "print_width" / "PW_fold_forest",
                    [("selected MA", "fold MA", 2)]),
    "mission_tradeoff": ("smart_city", "sc_figures", "fig_tradeoff",
                         PROJECT / "manuscript" / "figures" / "smart_city_final" / "SC_mission_tradeoff",
                         [("Reserve-violation rate over truth-evaluable assignments",
                           "Reserve-violation rate (assignments with a determinable outcome)", 1)]),
}
SVG = "{http://www.w3.org/2000/svg}"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def draw(name: str) -> None:
    """Child process: draw one figure with its unchanged function; replace the labels in the wrapped save."""
    folder, modname, fn, _stored, labels = FIGS[name]
    sys.path.insert(0, str(PROJECT / "scripts" / folder))
    mod = __import__(modname)
    from matplotlib.patches import Rectangle
    from matplotlib.text import Text
    orig_save = mod.save
    found = {}

    def relabel(fig):
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        for old, new, n in labels:
            hits = [t for t in fig.findobj(Text) if old in t.get_text()]
            assert len(hits) == n, (name, old, len(hits))
            for t in hits:
                t.set_text(t.get_text().replace(old, new))
            fig.canvas.draw()
            for t in hits:
                bb = t.get_window_extent(rend)
                mid = ((bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2)
                inside_fig = bb.x0 >= fig.bbox.x0 - .5 and bb.x1 <= fig.bbox.x1 + .5
                boxes = [p.get_window_extent(rend) for p in t.axes.patches if isinstance(p, Rectangle)
                         and p.get_window_extent(rend).contains(*mid)] if t.axes else []
                inside_box = all(b.x0 <= bb.x0 and bb.x1 <= b.x1 and b.y0 <= bb.y0 and bb.y1 <= b.y1 for b in boxes) if boxes else None
                found.setdefault(old, []).append(dict(new=new, inside_figure=bool(inside_fig), inside_box=inside_box,
                                                      text=t.get_text()))

    def save(fig, *a, **k):
        relabel(fig)
        return orig_save(fig, *a, **k)

    mod.save = save
    mod.OUT = OUT
    mod.MANIFEST.clear()
    getattr(mod, fn)()
    assert len(mod.MANIFEST) == 1, len(mod.MANIFEST)
    row = mod.MANIFEST[0]
    (OUT / f"_{name}_row.json").write_text(json.dumps(dict(row=row, labels=found), default=str), encoding="utf-8")


def svg_parts(p: Path):
    """Non-text SVG elements (tag and attributes, in document order) and the strings of the text elements. matplotlib names
    clip paths and marker definitions with ids hashed with a random salt (p<10 hex>, m<10 hex>), which differ on every save:
    they are renamed in order of first appearance before the comparison."""
    import re
    raw = p.read_text(encoding="utf-8")
    ids = list(dict.fromkeys(re.findall(r'id="([pm][0-9a-f]{10})"', raw)))
    for i, h in enumerate(ids):
        raw = raw.replace(h, f"{h[0]}id{i:05d}")
    root = ET.fromstring(raw)
    shapes, texts = [], []

    def walk(e, in_text):
        tag = e.tag.replace(SVG, "")
        if tag in ("metadata", "style"):
            return
        t_group = in_text or (tag == "g" and str(e.get("id", "")).startswith("text_")) or tag == "text"
        if tag == "text":
            texts.append("".join(e.itertext()))
        elif not t_group:
            shapes.append((tag, tuple(sorted((k, v) for k, v in e.attrib.items()))))
        for c in e:
            walk(c, t_group)
    walk(root, False)
    return shapes, texts


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for name, (_f, modname, fn, stored, labels) in FIGS.items():
        subprocess.run([sys.executable, "-E", "-s", "-X", "utf8", __file__, "--draw", name], check=True, cwd=PROJECT)
        side = OUT / f"_{name}_row.json"
        info = json.loads(side.read_text(encoding="utf-8"))
        side.unlink()
        row, found = info["row"], info["labels"]
        old_stem = OUT / row["file"]
        new_stem = OUT / f"R1R_{name}"
        for ext in ("pdf", "svg", "png"):
            old_stem.with_suffix("." + ext).replace(new_stem.with_suffix("." + ext))
        s_new, t_new = svg_parts(new_stem.with_suffix(".svg"))
        s_old, t_old = svg_parts(stored.with_suffix(".svg"))
        geometry_equal = s_new == s_old
        # the SVG writes one text element per line: compare the text stream, lines joined, after the replacements
        j_old, j_new = "\n".join(t_old), "\n".join(t_new)
        expect = j_old
        for old, new, _n in labels:
            expect = expect.replace(old, new)
        text_ok = j_new == expect
        diff = [(old, new) for old, new, _n in labels if old in j_old]
        lab_ok = all(all(h["inside_figure"] and h["inside_box"] is not False for h in hs) for hs in found.values())
        assert geometry_equal, f"{name}: non-text SVG elements differ from the stored figure"
        assert text_ok, f"{name}: text differs from the stored figure by more than the reworded labels: {diff}"
        assert lab_ok, f"{name}: a reworded label leaves its figure or its box: {found}"
        pdf_text = new_stem.with_suffix(".pdf").read_bytes()
        assert b"/Subtype /Image" not in pdf_text, f"{name}: raster image in the PDF"
        rows.append(dict(figure=f"R1R_{name}", file=new_stem.name, title=row.get("title", ""), kind=row.get("kind", "result"),
                         status="CREATED", origin=f"scripts/r1/r1_28_relabelled_figures.py ({modname}.{fn}, unchanged; labels reworded)",
                         note="checkpoint F, answer 5: labels reworded, values kept", caption=row.get("caption", ""),
                         width_mm=row["width_mm"], height_mm=row["height_mm"], jint_size_ok=row["jint_size_ok"],
                         sources=row.get("sources", ""), source_sha256=row.get("source_sha256", ""),
                         stored_figure=stored.relative_to(PROJECT).as_posix(), stored_pdf_sha256=sha(stored.with_suffix(".pdf")),
                         stored_svg_sha256=sha(stored.with_suffix(".svg")), pdf_sha256=sha(new_stem.with_suffix(".pdf")),
                         svg_sha256=sha(new_stem.with_suffix(".svg")),
                         labels_changed=json.dumps([[o, n, k] for o, n, k in labels], ensure_ascii=False),
                         text_diff=json.dumps(diff, ensure_ascii=False), geometry_equal=geometry_equal, text_only_labels=text_ok,
                         labels_inside=lab_ok, created_utc=now))
        print(f"R1R_{name}: geometry equal {geometry_equal}; {len(diff)} text element(s) reworded; {row['width_mm']} x {row['height_mm']} mm",
              flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(OUT / "figure_manifest.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--draw":
        draw(sys.argv[2])
    else:
        main()
