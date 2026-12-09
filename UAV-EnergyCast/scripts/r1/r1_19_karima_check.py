"""R1 revision, answer 4 of checkpoint C: can the article's M100D results be compared with Karima et al. (Drones 10:215, 2026)?

    .venv-demo/Scripts/python.exe -I -X utf8 scripts/r1/r1_19_karima_check.py

A check, not a fit: nothing of their code is run. Every fact is a quotation found word for word (whitespace normalised) in the
local copies of their article and public repository (data/external/r1_dataset_papers/, sources and SHA-256 in
results/R1_dataset_papers/sources.csv), or a value read from this project's stored split and protocol files. The script stops if
a quotation is not found. It answers four questions: is the code public; do the split, the metric and the sampling interval
match ours.

Writes results/R1_karima_check/facts.csv and summary.json (a note for checkpoint D; nothing goes into an Online Resource).
"""
import json
import re
from pathlib import Path

import fitz  # PyMuPDF
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
EXT = PROJECT / "data" / "external" / "r1_dataset_papers"
RES = PROJECT / "results"
OUT = RES / "R1_karima_check"
PAPER, TRAIN, EVAL, TREE = (EXT / f for f in ("drones_10_215.pdf", "mdfa_train.py", "mdfa_evaluate.py", "mdfa_tree.json"))
REPO = "https://github.com/zalzakarima/Multi-Dilated-Fourier-Autoformer"

QUOTES = [  # (question, source, page or file, quotation)
    ("split", "paper", 8, "The data were partitioned into training and testing sets using an 80:20 ratio"),
    ("split", "train.py", None, "labels_length = 3778    # test length"),
    ("split", "train.py", None, "train_size = int((len(df_data)-labels_length) * (1-val_data-test_data))"),
    ("split", "train.py", None, "df_test = pd.DataFrame(df_data.iloc[train_size+val_size:, :])"),
    ("split", "paper", 15, "The test was conducted using Flight 177 on 9 July 2019"),
    ("split", "paper", 17, "a flight experiment was conducted using Flight 197 on 15 July 2019"),
    ("split", "paper", 18, "a heavy flight experiment was conducted using Flight 277 on 24 October 2019"),
    ("split", "evaluate.py", None, "df = pd.read_csv('./dataset/flight_197.csv')"),
    ("scaling", "train.py", None, "scaler = MinMax.fit(df)"),
    ("scaling", "evaluate.py", None, "scaler = MinMax.fit(df_data)"),
    ("metric", "paper", 15, "Three evaluation metrics are used in this study: the mean squared error (MSE), the mean absolute error (MAE), "
                            "and the coefficient of determination (R2)."),
    ("metric", "paper", 16, "the lowest MAE 35.3635 W"),
    ("horizon", "train.py", None, "seq_length = 60         # history data length"),
    ("horizon", "train.py", None, "pred_length = 1         # prediction length"),
    ("horizon", "paper", 9, "W = 60 time steps are used as the model’s input."),
    ("sampling", "paper", 7, "Table 2. Flight data availability and sampling interval."),
    ("sampling", "paper", 7, "0.1 s"),
    ("inputs", "train.py", None, "col = ['wind_speed', 'position_z', 'velocity_y', 'payload', 'power']"),
]


def norm(s):
    return " ".join(s.split())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(PAPER)
    pages = {i + 1: norm(p.get_text()) for i, p in enumerate(doc)}
    files = {"train.py": norm(TRAIN.read_text(encoding="utf-8")), "evaluate.py": norm(EVAL.read_text(encoding="utf-8"))}
    rows = []
    for q, src, page, text in QUOTES:
        hay = pages[page] if src == "paper" else files[src]
        assert norm(text) in hay, (src, page, text)
        rows.append(dict(question=q, source=src if src != "paper" else f"article p. {page}", fact=text, kind="quotation, found"))

    tree = json.loads(TREE.read_text(encoding="utf-8"))["tree"]
    paths = [t["path"] for t in tree if t["type"] == "blob"]
    test_files = sorted(p for p in paths if re.fullmatch(r"dataset/flight_\d+\.csv", p))
    has_model = "model/MDFA.py" in paths
    licence = [p for p in paths if re.match(r"(?i)licen[cs]e", Path(p).name)]
    rows.append(dict(question="code public", source="repository file list (GitHub API, retrieval 2026-12-08)",
                     fact=f"{REPO}: train.py, evaluate.py, model/MDFA.py {'present' if has_model else 'absent'}; prepared data "
                          f"dataset/flight_training.csv and {', '.join(test_files)}; licence file: {', '.join(licence) or 'none'}",
                     kind="file list"))

    # this project's side: their three test flights in our M100D split, our horizons and grid
    sp = pd.read_csv(RES / "EXP24_strong_baselines_v1" / "MDFA_flight_splits.csv").set_index("flight_id")
    theirs = {n: sp.loc[f"MDFA_M100_{n}", "split"] for n in (177, 197, 277)}
    n_test = int((sp.split == "test").sum())
    cfg = json.loads((PROJECT / "configs" / "v5" / "EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
    ours = (f"flight-level split of the 179 flights (results/EXP24_strong_baselines_v1/MDFA_flight_splits.csv), {n_test} test flights; "
            f"1-s grid, {cfg['lookback_s']}-s window, horizons {cfg['horizons_s']} s; macro-flight MAE of endpoint power (W) and "
            "cumulative energy (Wh)")
    rows.append(dict(question="split", source="results/EXP24_strong_baselines_v1/MDFA_flight_splits.csv",
                     fact="their three test flights in our split: " + ", ".join(f"flight {k}: {v}" for k, v in theirs.items()),
                     kind="stored file"))
    rows.append(dict(question="all", source="configs/v5/EXP52_speed_forecasting.json; MDFA_flight_splits.csv", fact=ours,
                     kind="this project"))
    facts = pd.DataFrame(rows)
    facts.to_csv(OUT / "facts.csv", index=False, lineterminator="\n")

    match = dict(
        code_public=bool(has_model and test_files),
        split=False, metric=False, sampling=False,
    )
    reasons = [
        "split: they split the concatenated rows of their prepared file 80:20 in time order (train.py keeps the last 3778 rows as "
        "test) and report three single test flights (177, 197, 277); this article splits by flight and tests 27 flights, and their "
        f"three test flights are in our training or calibration flights ({', '.join(f'{k}: {v}' for k, v in theirs.items())})",
        "metric and horizon: they score one-step-ahead power (pred_length = 1, a 60-step input) by MSE, MAE in W and R2 per test "
        "flight; this article scores macro-flight MAE of endpoint power and cumulative energy at 1-60 s ahead",
        "sampling: their data are at a 0.1 s interval (their Table 2); this article uses a 1-s grid, so one step is 0.1 s there "
        "and 1 s here",
        "inputs: their model reads wind speed, altitude, one velocity component, payload and power; this article's models read "
        "no wind and no payload",
        "scaling: their scaler is fitted on all rows, test rows included (train.py), and refitted on the test flight (evaluate.py)",
    ]
    summary = dict(status="CHECK_ONLY_NO_FIT", verdict="not directly comparable", matches=match, reasons=reasons,
                   their_test_flights_in_our_split=theirs, quotations=len(QUOTES), quotations_found=len(QUOTES),
                   licence_file=licence or None, repository=REPO)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
