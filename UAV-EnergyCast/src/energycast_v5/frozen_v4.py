"""Read-only access to frozen V4-era power predictors on V5 windows (inference only; weights untouched)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from .common import JOURNAL, PROJECT, RESULTS, sha256

V4_NAME = {"AMOVFLY_to_M100D": "AMOVFLY_to_MDFA", "M100D_to_AMOVFLY": "MDFA_to_AMOVFLY"}
EXP24_SPLIT = {"source_test": "source_test", "target_test": "target_test"}


def selected_ma_window(direction: str) -> int:
    """V4 A3 lock: the source-validation-selected MA window for power (MA20 forward, MA10 reverse)."""
    lock = pd.read_csv(JOURNAL / "analysis_v4/outputs/A3/A3_ma_selection_source_validation.csv")
    row = lock[(lock.direction == V4_NAME[direction]) & lock.selected]
    if len(row) != 1:
        raise ValueError("A3 MA lock not found")
    return int(row.candidate.iloc[0].removeprefix("MA"))


def ma_power(x_common3: np.ndarray, window: int, horizon=60) -> np.ndarray:
    return np.repeat(x_common3[:, -window:, 0].mean(axis=1, keepdims=True), horizon, axis=1).astype(np.float32)


def exp24_members(direction: str, family="StandardTCN"):
    lock = json.loads((RESULTS / "EXP24_strong_baselines_v1/selection_lock.json").read_text(encoding="utf-8"))
    return lock["directions"][V4_NAME[direction]][family]["members"]


def exp24_neural_predict(direction: str, x_common3: np.ndarray, family="StandardTCN") -> dict:
    """Frozen EXP24 neural members (checkpoint hashes verified) and their ensemble mean, in W."""
    import sys
    sys.path.insert(0, str(PROJECT / "src"))
    from energycast.benchmark_models import make_benchmark
    out = {}
    for m in exp24_members(direction, family):
        path = PROJECT / m["checkpoint"].replace("\\", "/")
        if sha256(path) != m["checkpoint_sha256"]:
            raise ValueError(f"Frozen checkpoint changed: {path}")
        rec = torch.load(path, map_location="cpu", weights_only=True)
        model = make_benchmark(rec["family"], rec["config"], rec["floor"]).eval()
        model.load_state_dict(rec["state_dict"])
        vals = []
        with torch.inference_mode():
            for i in range(0, len(x_common3), 512):
                vals.append(model(torch.from_numpy(np.ascontiguousarray(x_common3[i:i + 512], dtype=np.float32)))[0].numpy())
        out[f"seed{m['seed']}"] = np.concatenate(vals)
    out["ensemble"] = np.mean([v for k, v in out.items()], axis=0).astype(np.float32)
    return out


def exp24_stored(direction: str, split: str, key: str, flight_id, origin_s) -> np.ndarray:
    """Stored EXP24 test-split predictions (e.g. EXP19_frozen_reference) aligned to V5 origins; NaN where absent."""
    path = RESULTS / f"EXP24_strong_baselines_v1/{V4_NAME[direction]}/{EXP24_SPLIT[split]}_predictions.npz"
    with np.load(path) as z:
        index = {(f, int(o)): i for i, (f, o) in enumerate(zip(z["flight_id"], z["origin_s"]))}
        arr = z[key]
    out = np.full((len(flight_id), arr.shape[1]), np.nan, np.float32)
    for i, (f, o) in enumerate(zip(flight_id, origin_s)):
        j = index.get((f, int(o)))
        if j is not None:
            out[i] = arr[j]
    return out


_EXP19 = {}


def exp19_energy_interval(direction: str, x_common3: np.ndarray, nominal: float):
    """Frozen V4 EXP19/EXP20 energy interval exactly as EXP44 used it (source domain,
    one anchor per flight, window-scaled scores). Returns (lower, upper, horizons_s, point energy (n,60))."""
    from energycast.exp19_quantile_pipeline import EXP19UncertaintyPredictor, interval_from_record
    if direction not in _EXP19:
        _EXP19[direction] = EXP19UncertaintyPredictor(PROJECT, V4_NAME[direction])
    pr = _EXP19[direction]
    pred = pr.predict_windows(np.ascontiguousarray(x_common3, dtype=np.float32))
    rec = next(r for r in pr.calibration if r["quantity"] == "energy" and r["calibration_domain"] == "source"
               and r["calibration_unit"] == "one_anchor_per_flight" and r["score_scale"] == "window_scaled"
               and r["nominal_coverage"] == nominal)
    lo, hi = interval_from_record(pred, rec)
    return np.asarray(lo), np.asarray(hi), list(rec["horizons_s"]), np.asarray(pred["energy_wh"])
