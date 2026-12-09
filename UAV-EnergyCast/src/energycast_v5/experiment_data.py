"""Direction-level window sets for EXP52-EXP57, built once and cached (derived data, not raw)."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .common import PROJECT, RESULTS, sha256
from .motion_data import CHANNELS, TaskWindows, series, splits, task_windows

CACHE = PROJECT / "checkpoints/v5/window_cache"
DIRECTIONS = {"AMOVFLY_to_M100D": ("AMOVFLY", "M100D"), "M100D_to_AMOVFLY": ("M100D", "AMOVFLY")}
SPLIT_NAMES = {"train": ("source", "train"), "validation": ("source", "validation"),
               "calibration": ("source", "calibration"), "source_test": ("source", "test"),
               "target_test": ("target", "test")}


def _key(extra: str) -> str:
    parts = [sha256(PROJECT / "src/energycast_v5/motion_data.py"), sha256(RESULTS / "EXP51_motion_audit/vertical_sign.json"), extra]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def frames_for(flights) -> dict:
    sign = json.loads((RESULTS / "EXP51_motion_audit/vertical_sign.json").read_text(encoding="utf-8"))
    tab = splits().set_index("flight_id")
    return {f: series(f, vz_sign=sign[tab.loc[f, "dataset"]]["vz_sign"]) for f in flights}


def windows_for(flights, tag: str, task="joint_task") -> TaskWindows:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{tag}_{task}_{_key(','.join(sorted(flights)) + task)}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            return TaskWindows(**{k: z[k] for k in TaskWindows.__dataclass_fields__})
    w = task_windows(frames_for(flights), task)
    np.savez(path, **{k: getattr(w, k) for k in TaskWindows.__dataclass_fields__})
    return w


def direction_data(direction: str, cap=12000, cap_seed=42) -> dict:
    src, tgt = DIRECTIONS[direction]
    tab = splits()
    out = {}
    for name, (side, split) in SPLIT_NAMES.items():
        ds = src if side == "source" else tgt
        flights = tab[(tab.dataset == ds) & (tab.split == split)].flight_id.tolist()
        w = windows_for(flights, f"{ds}_{split}")
        if name == "train" and len(w.x) > cap:
            keep = np.sort(np.random.default_rng(cap_seed).choice(len(w.x), cap, replace=False))
            w = TaskWindows(*[getattr(w, k)[keep] for k in TaskWindows.__dataclass_fields__])
        out[name] = w
    return out


def select_channels(x: np.ndarray, names) -> np.ndarray:
    return np.ascontiguousarray(x[:, :, [CHANNELS.index(n) for n in names]])
