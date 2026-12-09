"""Final-phase window sets: other history lengths (EXP71) and the pooled two-dataset training set (EXP72).

Built with the frozen V5 window code (energycast_v5.motion_data.task_windows on the verified EXP33 grids), cached
as derived data under checkpoints/final/window_cache. The 30-s sets are exactly energycast_v5.experiment_data's.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from energycast_v5.common import PROJECT, RESULTS, sha256
from energycast_v5.experiment_data import DIRECTIONS, SPLIT_NAMES, direction_data, frames_for
from energycast_v5.motion_data import TaskWindows, splits, task_windows

CACHE = PROJECT / "checkpoints/final/window_cache"


def _key(extra: str) -> str:
    parts = [sha256(PROJECT / "src/energycast_v5/motion_data.py"), sha256(RESULTS / "EXP51_motion_audit/vertical_sign.json"), extra]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def windows_lookback(flights, tag: str, lookback: int) -> TaskWindows:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{tag}_L{lookback}_{_key(','.join(sorted(flights)) + f'|L{lookback}')}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            return TaskWindows(**{k: z[k] for k in TaskWindows.__dataclass_fields__})
    w = task_windows(frames_for(flights), "joint_task", lookback=lookback)
    np.savez(path, **{k: getattr(w, k) for k in TaskWindows.__dataclass_fields__})
    return w


def direction_data_lookback(direction: str, lookback: int, cap=12000, cap_seed=42) -> dict:
    """Like energycast_v5.experiment_data.direction_data but with another history length (30 -> identical sets)."""
    if lookback == 30:
        return direction_data(direction, cap, cap_seed)
    src, tgt = DIRECTIONS[direction]
    tab = splits()
    out = {}
    for name, (side, split) in SPLIT_NAMES.items():
        ds = src if side == "source" else tgt
        flights = tab[(tab.dataset == ds) & (tab.split == split)].flight_id.tolist()
        w = windows_lookback(flights, f"{ds}_{split}", lookback)
        if name == "train" and len(w.x) > cap:
            keep = np.sort(np.random.default_rng(cap_seed).choice(len(w.x), cap, replace=False))
            w = TaskWindows(*[getattr(w, k)[keep] for k in TaskWindows.__dataclass_fields__])
        out[name] = w
    return out


def concat(*parts: TaskWindows) -> TaskWindows:
    return TaskWindows(*[np.concatenate([getattr(w, k) for w in parts]) for k in TaskWindows.__dataclass_fields__])


def pooled_data(cap=12000, cap_seed=42) -> dict:
    """EXP72: pooled source-train and validation sets plus each dataset's held-out sets (original splits)."""
    a = direction_data("AMOVFLY_to_M100D", cap, cap_seed)
    m = direction_data("M100D_to_AMOVFLY", cap, cap_seed)
    return dict(train=concat(a["train"], m["train"]), validation=concat(a["validation"], m["validation"]),
                domain_train=np.r_[np.full(len(a["train"].x), "AMOVFLY"), np.full(len(m["train"].x), "M100D")],
                domain_validation=np.r_[np.full(len(a["validation"].x), "AMOVFLY"), np.full(len(m["validation"].x), "M100D")],
                held_out={"AMOVFLY": dict(validation=a["validation"], calibration=a["calibration"], test=a["source_test"]),
                          "M100D": dict(validation=m["validation"], calibration=m["calibration"], test=m["source_test"])})
