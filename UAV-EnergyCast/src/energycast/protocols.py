"""Flight-isolated evaluation protocols; no held-out UAV in development splits."""
from __future__ import annotations

import pandas as pd

from .data import split_flights, validate_split


def louo_split(inventory: pd.DataFrame, held_out_uav: str, seed: int = 42) -> pd.DataFrame:
    if held_out_uav not in set(inventory.uav_id):
        raise ValueError(f"Unknown held-out UAV: {held_out_uav}")
    if inventory.flight_id.duplicated().any() or inventory.sha256.duplicated().any():
        raise ValueError("LOUO requires canonical, deduplicated flights")
    source = inventory[inventory.uav_id != held_out_uav].copy().drop(columns="split", errors="ignore")
    target = inventory[inventory.uav_id == held_out_uav].copy()
    if source.empty:
        raise ValueError("LOUO requires at least one different source UAV")
    source = split_flights(source, seed)
    # Source-domain split has only train/validation/calibration. Move the source
    # test allocation back into train: target proportions are 75/15/10.
    source.loc[source.split == "test", "split"] = "train"
    target["split"] = "test"
    result = pd.concat([source, target], ignore_index=True).sort_values("flight_id").reset_index(drop=True)
    result["held_out_uav"] = held_out_uav
    validate_louo(result, held_out_uav)
    return result


def validate_louo(table: pd.DataFrame, held_out_uav: str) -> None:
    validate_split(table)
    source = table[table.split != "test"]
    target = table[table.split == "test"]
    if target.empty or source.empty:
        raise ValueError("Empty source or held-out UAV test split")
    if held_out_uav in set(source.uav_id):
        raise ValueError("Held-out UAV leaks into training, validation or calibration")
    if set(target.uav_id) != {held_out_uav}:
        raise ValueError("Test split does not contain exactly the held-out UAV")
    if set(table[table.uav_id == held_out_uav].split) != {"test"}:
        raise ValueError("Every held-out UAV flight must be test only")
    if not {"train", "validation", "calibration"}.issubset(set(source.split)):
        raise ValueError("Source must contain separate training, validation and calibration flights")
