"""Final-phase training: the verified V6 loop (energycast_v6.training.fit, itself the V5/EXP24 budget-matched recipe)
reused unchanged. The only change is the model builder, which also knows the final-phase AnchoredForecaster and
falls back to the V6 builder for every historical kind. The V6 module is not edited: its module-level `build`
name is rebound here at import time, so V6 kinds are rebuilt exactly as before.

Per-window anchors/scales (aux) travel through the loop's optional per-window array (the slot V6 used for r_t).
"""
from __future__ import annotations

import energycast_v6.training as _v6t
from energycast_final.models import build as _final_build

_v6t.build = _final_build

fit = _v6t.fit
predict = _v6t.predict
load = _v6t.load
selection_score = _v6t.selection_score
BUDGET_KEYS = _v6t.BUDGET_KEYS
