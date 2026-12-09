"""The causal forecast store reads no recorded row after its origin (run: python -m unittest tests.smart_city.test_store_causality).

For sampled origins of one stored flight per direction, the forecasts are recomputed from a copy of the recording
whose rows after the origin are overwritten with garbage; they must equal the stored row. Skipped if the store
(checkpoints/smart_city/forecast_store, git-ignored) has not been built.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from energycast_smartcity.common import STORE  # noqa: E402

STORE_DIR = STORE / "forecast_store"


@unittest.skipUnless(STORE_DIR.exists(), "forecast store not built")
class TestStoreCausality(unittest.TestCase):
    def test_future_rows_do_not_change_stored_forecasts(self):
        from energycast_smartcity.fleet import load_flight
        from energycast_smartcity.forecasters import DirectionForecasters, flight_windows
        from energycast_v5.experiment_data import frames_for
        for d, flight in (("AMOVFLY_to_M100D", None), ("M100D_to_AMOVFLY", None)):
            files = sorted((STORE_DIR / d).glob("*.npz"))
            flight = files[len(files) // 2].stem
            frame = frames_for([flight])[flight]
            rec = load_flight(d, flight, frame)
            fc = DirectionForecasters(d)
            origins = rec.store["origin_s"]
            for k in (int(origins[0]), int(origins[len(origins) // 2]), int(origins[-1])):
                mutated = frame.copy()
                cols = [c for c in mutated.columns if c not in ("time_s",)]
                if k + 1 < len(mutated):
                    mutated.loc[mutated.index[k + 1:], cols] = 7.0e3
                o, x5, x3 = flight_windows(mutated)
                i = int(np.flatnonzero(o == k)[0])
                out = fc.predict(x5[i:i + 1], x3[i:i + 1])
                row = int(rec.store_row[k])
                for key in ("P_MA", "P_EXP19", "P_D", "P_J", "P_ACEM", "P_RES", "V_MA", "V_E", "V_L", "V_J", "V_ACEM", "V_RES"):
                    self.assertLess(float(np.max(np.abs(out[key][0] - rec.store[key][row]))), 2e-3, (d, flight, k, key))


if __name__ == "__main__":
    unittest.main()
