"""Tests for the EXP65 schema-safe reader and unit conversion (unittest)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from energycast_v6.independent import (duplicate_flight_agreement, power_w_from_raw, raw_frames, read_columns,  # noqa: E402
                                       read_header)

HEADER = ("flight;seq;uid;timestamp;flight_logic_state;wind_speed;wind_angle;battery_voltage;battery_current;position_x;"
          "position_y;position_z;altitude;orientation_x;orientation_y;orientation_z;orientation_w;velocity_x;velocity_y;"
          "velocity_z;angular_x;angular_y;angular_z;linear_acceleration_x;linear_acceleration_y;linear_acceleration_z;"
          "payload;yaw;flight;IDLE_HOVER;ASCEND;TURN;HMSL;DESCEND")


def _row(flight, seq, ts, mv, ma, vx):
    vals = dict(flight=flight, seq=seq, uid=1, timestamp=ts, flight_logic_state="X", wind_speed=1.5, wind_angle=10,
                battery_voltage=mv, battery_current=ma, position_x=33.4, position_y=35.1, position_z=10.0, altitude=200,
                orientation_x=0, orientation_y=0, orientation_z=0, orientation_w=1, velocity_x=vx, velocity_y=0,
                velocity_z=0, angular_x=0, angular_y=0, angular_z=0, linear_acceleration_x=0, linear_acceleration_y=0,
                linear_acceleration_z=9.8, payload=0.47, yaw=0, IDLE_HOVER=0, ASCEND=0, TURN=0, HMSL=1, DESCEND=0)
    cols = HEADER.split(";")
    out, seen = [], set()
    for c in cols:
        out.append(str(flight) if c == "flight" else str(vals[c]))
        seen.add(c)
    return ";".join(out)


class IndependentReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "k.csv"
        rows = [_row(1, 2, 100, 50000, 20000, 3.0), _row(1, 1, 100, 51000, 10000, 2.0), _row(2, 1, 200, 45000, 15000, 4.0)]
        self.path.write_bytes(b"\xef\xbb\xbf" + (HEADER + "\n" + "\n".join(rows) + "\n").encode("utf-8"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_header_bom_and_duplicates(self):
        h = read_header(self.path)
        self.assertTrue(h["bom"])
        self.assertEqual(h["columns"][0], "flight")
        self.assertEqual(h["duplicate_names"], ["flight"])

    def test_documented_example_power(self):
        # 51,515 mV and 825 mA (first row of the 2023 export) -> 51.515 V x 0.825 A = 42.499875 W
        self.assertAlmostEqual(float(power_w_from_raw(51515, 825)), 42.499875, places=9)
        np.testing.assert_allclose(power_w_from_raw([50000, 45000], [20000, 15000]), [1000.0, 675.0])

    def test_read_by_position_and_flight_agreement(self):
        df = read_columns(self.path, ["flight", "seq", "battery_voltage"])
        self.assertEqual(list(df.columns), ["flight", "seq", "battery_voltage"])
        self.assertEqual(df.battery_voltage.tolist(), [50000, 51000, 45000])
        agr = duplicate_flight_agreement(self.path)
        self.assertTrue(agr["agree"])

    def test_raw_frames_convert_units_and_sort(self):
        fr = raw_frames(self.path)
        self.assertEqual(sorted(fr), [1, 2])
        self.assertEqual(fr[1].seq.tolist(), [1, 2])
        self.assertAlmostEqual(fr[1].battery_voltage.iloc[0], 51.0)
        self.assertAlmostEqual(fr[1].battery_current.iloc[0], 10.0)


class ClusterBootstrapTests(unittest.TestCase):
    def test_constant_difference_and_cluster_count(self):
        import pandas as pd
        from energycast_v6.independent import cluster_paired_bootstrap
        a = pd.Series([1.0, 2.0, 3.0, 4.0], index=[1, 2, 3, 4])
        b = a + 1.0
        r = cluster_paired_bootstrap(a, b, {1: 0, 2: 0, 3: 1, 4: 2}, 500, 0)
        self.assertEqual(r["clusters"], 3)
        self.assertAlmostEqual(r["ci95_low"], -1.0)
        self.assertAlmostEqual(r["ci95_high"], -1.0)
        self.assertAlmostEqual(r["ratio"], 2.5 / 3.5)

    def test_clusters_move_together(self):
        import pandas as pd
        from energycast_v6.independent import cluster_paired_bootstrap
        # one cluster of two flights with difference -2 and one single-flight cluster with +2
        a = pd.Series([0.0, 0.0, 4.0], index=["x", "y", "z"])
        b = pd.Series([2.0, 2.0, 2.0], index=["x", "y", "z"])
        r = cluster_paired_bootstrap(a, b, {"x": "c1", "y": "c1", "z": "c2"}, 2000, 1)
        self.assertAlmostEqual(r["mean_diff"], -2 / 3)
        self.assertLessEqual(r["ci95_low"], -2.0 + 1e-9)    # both draws of c1 -> -2
        self.assertGreaterEqual(r["ci95_high"], 2.0 - 1e-9)  # both draws of c2 -> +2


if __name__ == "__main__":
    unittest.main()
