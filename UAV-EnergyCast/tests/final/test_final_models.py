"""Unit tests for the final-phase anchored forecasters (run: python -m unittest tests.final.test_final_models)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from energycast_final.models import AnchoredForecaster, anchor_features, build  # noqa: E402
from energycast_v5.models import V5Forecaster  # noqa: E402

CH = ("power_w", "hspeed_mps", "haccel_mps2", "vspeed_up_mps", "accel_norm_mps2")
FLOOR = np.array([1., .05, .05, .05, .05], np.float32)


def window(n=16, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 30, 5)).astype(np.float32)
    x[:, :, 0] = 200 + 30 * x[:, :, 0]
    x[:, :, 1] = np.abs(5 + 2 * x[:, :, 1])
    return x


class TestAnchored(unittest.TestCase):
    def test_local_ma30_equals_historical_forecaster(self):
        """RES-local with a 30-s anchor is the historical V5 StandardTCN: same initial weights, same outputs."""
        for targets in (("power_w",), ("hspeed_mps",)):
            torch.manual_seed(42)
            old = V5Forecaster("StandardTCN", CH, targets, FLOOR, width=24)
            torch.manual_seed(42)
            new = AnchoredForecaster(CH, targets, FLOOR, scale_mode="local", width=24)
            so, sn = old.state_dict(), new.state_dict()
            self.assertEqual(list(so), list(sn))
            for k in so:
                self.assertTrue(torch.equal(so[k], sn[k]), k)
            with torch.no_grad():   # perturb the heads so the comparison is not trivially the anchor
                for m in (old, new):
                    torch.manual_seed(1)
                    for p in m.heads.parameters():
                        p.add_(torch.randn_like(p))
            old.eval(), new.eval()
            x = window()
            aux = anchor_features(x, CH, targets, {targets[0]: 30}, FLOOR)
            with torch.no_grad():
                a = old(torch.from_numpy(x))[targets[0]]
                b = new(torch.from_numpy(x), torch.from_numpy(aux))[targets[0]]
            self.assertLess(float((a - b).abs().max()), 1e-4)

    def test_anchor_features_use_prefix_only(self):
        x = window()
        aux = anchor_features(x, CH, ("power_w", "hspeed_mps"), {"power_w": 20, "hspeed_mps": 10}, FLOOR)
        np.testing.assert_allclose(aux[:, 0], x[:, -20:, 0].mean(1), rtol=1e-5)
        np.testing.assert_allclose(aux[:, 2], x[:, -10:, 1].mean(1), rtol=1e-5)
        np.testing.assert_allclose(aux[:, 1], np.maximum(x[:, :, 0].std(1), 1.), rtol=1e-5)
        y = x.copy()
        y[:, :10] += 1000.          # history older than the 20-s anchor changes the scale only
        aux2 = anchor_features(y, CH, ("power_w",), {"power_w": 20}, FLOOR)
        np.testing.assert_allclose(aux2[:, 0], aux[:, 0], rtol=1e-6)
        with self.assertRaises(ValueError):
            anchor_features(x, CH, ("power_w",), {"power_w": 31}, FLOOR)

    def test_zero_correction_returns_anchor(self):
        x = window()
        for mode in ("local", "fixed"):
            m = AnchoredForecaster(CH, ("power_w",), FLOOR, scale_mode=mode, fixed_scale={"power_w": 40.})
            with torch.no_grad():
                for p in m.heads.parameters():
                    p.zero_()
            aux = anchor_features(x, CH, ("power_w",), {"power_w": 10}, FLOOR)
            out = m(torch.from_numpy(x), torch.from_numpy(aux))["power_w"].detach().numpy()
            np.testing.assert_allclose(out, np.repeat(aux[:, :1], 60, 1), rtol=1e-3)

    def test_global_mode_ignores_aux_and_builds_from_options(self):
        g = dict(channel_mean=[200., 5., 0., 0., 10.], channel_std=[30., 2., 1., 1., 1.],
                 target_mean={"power_w": 210.}, target_std={"power_w": 35.})
        opts = dict(kind="Anchored", channels=list(CH), targets=["power_w"], width=24, scale_mode="global", global_stats=g)
        m = build(opts, FLOOR)
        with torch.no_grad():
            for p in m.heads.parameters():
                p.zero_()
        out = m(torch.from_numpy(window()))["power_w"].detach().numpy()
        np.testing.assert_allclose(out, 210., rtol=1e-3)
        self.assertEqual(type(build(dict(kind="V5Forecaster", channels=list(CH), targets=["power_w"], width=24), FLOOR)).__name__,
                         "V5Forecaster")

    def test_training_loop_uses_final_builder(self):
        from energycast_final import training
        import energycast_v6.training as v6t
        self.assertIs(v6t.build, build)
        self.assertIs(training.fit, v6t.fit)


if __name__ == "__main__":
    unittest.main()
