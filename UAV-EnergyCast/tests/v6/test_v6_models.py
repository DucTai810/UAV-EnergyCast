"""V6 model, regime-feature and training-loop tests (Master Prompt V6 section 28: causal preprocessing, future
mutation invariance, cross-task gate correctness, zero-speed behaviour, hovering, historical regression)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from energycast_v5.models import V5Forecaster  # noqa: E402
from energycast_v5.motion_data import CHANNELS, task_windows  # noqa: E402
from energycast_v5.training import fit_neural  # noqa: E402
from energycast_v6.models import DualEncoderForecaster, RegimeConditionedForecaster, parameter_count  # noqa: E402
from energycast_v6.regimes import FEATURES, descriptors, feature_matrix, regime_labels, standardised, feature_stats  # noqa: E402
from energycast_v6.training import fit, load, predict, regime_balanced_weights  # noqa: E402

FULL = CHANNELS
FLOOR = np.array([1.0, .05, .05, .05, .05])


def frame(n=200, seed=0, hover_until=40):
    rng = np.random.default_rng(seed)
    v = np.clip(np.r_[np.zeros(hover_until), np.linspace(0, 6, n - hover_until)] + rng.normal(0, .1, n), 0, None)
    p = 200 + 10 * v + rng.normal(0, 3, n)
    return pd.DataFrame(dict(time_s=np.arange(n, dtype=float), power_w=p, hspeed_mps=v, haccel_mps2=np.r_[np.nan, np.diff(v)],
                             vspeed_up_mps=rng.normal(0, .2, n), accel_norm_mps2=9.81 + rng.normal(0, .1, n),
                             speed3d_mps=v))


def test_future_mutation_invariance_of_windows_and_regimes():
    f = frame()
    w = task_windows({"a": f})
    t = int(w.origin_s[3])
    g = f.copy()
    g.loc[t + 1:, ["power_w", "hspeed_mps", "vspeed_up_mps", "accel_norm_mps2"]] *= 3.0
    g["haccel_mps2"] = np.r_[np.nan, np.diff(g.hspeed_mps)]
    w2 = task_windows({"a": g})
    k = int(np.where(w2.origin_s == t)[0][0])
    assert np.array_equal(w.x[3], w2.x[k])                       # inputs are unchanged by future values
    assert np.array_equal(regime_labels(w.x[3:4]), regime_labels(w2.x[k:k + 1]))
    assert np.allclose(feature_matrix(w.x[3:4]), feature_matrix(w2.x[k:k + 1]))
    assert not np.array_equal(w.speed[3], w2.speed[k])           # targets do change (sanity)


def test_input_window_alignment_and_issuance_time():
    f = frame()
    w = task_windows({"a": f})
    t = int(w.origin_s[0])
    assert np.allclose(w.x[0][:, CHANNELS.index("hspeed_mps")], f.hspeed_mps.to_numpy()[t - 29:t + 1])
    assert np.allclose(w.speed[0], f.hspeed_mps.to_numpy()[t + 1:t + 61])   # forecast issued at t covers t+1..t+60


def test_regime_descriptors_and_labels():
    x = np.zeros((3, 30, 5), np.float32)
    x[:, :, 0] = 200
    x[1, :, 1] = np.linspace(0.6, 8, 30)     # accelerating: +1.28 m/s over the last 5 s
    x[2, :, 1] = 4
    x[2, -5:, 3] = 2.0                       # vertical
    d = descriptors(x)
    assert d["v_now"][0] == 0 and d["low_speed_frac30"][0] == 1
    assert list(regime_labels(x)) == ["low_speed", "accelerating", "vertical"]
    assert feature_matrix(x).shape == (3, len(FEATURES))
    st = feature_stats(x)
    z = standardised(x * np.array([1, 10, 1, 1, 1], np.float32), st)
    assert np.abs(z).max() <= 5.0 + 1e-6     # clipped


def _dual(fusion, **kw):
    torch.manual_seed(0)
    return DualEncoderForecaster(FULL, FLOOR, width=8, fusion=fusion, **kw)


def test_gate_extremes_reduce_to_none_and_fixed_fusion():
    x = torch.randn(4, 30, 5).abs() * 3
    r = torch.randn(4, 10)
    gated = _dual("gated", regime_dim=10)
    none, fixed = _dual("none"), _dual("fixed")
    for other in (none, fixed):
        sd = {k: v for k, v in gated.state_dict().items() if k in other.state_dict()}
        other.load_state_dict(sd, strict=True)
    gated.eval(), none.eval(), fixed.eval()
    with torch.no_grad():
        for g in (gated.G_P, gated.G_v):
            g.weight.zero_()
            g.bias.fill_(-60.0)               # gates closed
        closed = gated(x, r)
        ref = none(x)
        for g in (gated.G_P, gated.G_v):
            g.bias.fill_(60.0)                # gates open
        opened = gated(x, r)
        ref_f = fixed(x)
    for t in ("power_w", "hspeed_mps"):
        assert torch.allclose(closed[t], ref[t], atol=1e-5)
        assert torch.allclose(opened[t], ref_f[t], atol=1e-5)


def test_gates_depend_on_regime_only_through_gate_layers():
    m = _dual("gated", regime_dim=10).eval()
    x = torch.randn(2, 30, 5).abs()
    with torch.no_grad():
        a = m(x, torch.zeros(2, 10))
        b = m(x, torch.ones(2, 10))
    assert not torch.allclose(a["hspeed_mps"], b["hspeed_mps"])   # regime changes the gated exchange
    try:
        m(x)                                                        # regime input is required when regime_dim > 0
    except ValueError:
        pass
    else:
        raise AssertionError("missing regime input accepted")


def test_partial_sharing_uses_shared_stem_for_both_tasks():
    m = _dual("none", shared_blocks=2)
    out = m(torch.randn(3, 30, 5).abs())
    loss = out["power_w"].sum()
    loss.backward()
    assert m.stem[0].weight.grad is not None and m.enc_v[0].stack[0].conv.parametrizations.weight.original0.grad is None


def test_zero_speed_and_hover_outputs_nonnegative():
    for m in (_dual("gated", regime_dim=10), RegimeConditionedForecaster(FULL, "hspeed_mps", FLOOR, width=8, regime_dim=10)):
        x = torch.zeros(5, 30, 5)
        x[:, :, 0] = 200.0                 # hovering: power on, zero horizontal speed
        out = m.eval()(x, torch.zeros(5, 10))
        assert (out["hspeed_mps"] >= 0).all() and out["hspeed_mps"].max() < 0.05   # stays near zero, never negative


def test_dual_encoder_without_fusion_matches_independent_parameter_count():
    assert parameter_count(DualEncoderForecaster(FULL, FLOOR, width=24, fusion="none")) == \
        2 * parameter_count(V5Forecaster("StandardTCN", FULL, ("power_w",), FLOOR, width=24))


def _toy_data(n=600, seed=1):
    rng = np.random.default_rng(seed)
    x = np.abs(rng.normal(3, 1, (n, 30, 5))).astype(np.float32)
    x[:, :, 0] *= 60
    y = {"power_w": np.abs(rng.normal(200, 20, (n, 60))).astype(np.float32),
         "hspeed_mps": np.abs(rng.normal(3, 1, (n, 60))).astype(np.float32)}
    fl = np.repeat(np.arange(n // 30), 30).astype(str)
    return x, y, fl


def _cfg():
    return dict(horizons_s=[1, 5, 10, 30, 60], batch_size=64, max_optimizer_updates=160, minimum_optimizer_updates=80,
                validate_every_updates=80, early_stopping_patience_checks=6, lr_patience_checks=3,
                minimum_learning_rate=1e-5, gradient_clip=5.0, channels=8, dropout=.1,
                positive_output_temperature_fraction=.02)


def _stats():
    return dict(floor=FLOOR.tolist(), point_scale={"power_w": 20.0, "hspeed_mps": 1.0},
                cum_scale={"power_w": [.01, .03, .06, .2, .4], "hspeed_mps": [1, 4, 8, 25, 50]})


def _reproduce(tmp_path, targets):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, fl = _toy_data()
    tr = dict(x=x[:450], y={t: y[t][:450] for t in targets}, flight_id=fl[:450])
    va = dict(x=x[450:], y={t: y[t][450:] for t in targets}, flight_id=fl[450:])
    pw, iw, sel = {t: 1 for t in targets}, {t: 1 for t in targets}, {t: 1 / len(targets) for t in targets}
    r5 = fit_neural("v5", tmp_path / "a", "StandardTCN", FULL, targets, _stats(), tr, va, _cfg(), 42, 1e-3, pw, iw, sel, width=8)
    r6 = fit("v6", tmp_path / "b", dict(kind="V5Forecaster", channels=list(FULL), targets=list(targets), width=8), _stats(),
             tr, va, _cfg(), 42, 1e-3, pw, iw, sel)
    a = torch.load(tmp_path / "a" / "v5.pt", weights_only=False)["state_dict"]
    b = torch.load(tmp_path / "b" / "v6.pt", weights_only=False)["state_dict"]
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert r5["source_validation_score"] == r6["source_validation_score"]
    m = load(r6)
    p = predict(m, va["x"])
    assert set(p) == set(targets)


def _acem(tmp_path):
    torch.set_num_threads(1)
    x, y, fl = _toy_data()
    r = np.random.default_rng(0).normal(0, 1, (len(x), 10)).astype(np.float32)
    tr = dict(x=x[:450], y={t: y[t][:450] for t in y}, flight_id=fl[:450], r=r[:450])
    va = dict(x=x[450:], y={t: y[t][450:] for t in y}, flight_id=fl[450:], r=r[450:])
    opts = dict(kind="DualEncoder", channels=list(FULL), targets=["power_w", "hspeed_mps"], width=8, fusion="gated",
                regime_dim=10, shared_blocks=0)
    w = regime_balanced_weights(np.array(["a"] * 400 + ["b"] * 50))
    rec = fit("acem", tmp_path, opts, _stats(), tr, va, _cfg(), 42, 1e-3, {"power_w": 1, "hspeed_mps": 1},
              {"power_w": 1, "hspeed_mps": 1}, {"power_w": .5, "hspeed_mps": .5}, sample_weights=w)
    log = pd.read_csv(tmp_path / "acem_training.csv")
    assert {"gate_P_mean", "gate_v_mean", "grad_cosine", "grad_norm_ratio"} <= set(log.columns)
    assert ((log.gate_P_mean > 0) & (log.gate_P_mean < 1)).all()
    again = fit("acem", tmp_path, opts, _stats(), tr, va, _cfg(), 42, 1e-3, {"power_w": 1, "hspeed_mps": 1},
                {"power_w": 1, "hspeed_mps": 1}, {"power_w": .5, "hspeed_mps": .5}, sample_weights=w)
    assert again == rec                                            # resume returns the stored record
    p = predict(load(rec), va["x"], va["r"], with_gates=True)
    assert p["_gates"].shape == (len(va["x"]), 2)


def test_regime_balanced_weights():
    w = regime_balanced_weights(np.array(["a"] * 90 + ["b"] * 10))
    assert np.isclose(w.sum(), 1)
    assert np.isclose(w[-1] / w[0], 3.0)                           # sqrt(0.9 / 0.1)


def test_v6_loop_reproduces_v5_fit_neural_exactly():
    for targets in (("hspeed_mps",), ("power_w", "hspeed_mps")):
        with tempfile.TemporaryDirectory() as d:
            _reproduce(Path(d), targets)


def test_acem_fit_logs_gates_and_gradients():
    with tempfile.TemporaryDirectory() as d:
        _acem(Path(d))


class V6ModelTests(unittest.TestCase):
    pass


for _name, _fn in list(globals().items()):
    if _name.startswith("test_") and callable(_fn):
        setattr(V6ModelTests, _name, staticmethod(_fn))
del _name, _fn   # the loop variable would otherwise keep a second module-level name for the TestCase class

if __name__ == "__main__":
    unittest.main()
