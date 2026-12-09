"""Checkpoint-backed inference on an observed grid prefix only."""
from pathlib import Path
import numpy as np
import torch
from .data import FEATURES
from .models import EnergyCast


class Predictor:
    def __init__(self, path: Path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        if tuple(checkpoint["features"]) != FEATURES or config["sample_interval_s"] != 1.:
            raise ValueError("Checkpoint does not match the feature/grid contract")
        self.config, self.checkpoint = config, checkpoint
        self.mean = np.array(checkpoint["scaler_mean"])
        self.scale = np.array(checkpoint["scaler_scale"])
        self.power_scale = checkpoint["power_scale_w"]
        self.model = EnergyCast(features=len(FEATURES), horizon=max(config["horizons_s"]), variant=checkpoint["variant"],
                                channels=config["channels"], dilations=config["dilations"],
                                kernel=config["kernel_size"], dropout=config["dropout"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def predict(self, observed_prefix):
        length = self.config["lookback_s"]
        if len(observed_prefix) < length:
            raise ValueError("Waiting for sufficient history")
        history = observed_prefix.iloc[-length:]
        if not np.allclose(np.diff(history.time_s), 1.):
            raise ValueError("History is not a consecutive one-second grid")
        values = history[list(FEATURES)].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError("Insufficient data: missing or stale telemetry in history")
        x = torch.tensor((values-self.mean)/self.scale, dtype=torch.float32)[None]
        last = torch.tensor([values[-1, 0]], dtype=torch.float32)
        with torch.inference_mode():
            power, energy = self.model(x, last, self.power_scale)
        origin = float(history.time_s.iloc[-1])
        return dict(origin_s=origin, forecast_time_s=(origin+np.arange(1, self.model.horizon+1)).tolist(),
                    power_w=power[0].tolist() if power is not None else None,
                    energy_wh=energy[0].tolist(), source_mode="telemetry_replay",
                    experiment_id=self.checkpoint["experiment_id"], variant=self.checkpoint["variant"],
                    seed=self.checkpoint["seed"])
