"""Five-minute forecasts for rolling replay and Atlas worker recommendations."""
import hashlib
import json
from importlib.metadata import version
from math import ceil
from pathlib import Path

import numpy as np

from .model import LIMITS
from .replay import read_trace, replay


HORIZON = 5
LOOKBACK = 60
MA_WINDOW = 15
TRAIN_STEPS = 200
SEED = 7


class NHITSForecaster:
    lookback = LOOKBACK

    def __init__(self, engine, pool, trained_until):
        self.engine = engine
        self.pool = pool
        self.trained_until = trained_until

    @classmethod
    def fit(cls, arrivals, start, pool):
        import pandas as pd
        import torch
        from neuralforecast import NeuralForecast
        from neuralforecast.models import NHITS

        torch.set_num_threads(2)
        model = NHITS(h=HORIZON, input_size=LOOKBACK, max_steps=TRAIN_STEPS,
                      mlp_units=[[64, 64]] * 3, n_pool_kernel_size=[4, 2, 1],
                      n_freq_downsample=[4, 2, 1], windows_batch_size=128,
                      scaler_type="standard", random_seed=SEED, accelerator="cpu",
                      devices=1, deterministic=True, logger=False,
                      enable_progress_bar=False, enable_model_summary=False)
        frame = pd.DataFrame({"unique_id": 0, "ds": np.arange(start, start + len(arrivals)),
                              "y": np.asarray(arrivals, dtype=np.float32)})
        engine = NeuralForecast(models=[model], freq=1)
        engine.fit(df=frame, val_size=0)
        return cls(engine, pool, start + len(frame))

    def predict_windows(self, windows, first_minute):
        """Each row contains only its origin's completed minutes; IDs batch independent rows."""
        import pandas as pd

        if first_minute < self.trained_until:
            raise ValueError("prediction overlaps model training period")
        if windows.ndim != 2 or windows.shape[1] != LOOKBACK:
            raise ValueError(f"expected {LOOKBACK} completed minutes per origin")
        origins = np.arange(first_minute, first_minute + len(windows))
        ids = np.arange(len(windows))
        frame = pd.DataFrame({"unique_id": np.repeat(ids, LOOKBACK),
                              "ds": (origins[:, None] + np.arange(-LOOKBACK, 0)).ravel(),
                              "y": windows.astype(np.float32).ravel()})
        pred = self.engine.predict(df=frame).sort_values(["unique_id", "ds"])
        if (not np.array_equal(pred.unique_id, np.repeat(ids, HORIZON))
                or not np.array_equal(pred.ds, (origins[:, None] + np.arange(HORIZON)).ravel())):
            raise ValueError("NHITS returned misaligned forecast origins or horizons")
        values = pred["NHITS"].to_numpy().reshape(-1, HORIZON)
        if not np.isfinite(values).all():
            raise ValueError("non-finite NHITS prediction")
        return np.maximum(values, 0)

    def predict(self, history, minute):
        """Single-window CPU inference for the minute-by-minute Atlas control loop."""
        import torch

        if minute < self.trained_until:
            raise ValueError("prediction overlaps model training period")
        values = np.asarray(history[-LOOKBACK:], dtype=np.float32)
        if values.shape != (LOOKBACK,) or not np.isfinite(values).all():
            raise ValueError(f"expected {LOOKBACK} finite completed minutes")
        # Use the fitted Nixtla scaler and network directly for this univariate
        # point model. Keep normalization statistics local to the request.
        model = self.engine.models[0].eval()
        scaler = model.scaler
        with torch.inference_mode():
            x = torch.from_numpy(values.copy()).reshape(1, LOOKBACK, 1)
            mask = torch.ones_like(x)
            center, scale = scaler.compute_statistics(x=x, mask=mask, dim=1, eps=scaler.eps)
            normalized = scaler.scaler(x, center, scale)
            output = model({"insample_y": normalized, "insample_mask": mask,
                            "futr_exog": None, "hist_exog": None, "stat_exog": None})
            forecast = scaler.inverse_transform(output, x_shift=center, x_scale=scale)
            pred = forecast.clamp_min(0).reshape(HORIZON).numpy()
        if not np.isfinite(pred).all():
            raise ValueError("non-finite NHITS prediction")
        return pred

    def save(self, path):
        self.engine.save(str(path), save_dataset=False)
        metadata = {"version": 1, "pool": self.pool, "trained_until": self.trained_until}
        (Path(path) / "atlas.json").write_text(json.dumps(metadata), encoding="utf-8")

    @classmethod
    def load(cls, path):
        from neuralforecast import NeuralForecast

        data = json.loads((Path(path) / "atlas.json").read_text(encoding="utf-8"))
        if data["version"] != 1 or data["pool"] not in LIMITS:
            raise ValueError("unsupported Atlas NHITS artifact")
        return cls(NeuralForecast.load(str(path)), data["pool"], data["trained_until"])


def rolling_history(series, split):
    # The window for the last decision ends at the penultimate observation.
    return np.lib.stride_tricks.sliding_window_view(series[split-LOOKBACK:-1], LOOKBACK)


def moving_average(history):
    return np.repeat(history[:, -MA_WINDOW:].mean(axis=1)[:, None], HORIZON, axis=1)


def benchmark(trace, pool, holdout, capacity, budget, delay, model_dir=None, baselines_only=False):
    start, data = read_trace(trace)
    series = np.asarray(data[pool], dtype=np.int64)
    split = len(series) - holdout
    if split < LOOKBACK + HORIZON or holdout < HORIZON:
        raise ValueError("need at least 65 training and 5 held-out minutes")
    train, test = series[:split], series[split:]
    if capacity is None:
        capacity = max(1, ceil(float(train.mean()) / 3))
    history = rolling_history(series, split)
    moving = moving_average(history)
    predictions = {"reactive": None, "moving_average": moving}
    packages = {"numpy": version("numpy")}
    if not baselines_only:
        model = NHITSForecaster.fit(train, start, pool)
        predictions["nhits"] = model.predict_windows(history, start + split)
        packages.update({name: version(name) for name in ("neuralforecast", "torch", "pandas",
                                                           "pytorch-lightning")})
        if model_dir is not None:
            model.save(model_dir)
            loaded = NHITSForecaster.load(model_dir)
            np.testing.assert_allclose(loaded.predict(train, start + split), predictions["nhits"][0],
                                       rtol=1e-4, atol=1e-4)
    actual = np.lib.stride_tricks.sliding_window_view(test, HORIZON)
    scores = {k: float(np.abs(p[:len(actual)] - actual).mean())
              for k, p in predictions.items() if p is not None}
    arrivals = test.tolist()
    results = {regime: {k: replay(arrivals, p, pool, capacity, delay, allowance)
                        for k, p in predictions.items()}
               for regime, allowance in (("equal_spend", budget), ("unconstrained", None))}
    return {"trace_sha256": hashlib.sha256(Path(trace).read_bytes()).hexdigest(),
            "pool": pool, "train_start_minute": start, "train_minutes": split,
            "test_start_minute": start + split, "test_minutes": holdout, "jobs": sum(arrivals),
            "capacity": capacity, "startup_minutes": delay, "hourly_budget": budget,
            "horizon": HORIZON, "moving_average_window": MA_WINDOW, "forecast_mae": scores,
            "packages": packages, **results}
