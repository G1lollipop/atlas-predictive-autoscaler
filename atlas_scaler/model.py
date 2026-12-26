"""Direct three-step ridge forecast from completed one-minute arrival bins."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


HORIZON = 3
LOOKBACK = 65
LIMITS = {"cpu": (2, 20), "gpu": (1, 8)}


def features(history, minute):
    # history[-1] is the last completed bin. All slices end before 'minute'.
    if len(history) < LOOKBACK:
        raise ValueError(f"need at least {LOOKBACK} completed minutes")
    h = np.asarray(history[-LOOKBACK:], dtype=float)
    angle = 2 * np.pi * (minute % 1440) / 1440
    return [*h[-5:], h[-5:].mean(), h[-15:].mean(), h[-30:].mean(),
            *h[-60:-57], h[-65:-55].mean(), np.sin(angle), np.cos(angle)]


@dataclass
class Forecaster:
    lookback = LOOKBACK
    pool: str
    trained_until: int  # exclusive, Unix minutes
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    intercept: np.ndarray

    @classmethod
    def fit(cls, arrivals, start, pool):
        if len(arrivals) < LOOKBACK + HORIZON + 60:
            raise ValueError("need at least 128 completed minutes to train")
        origins = range(LOOKBACK, len(arrivals) - HORIZON + 1)
        x = np.array([features(arrivals[i-LOOKBACK:i], start+i) for i in origins])
        y = np.array([arrivals[i:i+HORIZON] for i in origins])
        center, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale < 1e-8] = 1
        z = (x - center) / scale
        bias = y.mean(axis=0)
        weights = np.linalg.solve(z.T @ z + 10 * np.eye(z.shape[1]), z.T @ (y-bias))
        return cls(pool, start + len(arrivals), center, scale, weights, bias)

    def predict(self, history, minute):
        if minute < self.trained_until:
            raise ValueError("prediction overlaps model training period")
        x = features(history, minute)
        return np.maximum(0, ((x-self.center)/self.scale) @ self.weights + self.intercept)

    def save(self, path):
        data = dict(version=1, pool=self.pool, trained_until=self.trained_until)
        for key in ("center", "scale", "weights", "intercept"):
            data[key] = getattr(self, key).tolist()
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.pop("version") != 1 or data["pool"] not in LIMITS:
            raise ValueError("unsupported Atlas model")
        for key in ("center", "scale", "weights", "intercept"):
            data[key] = np.asarray(data[key], dtype=float)
            if not np.isfinite(data[key]).all():
                raise ValueError("invalid model coefficients")
        if (data["center"].shape != (14,) or data["scale"].shape != (14,)
                or data["weights"].shape != (14, HORIZON)
                or data["intercept"].shape != (HORIZON,) or np.any(data["scale"] <= 0)):
            raise ValueError("invalid model dimensions or scale")
        return cls(**data)
