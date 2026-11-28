from math import ceil, isfinite

from .model import HORIZON, LIMITS


def target(pool, backlog, forecast=None, capacity=None):
    low, high = LIMITS[pool]
    if not isfinite(backlog) or backlog < 0:
        raise ValueError("invalid queue depth")
    if forecast is None:
        desired = ceil(backlog / 8)  # Atlas KEDA AverageValue threshold
    else:
        if not capacity or not isfinite(capacity) or capacity <= 0:
            raise ValueError("capacity must be positive jobs per ready worker-minute")
        if len(forecast) != HORIZON or any(not isfinite(v) or v < 0 for v in forecast):
            raise ValueError("invalid demand forecast")
        # Size for the busiest forecast minute and clear existing debt in HORIZON minutes.
        desired = ceil((max(forecast) + backlog / HORIZON) / capacity)
    return min(high, max(low, desired))
