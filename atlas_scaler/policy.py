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
        horizon = len(forecast)
        if horizon not in (HORIZON, 5) or any(not isfinite(v) or v < 0 for v in forecast):
            raise ValueError("invalid demand forecast")
        # Spread existing debt over the same number of minutes as the forecast.
        desired = ceil((max(forecast) + backlog / horizon) / capacity)
    return min(high, max(low, desired))
