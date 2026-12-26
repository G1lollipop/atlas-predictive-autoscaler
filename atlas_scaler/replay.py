"""Paired, causal minute-level replay. New pods are billed while starting."""
import csv
from pathlib import Path

import numpy as np

from .model import Forecaster, HORIZON, LIMITS, LOOKBACK
from .policy import target


def read_trace(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"minute", "cpu", "gpu"}.issubset(rows[0]):
        raise ValueError("expected CSV columns minute,cpu,gpu")
    start = int(rows[0]["minute"])
    data = {pool: [] for pool in LIMITS}
    for i, row in enumerate(rows):
        if int(row["minute"]) != start+i:
            raise ValueError("minutes must be consecutive with explicit zero bins")
        for pool in data:
            n = int(row[pool])
            if n < 0:
                raise ValueError("negative arrivals")
            data[pool].append(n)
    return start, data


def synthetic(profile, seed, minutes=4*1440):
    rng = np.random.default_rng(seed)
    t = np.arange(minutes)
    if profile == "periodic":
        # Scheduled hourly batches plus daily variation and counting noise.
        phase = t % 60
        spike = 65 * np.exp(-((phase-24)/6)**2)
        rate = 14 + 4*np.cos(2*np.pi*t/1440) + spike
    elif profile == "surprise":
        rate = np.full(minutes, 14.)
        for i in range(minutes):
            if rng.random() < 1/75:
                rate[i:i+int(rng.integers(2, 12))] += rng.uniform(35, 90)
    else:
        raise ValueError("unknown synthetic profile")
    return 0, {"cpu": rng.poisson(rate).tolist(), "gpu": rng.poisson(rate/4).tolist()}


def forecasts(train, test, start, pool):
    model = Forecaster.fit(train, start, pool)
    series = train + test
    preds = np.array([model.predict(series[i-LOOKBACK:i], start+i)
                      for i in range(len(train), len(series))])
    actual = np.lib.stride_tricks.sliding_window_view(test, HORIZON)
    previous = np.array(series[len(train)-1:len(series)-HORIZON])[:, None]
    scores = {"ridge_mae": round(float(np.abs(preds[:len(actual)]-actual).mean()), 3),
              "persistence_mae": round(float(np.abs(previous-actual).mean()), 3)}
    return preds, scores


def replay(arrivals, forecasts_by_minute, pool, capacity, delay, hourly_budget, *,
           burst_credit=None, steady=False):
    low, high = LIMITS[pool]
    if capacity <= 0 or int(capacity) != capacity or delay < 0:
        raise ValueError("replay requires whole positive capacity and nonnegative delay")
    if hourly_budget is not None and not 60*low <= hourly_budget <= 60*high:
        raise ValueError(f"hourly budget must be between {60*low} and {60*high}")
    if (steady or burst_credit is not None) and hourly_budget is None:
        raise ValueError("steady and paced replays need an hourly budget")
    if burst_credit is not None and (burst_credit < 0 or int(burst_credit) != burst_credit):
        raise ValueError("burst credit must be a nonnegative whole number of worker-minutes")
    # Each entry is the first minute that provisioned pod can serve.
    pods = [0]*low
    backlog = 0
    points = []
    deferred_spend_minutes = 0
    for i, incoming in enumerate(arrivals):
        if i % 60 == 0:
            block = min(60, len(arrivals)-i)
            allowance = hourly_budget*block//60 if hourly_budget is not None else None
            remaining = allowance
        prediction = None if forecasts_by_minute is None else forecasts_by_minute[i]
        desired = target(pool, backlog, prediction, capacity)
        if remaining is not None:
            elapsed = i % 60 + 1
            left = block - elapsed
            if steady:
                base, extra = divmod(allowance, block)
                desired = base + int(elapsed <= extra)
            # Reserve credits for remaining minimum replicas and ensure the exact
            # block allowance can still be spent without exceeding maximum replicas.
            floor = max(low, remaining-left*high)
            ceiling = min(high, remaining-left*low)
            if burst_credit is not None:
                # Limit how far ahead of proportional spend this policy may go.
                spent = allowance - remaining
                paced_limit = allowance * elapsed // block + burst_credit - spent
                ceiling = min(ceiling, max(low, paced_limit))
            deferred_spend_minutes += desired < floor
            desired = min(ceiling, max(floor, desired))
            remaining -= desired
        if desired > len(pods):
            pods.extend([i+delay]*(desired-len(pods)))
        else:
            del pods[desired:]  # retire newest (including warming) first
        ready = sum(t <= i for t in pods)
        served = min(backlog + incoming, ready*capacity)
        backlog += incoming-served
        points.append((desired, ready, backlog, served))
    a = np.array(points)
    return {"worker_minutes": int(a[:, 0].sum()), "ready_minutes": int(a[:, 1].sum()),
            "queue_job_minutes": int(a[:, 2].sum()), "p95_backlog": int(np.percentile(a[:, 2],95,method="higher")),
            "peak_backlog": int(a[:, 2].max()), "final_backlog": backlog,
            "completed": int(a[:, 3].sum()), "quota_forced_up_minutes": int(deferred_spend_minutes)}


def evaluate(start, data, pool, holdout, capacity, delay, budget):
    if holdout < HORIZON or holdout >= len(data[pool]):
        raise ValueError("holdout needs at least three minutes and a preceding training segment")
    train, test = data[pool][:-holdout], data[pool][-holdout:]
    preds, scores = forecasts(train, test, start, pool)
    last_observed = np.repeat(np.asarray([train[-1], *test[:-1]])[:, None], HORIZON, axis=1)
    rows = {}
    for regime, allowance in [("equal_spend", budget), ("unconstrained", None)]:
        rows[regime] = {name: replay(test, p, pool, capacity, delay, allowance)
                        for name, p in [("reactive", None), ("persistence", last_observed),
                                        ("predictive", preds)]}
    return dict(pool=pool, train_minutes=len(train), test_minutes=len(test), jobs=sum(test),
                test_start_minute=start+len(train), capacity=capacity, startup_minutes=delay,
                hourly_budget=budget, forecast=scores, **rows)
