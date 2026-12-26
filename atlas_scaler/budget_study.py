"""Freeze a scaling policy on validation days before scoring the final two days."""
import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np

from .azure import ARCHIVE_SHA256, MINUTES, read_cohorts
from .five_minute import HORIZON, NHITSForecaster, moving_average, rolling_history
from .replay import replay


COHORTS = ("01", "02", "03", "04")
BUDGETS = (180, 210, 240)
BURST_CREDIT = 6
# Order also defines the deterministic tie break on validation.
CANDIDATES = ("steady", "reactive", "moving_average", "nhits", "paced_ma", "paced_nhits")


def evaluate_period(series, split, model, capacity):
    actual = series[split:]
    history = rolling_history(series, split)
    moving = moving_average(history)
    neural = model.predict_windows(history, split)
    predictions = {"steady": None, "reactive": None, "moving_average": moving, "nhits": neural,
                   "paced_ma": moving, "paced_nhits": neural}
    rows = {}
    arrivals = actual.tolist()
    jobs = sum(arrivals)
    for budget in BUDGETS:
        rows[budget] = {}
        for policy in CANDIDATES:
            metrics = replay(arrivals, predictions[policy], "cpu", capacity, 2, budget,
                             steady=policy == "steady",
                             burst_credit=BURST_CREDIT if policy.startswith("paced_") else None)
            if (metrics["worker_minutes"] != budget * len(arrivals) // 60
                    or metrics["completed"] + metrics["final_backlog"] != jobs):
                raise ValueError("inconsistent worker budget or job count")
            rows[budget][policy] = metrics
    future = np.lib.stride_tricks.sliding_window_view(actual, HORIZON)
    mae = {key: float(np.abs(p[:len(future)] - future).mean())
           for key, p in (("moving_average", moving), ("nhits", neural))}
    return {"jobs": jobs, "mae": mae, "budgets": rows}


def select(validation):
    return {budget: min(CANDIDATES, key=lambda name: rows[name]["queue_job_minutes"])
            for budget, rows in validation["budgets"].items()}


def evaluate_cohort(series):
    train_end, valid_end = 10 * MINUTES, 12 * MINUTES
    if len(series) != 14 * MINUTES:
        raise ValueError("study requires all 14 days")
    train = series[:train_end]
    capacity = max(1, ceil(float(train.mean()) / 3))
    model = NHITSForecaster.fit(train, 0, "cpu")
    validation = evaluate_period(series[:valid_end], train_end, model, capacity)
    chosen = select(validation)
    test = evaluate_period(series, valid_end, model, capacity)
    return {"capacity": capacity, "selected": chosen, "validation": validation, "test": test}


def summarize(cohorts):
    totals = {}
    for budget in BUDGETS:
        backlog = {policy: 0 for policy in (*CANDIDATES, "selected")}
        for result in cohorts.values():
            rows = result["test"]["budgets"][budget]
            for name, metrics in rows.items():
                backlog[name] += metrics["queue_job_minutes"]
            backlog["selected"] += rows[result["selected"][budget]]["queue_job_minutes"]
        totals[budget] = backlog
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    traces = read_cohorts(args.archive, COHORTS)
    cohorts = {}
    for key, series in traces.items():
        print(f"Training cohort {key}", flush=True)
        cohorts[key] = evaluate_cohort(series)
    totals = summarize(cohorts)
    result = {"archive_sha256": ARCHIVE_SHA256, "days": {"train": [1, 10], "validation": [11, 12],
              "test": [13, 14]}, "burst_credit": BURST_CREDIT, "cohorts": cohorts,
              "total_test_queue_job_minutes": totals}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
