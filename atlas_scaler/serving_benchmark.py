"""Check reference parity and time warm, single-window forecasts on a local CPU."""
import argparse
import hashlib
import json
import logging
import platform
import tempfile
from importlib.metadata import version
from math import ceil
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .five_minute import NHITSForecaster, rolling_history
from .policy import target
from .replay import read_trace


def measure(trace):
    from torch import get_num_threads

    start, pools = read_trace(trace)
    values = np.asarray(pools["cpu"])
    split = len(values) - 2880
    if split < 65:
        raise ValueError("expected 65+ training minutes before the two-day holdout")
    train = values[:split]
    model = NHITSForecaster.fit(train, start, "cpu")
    with tempfile.TemporaryDirectory() as directory:
        model.save(directory)
        model = NHITSForecaster.load(directory)
    windows = rolling_history(values, split)
    first = start + split
    expected = model.predict_windows(windows, first)
    actual = np.stack([model.predict(w, first + i) for i, w in enumerate(windows)])
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-3)
    capacity = max(1, ceil(float(train.mean()) / 3))
    backlogs = (0, capacity, 5 * capacity)
    matches = sum(target("cpu", depth, a, capacity) == target("cpu", depth, e, capacity)
                  for a, e in zip(actual, expected) for depth in backlogs)
    # Compare batch size one on the same windows. Alternate order after warmup.
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    def reference(i):
        return model.predict_windows(windows[i:i+1], first + i)[0]

    def direct(i):
        return model.predict(windows[i], first + i)

    paths = {"reference": reference, "direct": direct}
    timings = {name: [] for name in paths}
    for i in range(5):
        reference(i)
        direct(i)
    for trial, i in enumerate(np.linspace(0, len(windows)-1, 100, dtype=int)):
        order = paths if trial % 2 == 0 else reversed(paths)
        for name in order:
            t0 = perf_counter_ns()
            paths[name](i)
            timings[name].append((perf_counter_ns() - t0) / 1e6)
    return {"trace_sha256": hashlib.sha256(Path(trace).read_bytes()).hexdigest(),
            "windows": len(windows), "forecast_values": actual.size,
            "max_absolute_difference": float(np.abs(actual - expected).max()),
            "capacity": capacity, "probe_backlogs": backlogs, "matching_replica_targets": matches,
            "replica_comparisons": len(windows) * len(backlogs), "warmup_per_path": 5,
            "trials_per_path": 100, "torch_cpu_threads": get_num_threads(),
            "platform": platform.system(), "processor": platform.processor(), "torch": version("torch"),
            "neuralforecast": version("neuralforecast"),
            "latency_ms": {name: {"p50": float(np.median(times)), "p95": float(np.percentile(times, 95))}
                           for name, times in timings.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = measure(args.trace)
    report = json.dumps(result, indent=2)
    args.output.write_text(report + "\n", encoding="utf-8")
    print(report)
