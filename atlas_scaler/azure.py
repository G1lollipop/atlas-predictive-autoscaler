"""Aggregate Microsoft's 14 daily invocation CSVs into the Atlas trace format."""
import codecs
import csv
import hashlib
import re
import tarfile
from pathlib import Path

import numpy as np


ARCHIVE_SHA256 = "aff8b3ca7240a41a109e4ee598e0a96e45fcb92e7b8395ac19cb3748cd260d89"
MINUTES = 1440
APP_PREFIX = "00"


def aggregate_day(stream, prefixes):
    rows = csv.reader(stream)
    expected = ["HashOwner", "HashApp", "HashFunction", "Trigger",
                *map(str, range(1, MINUTES + 1))]
    if next(rows, None) != expected:
        raise ValueError("unexpected Azure invocation columns")
    counts = {key: np.zeros(MINUTES, dtype=np.int64) for key in prefixes}
    for row in rows:
        if len(row) != len(expected):
            raise ValueError("incomplete Azure invocation row")
        prefix = row[1][:2].lower()
        if prefix in counts:
            bins = np.asarray(row[4:], dtype=np.int64)
            if np.any(bins < 0):
                raise ValueError("negative invocation count")
            counts[prefix] += bins
    return counts


def read_cohorts(archive, prefixes):
    days = {}
    with Path(archive).open("rb") as src:
        digest = hashlib.sha256()
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != ARCHIVE_SHA256:
            raise ValueError("archive SHA-256 differs from the Microsoft release")
        src.seek(0)
        with tarfile.open(fileobj=src, mode="r|xz") as tar:
            for member in tar:
                name = Path(member.name).name
                match = re.fullmatch(r"invocations_per_function_md\.anon\.d(\d\d)\.csv", name)
                if member.isfile() and match:
                    day = int(match[1])
                    if day in days:
                        raise ValueError(f"duplicate day {day}")
                    with tar.extractfile(member) as stream:
                        days[day] = aggregate_day(codecs.iterdecode(stream, "utf-8-sig"), prefixes)
    if set(days) != set(range(1, 15)):
        raise ValueError("expected all 14 Azure invocation files")
    return {key: np.concatenate([days[d][key] for d in sorted(days)]) for key in prefixes}


def export_azure(archive, output):
    arrivals = read_cohorts(archive, [APP_PREFIX])[APP_PREFIX]
    with Path(output).open("w", encoding="utf-8", newline="") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(["minute", "cpu", "gpu"])
        writer.writerows((minute, jobs, 0) for minute, jobs in enumerate(arrivals))


def reproduce(archive, work_dir):
    """Run the fixed protocol and publish its measurements in the repository README."""
    import json
    from .five_minute import benchmark
    from .replay import read_trace, replay

    root = Path(__file__).resolve().parents[1]
    readme = root / "README.md"
    begin = "<!-- azure-2019-results -->"
    end = "<!-- /azure-2019-results -->"
    before, block = readme.read_text(encoding="utf-8").split(begin)
    _, after = block.split(end)
    work_dir.mkdir(parents=True, exist_ok=True)
    trace = work_dir / "azure-arrivals.csv"
    export_azure(archive, trace)
    result = benchmark(trace, "cpu", holdout=2 * MINUTES, capacity=None, budget=210, delay=2)
    rows = result["equal_spend"]
    _, arrivals = read_trace(trace)
    rows["steady"] = replay(arrivals["cpu"][-2*MINUTES:], None, "cpu", result["capacity"],
                            result["startup_minutes"], result["hourly_budget"], steady=True)
    table = ["| Policy | Worker-minutes | Queue job-minutes | P95 backlog | Final backlog |",
             "|---|---:|---:|---:|---:|"]
    for key, label in [("reactive", "Queue-triggered"), ("moving_average", "Moving average"),
                       ("nhits", "NHITS"), ("steady", "Steady schedule (follow-up control)")]:
        row = rows[key]
        if row["worker_minutes"] != 48 * 210 or row["completed"] + row["final_backlog"] != result["jobs"]:
            raise ValueError(f"{label} failed budget or job conservation")
        table.append(f"| {label} | {row['worker_minutes']:,} | {row['queue_job_minutes']:,} | "
                     f"{row['p95_backlog']:,} | {row['final_backlog']:,} |")
    result["azure_release_sha256"] = ARCHIVE_SHA256
    result["hash_app_prefix"] = APP_PREFIX
    scores = result["forecast_mae"]
    summary = (f"The holdout contained {result['jobs']:,} invocations. Simulated capacity was "
               f"{result['capacity']:,} jobs per ready worker-minute. Five-step MAE was "
               f"{scores['moving_average']:.2f} for the moving average and {scores['nhits']:.2f} "
               "for NHITS. [Full results and unconstrained replay](atlas_scaler/azure-results.json)")
    report = "\n".join(table) + "\n\n" + summary
    (root / "atlas_scaler" / "azure-results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    readme.write_bytes((before + begin + "\n\n" + report + "\n\n" + end + after).encode("utf-8"))
    print(report)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Reproduce the Azure Functions 2019 README results")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True, help="directory for the derived trace")
    args = parser.parse_args()
    reproduce(args.archive, args.work_dir)
