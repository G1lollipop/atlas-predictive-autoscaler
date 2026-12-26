import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .live import history, recommend
from .model import Forecaster, LIMITS
from .replay import evaluate, read_trace, synthetic


def main():
    parser = argparse.ArgumentParser(description="Forecast Atlas worker demand")
    subs = parser.add_subparsers(dest="command", required=True)
    bench = subs.add_parser("benchmark", help="compare on a chronological holdout")
    bench.add_argument("--trace", help="CSV from export; default runs both synthetic profiles")
    bench.add_argument("--seeds", nargs="+", type=int, default=[7,23,91])
    bench.add_argument("--pool", choices=LIMITS, default="cpu")
    bench.add_argument("--holdout", type=int, default=1440, help="trailing test minutes")
    bench.add_argument("--capacity", type=int, help="jobs per ready worker-minute")
    bench.add_argument("--delay", type=int, default=2, help="whole minutes until a new pod can serve")
    bench.add_argument("--budget", type=int, help="worker-minutes per 60-minute block")
    bench.add_argument("--output", type=Path, help="write full machine-readable results")
    azure = subs.add_parser("import-azure", help="aggregate the Azure Functions 2019 archive")
    azure.add_argument("--archive", type=Path, required=True)
    azure.add_argument("--output", type=Path, required=True)
    five = subs.add_parser("benchmark-5m", help="replay a chronological holdout with five-minute forecasts")
    five.add_argument("--trace", type=Path, required=True)
    five.add_argument("--holdout", type=int, default=2880, help="final minutes reserved for replay")
    five.add_argument("--pool", choices=LIMITS, default="cpu")
    five.add_argument("--capacity", type=int, help="jobs per ready worker-minute; default uses training mean / 3, rounded up")
    five.add_argument("--delay", type=int, default=2)
    five.add_argument("--budget", type=int, default=210, help="worker-minutes per 60-minute block")
    five.add_argument("--output", type=Path, required=True)
    mode = five.add_mutually_exclusive_group()
    mode.add_argument("--model-dir", type=Path, help="save the fitted NHITS model for recommend")
    mode.add_argument("--baselines-only", action="store_true", help="run queue and moving-average policies without NeuralForecast")
    export = subs.add_parser("export", help="export completed Atlas minute bins via psql")
    export.add_argument("--minutes", type=int, default=10080)
    export.add_argument("--output", required=True, type=Path)
    train = subs.add_parser("train", help="train a deployable model on an exported trace")
    train.add_argument("--trace", required=True)
    train.add_argument("--pool", required=True, choices=LIMITS)
    train.add_argument("--output", required=True)
    live = subs.add_parser("recommend", help="one live observation and scale decision")
    live.add_argument("--model", required=True)
    live.add_argument("--capacity", type=float, required=True)
    live.add_argument("--prometheus", required=True, help="URL of the Prometheus query server")
    live.add_argument("--apply", action="store_true")
    live.add_argument("--watch", action="store_true", help="repeat once per minute until interrupted")
    live.add_argument("--context")
    live.add_argument("--namespace", default="default")
    args = parser.parse_args()
    if args.command == "import-azure":
        from .azure import export_azure
        export_azure(args.archive, args.output)
    elif args.command == "benchmark-5m":
        from .five_minute import benchmark
        result = benchmark(args.trace, args.pool, args.holdout, args.capacity, args.budget,
                           args.delay, args.model_dir, args.baselines_only)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        for name, row in result["equal_spend"].items():
            print(f"{name:15} worker-min={row['worker_minutes']}  queue-job-min={row['queue_job_minutes']}")
    elif args.command == "export":
        out, _ = history(args.minutes, int(time.time()//60))
        args.output.write_text(out, encoding="utf-8")
    elif args.command == "train":
        start, data = read_trace(args.trace)
        Forecaster.fit(data[args.pool], start, args.pool).save(args.output)
    elif args.command == "recommend":
        if args.apply and not args.context:
            parser.error("--apply requires an explicit --context")
        if not 0 < args.capacity < float("inf"):
            parser.error("--capacity must be finite and positive")
        if Path(args.model).is_dir():
            from .five_minute import NHITSForecaster
            model = NHITSForecaster.load(args.model)
        else:
            model = Forecaster.load(args.model)
        while True:
            try:
                result = recommend(model, args.capacity, args.prometheus,
                                   args.context, args.namespace, args.apply)
                print(json.dumps(result), flush=True)
            except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
                if not args.watch:
                    raise
                print(f"observation failed: {exc}", file=sys.stderr, flush=True)
            if not args.watch:
                break
            time.sleep(60 - time.time() % 60)
    else:
        if args.trace and args.capacity is None:
            parser.error("--trace requires a measured --capacity")
        capacity = args.capacity if args.capacity is not None else {"cpu":10,"gpu":5}[args.pool]
        budget = args.budget if args.budget is not None else {"cpu":210,"gpu":100}[args.pool]
        scenarios = [("recorded", None)] if args.trace else [
            (profile, seed) for profile in ("periodic", "surprise") for seed in args.seeds]
        results = []
        for profile, seed in scenarios:
            start, data = read_trace(args.trace) if args.trace else synthetic(profile, seed)
            row = evaluate(start, data, args.pool, args.holdout, capacity, args.delay, budget)
            row.update(profile=profile, seed=seed)
            results.append(row)
            print(f"{profile:10} seed={str(seed):4} pool={args.pool} (equal spend)")
            for policy, values in row["equal_spend"].items():
                print(f"  {policy:11} worker-min={values['worker_minutes']:6}  "
                      f"queue-job-min={values['queue_job_minutes']:7}  "
                      f"p95 backlog={values['p95_backlog']:4}  final={values['final_backlog']}")
        if args.output:
            args.output.write_text(json.dumps(results, indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"command failed: {exc.stderr.strip()}")
    except (ValueError, KeyError, OSError, subprocess.TimeoutExpired) as exc:
        sys.exit(str(exc))
