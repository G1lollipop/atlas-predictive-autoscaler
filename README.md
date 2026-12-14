# Atlas predictive worker autoscaler

Can a forecast reduce backlog without buying more worker time? This project uses ridge regression to predict the next three minutes of arrivals for the [Atlas scheduler](https://github.com/G1lollipop/atlas). It includes an offline simulator, live recommendations and a Kubernetes scale actuator.

**Forecasting helped on periodic CPU traffic and hurt on GPU traffic.** Across three held-out days of synthetic hourly batches, the predictive policy cut queued job-minutes by **95.5% for CPU** and increased them by **55.8% for GPU** relative to queue-triggered scaling. The policies received the same worker-minutes within each pool. The GPU budget was tighter.

[Forecast model](atlas_scaler/model.py) · [Scaling policy](atlas_scaler/policy.py) · [Replay code](atlas_scaler/replay.py) · [CPU results](atlas_scaler/cpu-results.json) · [GPU results](atlas_scaler/gpu-results.json)

## Reproduce the experiment

Use Python 3.10+ and NumPy. From the repository root, run

```shell
python -m pip install -r atlas_scaler/requirements.txt
python -m atlas_scaler benchmark --output cpu-replay.json
python -m atlas_scaler benchmark --pool gpu --output gpu-replay.json
python -m unittest -v atlas_scaler.test_scaler
```

Each seed generates four days of workload. The first three days train a separate model for each profile and pool. The final day starts with an empty queue and the minimum replicas ready. Every policy sees identical arrivals, service capacity, initial conditions and startup delays. At minute *t*, the model can only use bins through *t−1*. Targets for training end before the test period. The hourly batches include daily variation and Poisson noise. A second profile adds randomly timed bursts.

| Pool and workload | Worker-minutes per policy per day | Queue-triggered | Last-value model | Ridge model | Ridge change vs queue-triggered |
|---|---:|---:|---:|---:|---:|
| CPU, hourly batches | 5,040 | 91,276 | 17,332 | 4,092 | −95.5% |
| CPU, surprise bursts | 5,040 | 101,667 | 72,478 | 71,750 | −29.4% |
| GPU, hourly batches | 2,400 | 37,122 | 61,485 | 57,823 | +55.8% |
| GPU, surprise bursts | 2,400 | 24,300 | 29,292 | 29,823 | +22.7% |

Queue columns are end-of-minute backlog summed over the day, averaged over seeds 7, 23 and 91. One job still waiting at three successive minute boundaries contributes three job-minutes. Percent changes use unrounded totals. On periodic CPU demand the ridge forecast's mean absolute error was 4.26 jobs/minute versus 7.43 for last value. On surprise CPU bursts these errors were 7.92 and 8.05. Most of the CPU surprise-burst gain over the queue trigger also appears with the simple last-value policy.

**Budget design.** Each policy receives a fixed allowance for each 60-minute block. The allocator bounds each decision so the remaining minimum replicas stay affordable and the entire allowance can still be spent before the block closes. This can force late spending or leave just the minimum after an early burst. The raw results include forced-spend minutes and a second replay with the hourly constraint removed. In that replay periodic CPU backlog fell 90.7% while predictive provisioned time was lower on all three seeds. For surprise CPU bursts the unconstrained predictive policy accumulated 2.6% more backlog. The experiment measures sensitivity to the budget rule as well as forecasting skill. [CPU results](atlas_scaler/cpu-results.json) · [GPU results](atlas_scaler/gpu-results.json)

**Capacity assumptions.** A ready CPU worker serves 10 jobs/minute and a ready GPU worker serves 5 in the synthetic replay. New replicas start serving after two minutes. All provisioned minutes are billed, including startup and idle time. Worker-minutes are comparable within each pool. The simulator abstracts Atlas into homogeneous service per class. It omits individual task duration, priority ordering, resource fragmentation, cross-pool eligibility, database contention, pod draining and KEDA/HPA control timing. The final queue is reported, and unfinished jobs carry forward across all blocks of a test. Per-seed files include total completions, ready minutes, peak, p95 and final backlog.

## How this connects to Atlas

| Atlas component | What the autoscaler uses |
|---|---|
| API and PostgreSQL | A one-shot job contributes an arrival at acceptance (`jobs.created_at`). A recurring job contributes once per promoted run (`job_runs.created_at`). The SQL groups by minute and `required_gpu_count > 0`. Zero bins are explicit. |
| Leader scheduler | The leader promotes due, dependency-satisfied work, schedules runs, and assigns them to fresh, compatible workers. Priority-aware is the default placement policy. Autoscaling changes the fleet size while Atlas retains placement and lease ownership. |
| Workers | Each process advertises CPU, memory, GPU and labels via heartbeats. Execution loops lease assigned work up to configured concurrency. The Kubernetes targets are `atlas-worker-cpu` (2–20) and `atlas-worker-gpu` (1–8). Atlas's base GPU Deployment advertises simulated GPU capacity. |
| Queue gauges | `atlas_job_queue_depth{queue,resource_class}` includes due queued/scheduled/assigned runs and accepted active one-shots awaiting promotion. The live query checks scrape and snapshot health, takes the maximum across scheduler reporters for each queue/class, then sums queues. |
| Load and latency | `atlas_jobs_submitted_total` has no class label. `atlas_worker_utilization` measures reserved capacity. The queue-wait histogram has a resource-class label, and job execution and completion metrics can help calibrate throughput. |

The demand series describes accepted one-shot work and materialized cron runs. Dependency-blocked submissions can lead actual readiness, cron promotion can lag under pressure, and retries add service demand that the arrival series does not count again. Live backlog supplies feedback for those cases. In a mixed fleet CPU-class work may also fit a GPU worker. Pool-specific calibration matters.

Atlas source at `58125a9` · [scheduler](https://github.com/G1lollipop/atlas/blob/58125a95fe7f1a3c347cc1c642e2909c107ad554/internal/scheduler/policy.go) · [worker](https://github.com/G1lollipop/atlas/blob/58125a95fe7f1a3c347cc1c642e2909c107ad554/internal/worker/pool.go) · [queue snapshot](https://github.com/G1lollipop/atlas/blob/58125a95fe7f1a3c347cc1c642e2909c107ad554/internal/store/observability.go) · [worker Deployments](https://github.com/G1lollipop/atlas/blob/58125a95fe7f1a3c347cc1c642e2909c107ad554/k8s/base/worker-deployment.yaml) · [KEDA triggers](https://github.com/G1lollipop/atlas/blob/58125a95fe7f1a3c347cc1c642e2909c107ad554/k8s/keda/scaledobjects.yaml)

## Model and replica decisions

Three direct ridge outputs predict the next three one-minute arrival counts. Features include recent counts, rolling means, the corresponding window one hour earlier, and UTC time of day. Feature scaling is fitted on training data. The fixed ridge penalty is 10. Training persists the feature normalization, three sets of weights, pool and exclusive training cutoff in a versioned JSON artifact. Replay and live recommendations call the same model and replica policy.

- **Queue trigger** requests `ceil(backlog / 8)`, bounded by the Atlas KEDA pool limits. This reproduces the upstream queue threshold at one-minute decision intervals.
- **Predictive** requests `ceil((peak forecast jobs/min + backlog / 3 min) / jobs per worker-min)` within the same pool limits.
- **Last value** feeds the previous observed bin into all three horizons of the predictive policy. This isolates the contribution of the trained model.

## Run with an Atlas deployment

1. Use a PostgreSQL client (`psql` 12+) and configure standard libpq connection settings for the Atlas database, including `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER` and credentials. The SQL needs read access to `jobs` and `job_runs`. Choose a retained period with genuine traffic. Purged rows or time before the deployment existed will look like idle minutes.
2. Measure per-pool jobs completed per ready worker-minute over a representative, continuously backlogged interval with stable concurrency and job mix. Measure startup through worker registration. Supply those values when replaying a recorded trace. The values below illustrate CLI usage.
3. Point `--prometheus` to the query endpoint that scrapes this Atlas installation. The live query expects one Atlas environment per endpoint and fresh scheduler samples within 60 seconds. The standard Kubernetes scrape manifest targets Atlas services. A process's standalone `/metrics` port serves a different protocol.

```shell
python -m atlas_scaler export --minutes 10080 --output atlas-arrivals.csv
python -m atlas_scaler benchmark --trace atlas-arrivals.csv --pool cpu --holdout 1440 --capacity 10 --delay 2 --budget 210 --output recorded-replay.json
python -m atlas_scaler train --trace atlas-arrivals.csv --pool cpu --output cpu-model.json
python -m atlas_scaler recommend --model cpu-model.json --capacity 10 --prometheus http://localhost:9093 --watch
```

The CSV uses consecutive Unix minutes and integer counts in columns `minute,cpu,gpu`. Export excludes the current partial minute. Benchmark trains exclusively on the prefix of the CSV. The separate `train` command uses every row for subsequent live serving. Train a GPU model using `--pool gpu` and supply its own capacity. Retrain after workload mix or concurrency changes.

The watch loop prints a forecast, current queue-trigger recommendation and predicted replica count each minute. A failed observation skips that tick. For an Atlas Kubernetes deployment with this controller as its sole scaler, add `--apply --context YOUR_CONTEXT --namespace YOUR_NAMESPACE`. Apply checks for an existing HPA and uses a resource-version precondition on the Deployment scale update. Kubernetes then starts or retires the workers. The hourly budget allocator belongs to the paired replay experiment. Live mode enforces the pool's replica limits. Integration here was exercised with adapter tests. A live Atlas/PostgreSQL/Prometheus/Kubernetes trial is still outstanding.

## Upstream

HPA-Plus reconstructs workload demand, forecasts it, and translates it into replica counts. The Atlas implementation applies that design to queue admissions and worker throughput and runs independently of the upstream operator. [HPA-Plus at the reference commit](https://github.com/cslab-ntua/HPA-Plus/tree/7b712348816f15881c6e134bd33fb35c44eed777) · [Atlas implementation](atlas_scaler) · [License](LICENSE)
