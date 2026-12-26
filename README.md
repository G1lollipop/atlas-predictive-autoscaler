# Atlas predictive worker autoscaler

Forecast minute-level task arrivals and size the CPU and GPU worker pools of the [Atlas distributed scheduler](https://github.com/G1lollipop/atlas). The project includes three-minute ridge and five-minute NHITS forecasts, live recommendations, a Kubernetes scale actuator, and paired offline replays that measure backlog at equal worker cost.

On four Azure application cohorts, NHITS had lower five-minute forecast error than a moving average on all four. Mean absolute error across equally long holdouts fell from 92.37 to 79.26 jobs/minute (14.2%). A steady worker schedule nevertheless delivered the lowest cumulative backlog in **12 of 12** equal-budget replays. The test windows contained **9,658,136 invocations**, counted once across the four cohorts. The results below connect forecast accuracy to capacity decisions and local inference latency.

## Selecting a scaling policy under a worker budget

The original experiment used application hash prefix `00`. This follow-up used the next four disjoint prefixes (`01` through `04`), fixed before running the comparison. For each cohort, fit NHITS and calibrate worker capacity on days 1–10. On days 11–12, select the policy with the fewest queued job-minutes for each budget. Freeze that choice and the model weights, then score days 13–14. Every replay starts with an empty queue and two ready workers. All policies pay for a two-minute startup and must spend the same hourly allowance. The three budgets reuse the same test traffic.

| Policy | 180 worker-min/hour | 210 worker-min/hour | 240 worker-min/hour |
|---|---:|---:|---:|
| Queue threshold | 1,911.1M | 854.3M | 547.1M |
| Moving average | 1,311.3M | 738.2M | 421.9M |
| NHITS | 1,317.0M | 747.0M | 434.8M |
| Moving average, paced spending | 818.4M | 783.4M | 270.7M |
| NHITS, paced spending | 821.7M | 784.3M | 272.3M |
| Steady schedule | **728.2M** | **446.8M** | **229.6M** |

Cells show total queued job-minutes across four cohorts (M = million, lower is better). The validation selector chose steady capacity in all 12 cases. At 210 worker-minutes/hour this reduced total backlog **47.7%** versus the queue trigger, using 10,080 worker-minutes per cohort over 48 hours. This experiment found no additional gain from selecting a policy over always using the steady schedule. [Per-cohort validation and test metrics](atlas_scaler/azure-budget-results.json)

The steady schedule keeps three or four workers running for integer-average budgets. For an average of 3.5, it provisions four in the first half of each hour and three in the second. The paced variants can run six worker-minutes ahead of proportional spend and retain the original hourly accounting. At the middle budget the steady schedule delivered 9,982 ready worker-minutes per cohort, versus 7,900–8,321 for the queue trigger. Frequent restarts consume time before a new worker can serve. These results apply to this CPU replay and its hourly quota. The live Kubernetes adapter enforces replica bounds independently of the offline quota.

```shell
python -m atlas_scaler.budget_study --archive azure-2019.tar.xz --output atlas_scaler/azure-budget-results.json
```

## Single-window NHITS inference

Atlas observes one worker pool at a time. The live recommendation path now sends its 60 completed minute bins directly to the fitted PyTorch model. It reuses the Nixtla scaler, weights, and output transformation, avoiding a pandas frame and a Lightning prediction loop on each tick. Training and batched replay still use NeuralForecast.

| Warm CPU forecast, batch size one | Median | P95 |
|---|---:|---:|
| NeuralForecast DataFrame prediction | 80.0 ms | 95.2 ms |
| Direct PyTorch inference | 1.44 ms | 2.11 ms |

On the original Azure cohort (`00`), the reloaded model matched the reference to within 0.00031 jobs/minute across 14,400 forecast values. All 8,640 replica recommendations agreed on a grid of three backlog depths at each of 2,880 decision times. Timings use five warmups and 100 interleaved, paired calls per path on one Windows CPU with two PyTorch threads. They cover in-process model inference only. Database reads, Prometheus requests, Kubernetes calls, and pod startup are outside the timed section. [Machine, versions and raw benchmark summary](atlas_scaler/azure-serving-results.json)

```shell
python -m atlas_scaler.serving_benchmark --trace azure-work/azure-arrivals.csv --output atlas_scaler/azure-serving-results.json
```

## Five-minute forecasts on Azure Functions 2019

**Question.** With the same number of provisioned CPU worker-minutes, which strategy leaves the least work waiting across the final two days of the trace?

<!-- azure-2019-results -->

| Policy | Worker-minutes | Queue job-minutes | P95 backlog | Final backlog |
|---|---:|---:|---:|---:|
| Queue-triggered | 10,080 | 43,968,933 | 32,338 | 5,792 |
| Moving average | 10,080 | 3,997,322 | 5,452 | 0 |
| NHITS | 10,080 | 7,992,256 | 8,595 | 0 |
| Steady schedule (follow-up control) | 10,080 | 1,706,121 | 3,670 | 0 |

The holdout contained 1,169,181 invocations. Simulated capacity was 151 jobs per ready worker-minute. Five-step MAE was 124.25 for the moving average and 93.27 for NHITS. [Full results and unconstrained replay](atlas_scaler/azure-results.json)

<!-- /azure-2019-results -->

**Workload and split.** The importer verifies the official release SHA-256 and sums minute columns 1–1440 across all functions whose application hash starts with `00`, a fixed cohort chosen independently of demand. It concatenates days 01–14 in numerical order. One recorded invocation maps to one simulated CPU-class Atlas job. Azure records invocations after execution, so this supplies demand timing only. CPU assignment, worker throughput, and pod startup are simulation assumptions. Days 01–12 (17,280 minutes) train NHITS and set worker capacity. Days 13–14 (2,880 minutes) are held out together. [Microsoft dataset and CC BY attribution](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md) · [Shahrad et al., *Serverless in the Wild*, USENIX ATC 2020](https://www.usenix.org/conference/atc20/presentation/shahrad)

| Policy | Decision at the start of minute *t* |
|---|---|
| Queue-triggered | Use the existing Atlas queue rule, one replica per eight waiting jobs, rounded up. |
| Moving average | Average the 15 completed bins ending at *t−1* and repeat that estimate across all five horizons. |
| NHITS | Use 60 completed bins to predict five individual arrival counts. Train once on the prefix with Nixtla NeuralForecast 3.1.2, 200 optimizer steps, seed 7, and MAE loss. Freeze the weights during replay. [NHITS implementation](https://github.com/Nixtla/neuralforecast/blob/v3.1.2/neuralforecast/models/nhits.py) |

Both forecast policies request `ceil((peak five-minute forecast + backlog / 5) / capacity)`. All three start with an empty queue and two ready workers, share the Atlas CPU limits of 2–20, and pay for a two-minute startup. Capacity is the training mean arrivals per minute divided by three, rounded up to at least one job per ready worker-minute. The existing hourly allocator spends exactly 210 worker-minutes per hour (10,080 for the holdout) and can force late spending. The JSON includes an unconstrained replay to show how much the allocator matters. The primary metric sums end-of-minute queue depth. Forecast MAE uses only origins with all five actuals in the holdout, while scaling consumes a forecast at every minute, including the last four.

### Reproduce locally

Use Python 3.11 or 3.12 in a virtual environment. From the repository root, download the original archive (about 136 MiB), then run the fixed protocol. On Windows PowerShell, use `curl.exe` for the download.

```shell
curl -fL --retry 2 -o azure-2019.tar.xz https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz
python -m pip install -r atlas_scaler/requirements-nhits.txt
python -m atlas_scaler.azure --archive azure-2019.tar.xz --work-dir azure-work
python -m unittest discover -v
```

The run writes the derived CSV to `azure-work/azure-arrivals.csv`, the raw metrics and dependency versions to `atlas_scaler/azure-results.json`, and the measured table above to this README. To run only the inexpensive baselines or to save a model for the existing live recommendation command, use the individual steps below. The model directory must be new or empty. For a real deployment, train on the corresponding Atlas pool's exported arrivals and measure its service capacity.

```shell
python -m atlas_scaler import-azure --archive azure-2019.tar.xz --output azure-arrivals.csv
python -m atlas_scaler benchmark-5m --trace azure-arrivals.csv --baselines-only --output baselines.json
python -m atlas_scaler benchmark-5m --trace azure-arrivals.csv --model-dir cpu-nhits --output comparison.json
python -m atlas_scaler recommend --model cpu-nhits --capacity 10 --prometheus http://localhost:9090
```

## Reproduce the three-minute ridge experiment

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
