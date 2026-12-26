# Atlas predictive worker autoscaler

This project forecasts how many jobs are about to arrive at the [Atlas job scheduler](https://github.com/G1lollipop/atlas) and decides how many CPU or GPU workers to run. It includes two forecasting models, a replay simulator that compares scaling policies at the same worker cost, a study on Microsoft's public Azure Functions traces, and a command that recommends or applies a worker count for a running Atlas deployment.

The hard part is the question behind it: does a better forecast lead to less waiting work when the number of worker-minutes is fixed? A new worker is paid for while it is still starting, so a policy can predict demand well and still spend its budget badly.

**What was found**

- **Forecasting helped a lot on predictable load.** On simulated CPU traffic with hourly batches, the ridge forecast cut waiting work by **95.5%** compared with scaling on queue length, using the same worker-minutes.
- **On real traces, better forecasts were not enough.** Across four groups of Azure applications, the NHITS neural network had **14.2%** lower forecast error than a moving average. Yet a simple steady schedule left the least work waiting in **all 12** equal-budget tests, which covered 9,658,136 invocations. At the middle budget it cut waiting work by **47.7%** compared with scaling on queue length.
- **Live forecasts became about 56× faster.** Median time for one NHITS forecast fell from 80.0 ms to 1.44 ms on a CPU, and all 8,640 scaling decisions checked stayed the same.

All scaling results come from offline replays with simulated worker capacity and a two-minute worker startup. The live path has automated tests with stand-ins for its external services, but has not been run against a live Atlas cluster.

**Built with** Python, NumPy, PyTorch, Nixtla NeuralForecast (NHITS), PostgreSQL, Prometheus and Kubernetes.

[Azure study](#does-a-better-forecast-reduce-waiting-work) · [Synthetic results](#where-forecasting-helped-and-where-it-hurt) · [Faster inference](#56-faster-live-forecasts) · [Reproduce](#reproduce-the-results) · [Use with Atlas](#run-with-an-atlas-deployment)

## How it works

```mermaid
flowchart LR
    Trace[Azure, synthetic or exported Atlas trace] --> Model[Ridge or NHITS forecast]
    DB[(Atlas PostgreSQL)] -->|recent arrivals| Model
    Model --> Policy[Worker count policy]
    Prom[Prometheus] -->|current queue| Policy
    Policy --> Replay[Offline replay at a fixed budget]
    Policy --> Live[Recommend or scale on Kubernetes]
```

The replay and the live command share the same forecasting models and the same rule for turning a forecast into a worker count. The ridge model predicts the next three minutes, and NHITS predicts the next five.

Results use **queued job-minutes**: the number of jobs waiting at the end of each minute, added up over the test. One job that waits through three minute marks counts as three. Lower is better.

## Does a better forecast reduce waiting work?

The study uses Microsoft's Azure Functions 2019 dataset, with one simulated job per recorded invocation. The four application groups were fixed before the comparison was run. For each group, NHITS was trained on days 1–10, the scaling policy was chosen on days 11–12, and both were frozen before scoring days 13–14.

NHITS had the lower forecast error in all four groups, by 1.6% to 19.0%. Mean absolute error averaged over the groups fell from 92.37 to 79.26 jobs per minute. The table shows what happened to waiting work, in millions of queued job-minutes across all four groups:

| Policy | 180 worker-min/hour | 210 worker-min/hour | 240 worker-min/hour |
|---|---:|---:|---:|
| Scale on queue length | 1,911.1 | 854.3 | 547.1 |
| Moving average | 1,311.3 | 738.2 | 421.9 |
| NHITS | 1,317.0 | 747.0 | 434.8 |
| Moving average, paced spending | 818.4 | 783.4 | 270.7 |
| NHITS, paced spending | 821.7 | 784.3 | 272.3 |
| **Steady schedule** | **728.2** | **446.8** | **229.6** |

NHITS beat scaling on queue length in all 12 tests. However, it trailed the simpler moving average in 11 of 12, and the steady schedule beat every other policy each time. The selection step also picked the steady schedule in all 12 cases, using validation data alone.

Startup cost is a large part of the picture. At 210 worker-minutes per hour, every policy paid for 10,080 worker-minutes per group. The steady schedule had workers ready for 9,982 of them, while scaling on queue length had only 7,900 to 8,321 because workers it stopped and restarted had to be paid for again while starting.

This result belongs to its setup: a strict hourly budget, a two-minute startup and CPU-style jobs. Some groups also had more demand than the smaller budgets could serve, so work was left over at the end under every policy. The three budgets reuse the same test traffic, so the 12 tests are not independent. [Results for every group, budget and policy](atlas_scaler/azure-budget-results.json)

## Where forecasting helped and where it hurt

Before the Azure study, the ridge model was tested on synthetic traffic with three random seeds. It trained on three days and was tested on the fourth. Each policy received the same worker-minutes within a pool.

| Pool and workload | Worker-min per day | Scale on queue length | Last observed value | Ridge forecast | Ridge vs queue length |
|---|---:|---:|---:|---:|---:|
| CPU, hourly batches | 5,040 | 91,276 | 17,332 | 4,092 | −95.5% |
| CPU, surprise bursts | 5,040 | 101,667 | 72,478 | 71,750 | −29.4% |
| GPU, hourly batches | 2,400 | 37,122 | 61,485 | 57,823 | +55.8% |
| GPU, surprise bursts | 2,400 | 24,300 | 29,292 | 29,823 | +22.7% |

Cells are queued job-minutes per day, averaged over the seeds. Hourly CPU batches are where the model earned its gain: it also left far less work waiting than simply repeating the last value. For surprise bursts, nearly all of the gain came from reacting to the last value, since the bursts start at random times.

On the GPU pool the forecast made things worse under a tighter budget. With the hourly budget removed, the same forecast cut GPU batch backlog by 88.1% while using 14.5% more worker-minutes, so the result depends on the spending rule as well as the forecast. Without the budget on hourly CPU batches, backlog still fell 90.7% and the forecast used fewer worker-minutes on every seed. [CPU results](atlas_scaler/cpu-results.json) · [GPU results](atlas_scaler/gpu-results.json)

## 56× faster live forecasts

A live controller needs one forecast at a time, but the NeuralForecast library is built for batches. It builds a data frame and starts a prediction loop on every call. The live path now sends the 60 most recent minutes straight to the trained PyTorch network, reusing the library's own scaling and weights.

| One forecast on a CPU | Median | P95 |
|---|---:|---:|
| NeuralForecast library call | 80.0 ms | 95.2 ms |
| Direct PyTorch call | 1.44 ms | 2.11 ms |

Speed was only useful if the answers stayed the same. Over 14,400 forecast values the largest difference was 0.00031 jobs per minute, and all 8,640 worker counts matched. Timings are 100 paired calls after warm-up on one Windows CPU with two threads. They cover the model only, not database, Prometheus or Kubernetes calls. [Benchmark record](atlas_scaler/azure-serving-results.json)

## How the comparison was kept fair

- **No looking ahead.** A decision at minute *t* sees only completed minutes before *t*. Tests change future data and confirm earlier forecasts do not move.
- **Equal start and cost.** Every policy begins with an empty queue and the minimum workers ready. Every policy must spend exactly the same worker-minutes each hour, and startup and idle time are billed.
- **Nothing disappears.** Completed plus waiting jobs must equal arrivals, and leftover work is reported.
- **Checked input.** The importer verifies the SHA-256 of Microsoft's archive and requires all 14 days.

The simulator treats all workers in a pool as equal. It leaves out job duration, priorities, database contention, graceful shutdown and the timing of Kubernetes autoscalers. Azure logs an invocation after it ran, so the traces supply demand over time, not worker speed; capacity is set from training traffic.

## Reproduce the results

The synthetic experiment needs Python 3.10+ and NumPy:

```shell
python -m pip install -r atlas_scaler/requirements.txt
python -m atlas_scaler benchmark --output cpu-replay.json
python -m atlas_scaler benchmark --pool gpu --output gpu-replay.json
python -m unittest discover -v
```

The Azure experiments need Python 3.11 or 3.12 and a download of about 136 MiB. On Windows PowerShell, use `curl.exe`.

```shell
python -m pip install -r atlas_scaler/requirements-nhits.txt
curl -fL --retry 2 -o azure-2019.tar.xz https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz
python -m atlas_scaler.budget_study --archive azure-2019.tar.xz --output atlas_scaler/azure-budget-results.json
python -m atlas_scaler.azure --archive azure-2019.tar.xz --work-dir azure-work
python -m atlas_scaler.serving_benchmark --trace azure-work/azure-arrivals.csv --output atlas_scaler/azure-serving-results.json
```

One test trains a small NHITS model and is skipped when NeuralForecast is not installed. The `atlas_scaler.azure` command rewrites the table in the next section and its JSON file. The training environment and package versions can shift NHITS results slightly.

### First Azure experiment

The four-group study followed a first run on a separate application group (hash prefix `00`), trained on days 1–12 and tested on days 13–14 at 210 worker-minutes per hour. The steady schedule was added afterwards as a control.

<!-- azure-2019-results -->

| Policy | Worker-minutes | Queue job-minutes | P95 backlog | Final backlog |
|---|---:|---:|---:|---:|
| Queue-triggered | 10,080 | 43,968,933 | 32,338 | 5,792 |
| Moving average | 10,080 | 3,997,322 | 5,452 | 0 |
| NHITS | 10,080 | 7,992,256 | 8,595 | 0 |
| Steady schedule (follow-up control) | 10,080 | 1,706,121 | 3,670 | 0 |

The holdout contained 1,169,181 invocations. Simulated capacity was 151 jobs per ready worker-minute. Five-step MAE was 124.25 for the moving average and 93.27 for NHITS. [Full results and unconstrained replay](atlas_scaler/azure-results.json)

<!-- /azure-2019-results -->

NHITS had the lower error here too, yet left about twice as much work waiting as the moving average under the hourly budget. Without that budget it left the least work waiting of the three adaptive policies, but used 31% more worker-minutes than the moving average.

### Experiment settings

| Setting | Value |
|---|---|
| NHITS | 60 minutes in, 5 minutes out, 200 training steps, seed 7, NeuralForecast 3.1.2 |
| Moving average | Mean of the last 15 minutes, repeated for all 5 minutes |
| Ridge | 3 minutes out; recent counts, rolling means, the same period an hour earlier, time of day; penalty 10 |
| Scale on queue length | One worker per 8 waiting jobs, the threshold in Atlas's KEDA configuration |
| Forecast policies | `ceil((highest forecast minute + backlog / forecast length) / jobs per worker-minute)` |
| Steady schedule | Hourly budget spread evenly, for example 4 workers for 30 minutes and then 3 |
| Paced spending | May run at most 6 worker-minutes ahead of an even spend |
| Worker limits | CPU 2–20, GPU 1–8, as in Atlas |
| Capacity | Azure: average training arrivals per minute ÷ 3. Synthetic: 10 jobs per minute for CPU, 5 for GPU |

Azure data: [Microsoft Azure Functions 2019 dataset, CC BY](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md), from [Shahrad et al., *Serverless in the Wild*, USENIX ATC 2020](https://www.usenix.org/conference/atc20/presentation/shahrad).

## Run with an Atlas deployment

The live command reads recent arrivals from Atlas's PostgreSQL database and the current queue from Prometheus, then prints a recommended worker count. You need `psql` 12+ with the usual `PGHOST`, `PGPORT`, `PGDATABASE` and `PGUSER` settings, and read access to the `jobs` and `job_runs` tables.

```shell
python -m atlas_scaler export --minutes 10080 --output atlas-arrivals.csv
python -m atlas_scaler benchmark --trace atlas-arrivals.csv --pool cpu --holdout 1440 --capacity 10 --delay 2 --budget 210 --output recorded-replay.json
python -m atlas_scaler train --trace atlas-arrivals.csv --pool cpu --output cpu-model.json
python -m atlas_scaler recommend --model cpu-model.json --capacity 10 --prometheus http://localhost:9093 --watch
```

The `--capacity 10` and `--delay 2` values are examples. Measure how many jobs a ready worker completes per minute under steady load, and how long a new worker takes to register. Choose an export period with real traffic, because time before deployment and deleted rows look like idle minutes. Retrain when the job mix or worker concurrency changes.

To use NHITS instead, train it into a new or empty directory and pass that directory to `recommend`:

```shell
python -m atlas_scaler benchmark-5m --trace atlas-arrivals.csv --model-dir cpu-nhits --output comparison.json
python -m atlas_scaler recommend --model cpu-nhits --capacity 10 --prometheus http://localhost:9093 --watch
```

By default nothing is changed. Adding `--apply --context YOUR_CONTEXT --namespace YOUR_NAMESPACE` scales the `atlas-worker-cpu` or `atlas-worker-gpu` Deployment. It refuses to act if another autoscaler (HPA) already controls that Deployment, and it will not overwrite a change made since it last looked. If the queue reading is missing, stale or unhealthy, `--watch` skips that minute. The hourly budget exists only in the replays; live mode enforces the worker limits.

### What counts as demand

A one-off job counts when Atlas accepts it, and a recurring job counts each time a run is created. Jobs waiting on dependencies can therefore count before they are ready, and retries are not counted again; the live queue reading covers those gaps. CPU jobs may also run on GPU workers, so measure capacity for each pool. The integration was written against Atlas commit [`58125a9`](https://github.com/G1lollipop/atlas/tree/58125a95fe7f1a3c347cc1c642e2909c107ad554), including its [queue metric](https://github.com/G1lollipop/atlas/blob/58125a95fe7f1a3c347cc1c642e2909c107ad554/internal/store/observability.go) and [KEDA rules](https://github.com/G1lollipop/atlas/blob/58125a95fe7f1a3c347cc1c642e2909c107ad554/k8s/keda/scaledobjects.yaml).

## Code and credits

[Forecast models: ridge](atlas_scaler/model.py) and [NHITS](atlas_scaler/five_minute.py) · [Worker count rule](atlas_scaler/policy.py) · [Replay simulator](atlas_scaler/replay.py) · [Azure importer](atlas_scaler/azure.py) · [Budget study](atlas_scaler/budget_study.py) · [Live adapter](atlas_scaler/live.py)

The approach of reconstructing demand, forecasting it and converting it to a replica count follows [HPA-Plus](https://github.com/cslab-ntua/HPA-Plus/tree/7b712348816f15881c6e134bd33fb35c44eed777). This project applies it to job arrivals and runs without the HPA-Plus operator. NHITS and its training come from [Nixtla NeuralForecast](https://github.com/Nixtla/neuralforecast/blob/v3.1.2/neuralforecast/models/nhits.py). Released under the [Apache 2.0 license](LICENSE).
