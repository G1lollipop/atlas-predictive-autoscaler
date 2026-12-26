"""Read Atlas admissions and queue observations; optionally update a Deployment."""
import csv
import io
import json
import math
import subprocess
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from .policy import target


def run(argv):
    return subprocess.run(argv, text=True, encoding="utf-8", capture_output=True,
                          timeout=30, check=True).stdout


def history(minutes, end_minute):
    if minutes < 1:
        raise ValueError("history length must be positive")
    sql = Path(__file__).with_name("arrivals.sql")
    out = run(["psql", "-X", "-w", "--csv", "-q", "-v", "ON_ERROR_STOP=1",
               "-v", f"end_minute={end_minute}", "-v", f"minutes={minutes}", "-f", str(sql)])
    rows = list(csv.DictReader(io.StringIO(out)))
    if len(rows) != minutes:
        raise ValueError("incomplete PostgreSQL history")
    for i, row in enumerate(rows):
        if int(row["minute"]) != end_minute-minutes+i or min(int(row["cpu"]),int(row["gpu"])) < 0:
            raise ValueError("invalid PostgreSQL minute bins")
    return out, rows


def queue_depth(prometheus, pool, now):
    # The queue snapshot is global on every scheduler. Deduplicate replicas per queue.
    metric = f'atlas_job_queue_depth{{resource_class="{pool}"}}'
    join = " and on(job,instance) "
    healthy = (f"({metric} and (timestamp({metric}) > time()-60))"
               + join + "(up == 1)" + join + "(atlas_observability_up == 1)")
    query = f"sum(max by(queue,resource_class) ({healthy}))"
    url = prometheus.rstrip("/") + "/api/v1/query?" + urlencode({"query":query, "time":now})
    with urlopen(url, timeout=8) as resp:
        body = json.load(resp)
    if body.get("status") != "success" or body["data"]["resultType"] != "vector":
        raise ValueError("Prometheus queue query failed")
    samples = body["data"]["result"]
    if len(samples) != 1:
        raise ValueError("no unambiguous healthy Atlas queue snapshot")
    value = float(samples[0]["value"][1])
    if not math.isfinite(value) or value < 0 or not value.is_integer():
        raise ValueError("invalid queue gauge")
    return int(value)


def scale(context, namespace, pool, desired):
    if not context:
        raise ValueError("--apply requires an explicit --context")
    kubectl = ["kubectl", "--context", context, "-n", namespace, "--request-timeout=10s"]
    name = f"atlas-worker-{pool}"
    hpas = json.loads(run(kubectl+["get", "hpa", "-o", "json"]))
    for hpa in hpas["items"]:
        ref = hpa["spec"]["scaleTargetRef"]
        if ref["kind"].lower() == "deployment" and ref["name"] == name:
            raise ValueError(f"an HPA already controls {name}")
    dep = json.loads(run(kubectl+["get", "deployment", name, "-o", "json"]))
    if dep["spec"]["replicas"] == desired:
        return "already at target"
    return run(kubectl+["scale", "deployment/"+name,
                        "--resource-version="+dep["metadata"]["resourceVersion"],
                        f"--replicas={desired}"]).strip()


def recommend(model, capacity, prometheus, context, namespace, apply):
    now = time.time()
    minute = int(now//60)
    _, rows = history(model.lookback, minute)
    prediction = model.predict([int(r[model.pool]) for r in rows], minute)
    depth = queue_depth(prometheus, model.pool, now)
    desired = target(model.pool, depth, prediction, capacity)
    result = dict(minute=minute, pool=model.pool, backlog=depth, desired=desired,
                  reactive=target(model.pool, depth))
    result[f"arrivals_next_{len(prediction)}m"] = prediction.round(2).tolist()
    if apply:
        if int(time.time()//60) != minute:
            raise ValueError("minute changed during observation; rerun with fresh inputs")
        result["scale"] = scale(context, namespace, model.pool, desired)
    return result
