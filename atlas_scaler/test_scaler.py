import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import live
from .model import Forecaster, HORIZON
from .policy import target
from .replay import forecasts, read_trace, replay, synthetic


class ForecastTests(unittest.TestCase):
    def test_fit_save_load_and_training_boundary(self):
        _, data = synthetic("periodic", 3, 260)
        history = data["cpu"]
        model = Forecaster.fit(history[:200], 500, "cpu")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"model.json"
            model.save(path)
            loaded = Forecaster.load(path)
            np.testing.assert_allclose(loaded.predict(history[:200],700),
                                       model.predict(history[:200],700))
        with self.assertRaises(ValueError):
            model.predict(history[:199],699)

    def test_no_future_leakage_at_decision_time(self):
        _, data = synthetic("surprise", 5, 240)
        series = data["cpu"]
        first, _ = forecasts(series[:200], series[200:], 0, "cpu")
        changed, _ = forecasts(series[:200], series[200:209]+[1000]*31, 0, "cpu")
        np.testing.assert_array_equal(first[:10], changed[:10])

    def test_trace_requires_contiguous_minutes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"bad.csv"
            path.write_text("minute,cpu,gpu\n20,0,1\n22,1,0\n")
            with self.assertRaises(ValueError):
                read_trace(path)


class ReplayTests(unittest.TestCase):
    def test_matched_spend_partial_blocks_and_flow_conservation(self):
        arrivals = [90, 1, 13]*55
        for pool, budget in [("cpu",210),("gpu",100)]:
            for forecast in [None, [[15]*HORIZON]*len(arrivals)]:
                out = replay(arrivals, forecast, pool, 7, 2, budget)
                self.assertEqual(out["worker_minutes"], 2*budget + 45*budget//60)
                self.assertEqual(out["completed"]+out["final_backlog"], sum(arrivals))
                self.assertLessEqual(out["ready_minutes"], out["worker_minutes"])

    def test_startup_billed_before_service(self):
        out = replay([100]*3, [[100]*3]*3, "cpu", 10, 2, None)
        self.assertEqual(out["ready_minutes"], 2+2+10)
        self.assertEqual(out["worker_minutes"], 10+13+16)
        self.assertEqual(out["final_backlog"], 160)

    def test_reactive_matches_threshold_and_bounds(self):
        self.assertEqual(target("cpu", 0), 2)
        self.assertEqual(target("gpu", 17), 3)
        self.assertEqual(target("gpu", 10000), 8)


class AdapterTests(unittest.TestCase):
    @patch("atlas_scaler.live.run", return_value="minute,cpu,gpu\n20,0,1\n21,3,0\n")
    def test_history_roundtrip(self, run):
        out, rows = live.history(2,22)
        self.assertEqual(rows[-1]["cpu"], "3")
        self.assertIn("end_minute=22", run.call_args.args[0])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"export.csv"
            path.write_text(out)
            self.assertEqual(read_trace(path), (20, {"cpu":[0,3],"gpu":[1,0]}))

    def test_empty_prometheus_vector_is_unknown(self):
        raw = json.dumps({"status":"success","data":{"resultType":"vector","result":[]}}).encode()
        with patch("atlas_scaler.live.urlopen", return_value=io.BytesIO(raw)):
            with self.assertRaises(ValueError):
                live.queue_depth("http://localhost", "cpu", 60)

    @patch("atlas_scaler.live.run")
    def test_apply_rejects_existing_hpa(self, run):
        ref = {"kind":"Deployment","name":"atlas-worker-cpu"}
        run.return_value = json.dumps({"items":[{"spec":{"scaleTargetRef":ref}}]})
        with self.assertRaisesRegex(ValueError, "HPA already controls"):
            live.scale("test","default","cpu",4)
        self.assertEqual(run.call_count, 1)

    @patch("atlas_scaler.live.run")
    def test_apply_uses_observed_resource_version(self, run):
        run.side_effect = ['{"items":[]}', '{"spec":{"replicas":3},"metadata":{"resourceVersion":"17"}}',
                           subprocess.CalledProcessError(1, "kubectl", stderr="Conflict")]
        with self.assertRaises(subprocess.CalledProcessError):
            live.scale("test","default","cpu",4)
        self.assertIn("--resource-version=17", run.call_args.args[0])
        self.assertIn("deployment/atlas-worker-cpu", run.call_args.args[0])

    @patch("atlas_scaler.live.scale")
    @patch("atlas_scaler.live.queue_depth", return_value=0)
    @patch("atlas_scaler.live.history")
    def test_observe_uses_model_pool_and_never_writes(self, history, depth, scale):
        history.return_value = ("", [{"cpu":"0","gpu":"5"}]*65)
        model = Forecaster.fit([5]*150, 0, "gpu")
        result = live.recommend(model, 5, "http://localhost", None, "default", False)
        self.assertEqual(result["arrivals_next_3m"], [5,5,5])
        self.assertEqual(result["desired"], 1)
        self.assertEqual(depth.call_args.args[1], "gpu")
        scale.assert_not_called()
