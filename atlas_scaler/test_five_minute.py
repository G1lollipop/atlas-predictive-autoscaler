import csv
import hashlib
import importlib.util
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import azure, five_minute, live
from .budget_study import CANDIDATES, select
from .five_minute import NHITSForecaster, benchmark, rolling_history
from .policy import target
from .replay import read_trace, replay


class AzureTests(unittest.TestCase):
    def test_import_orders_days_and_keeps_only_fixed_cohort(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "fixture.tar.xz"
            with tarfile.open(archive, "w:xz") as tar:
                for day in range(14, 0, -1):
                    stream = io.StringIO()
                    writer = csv.writer(stream)
                    writer.writerow(["HashOwner", "HashApp", "HashFunction", "Trigger",
                                     *range(1, 1441)])
                    for app, number in [("00abc", day), ("ee123", 300), ("00def", 2)]:
                        writer.writerow(["owner", app, "fn", "http", number, *([0] * 1439)])
                    body = stream.getvalue().encode("utf-8-sig")
                    member = tarfile.TarInfo(f"raw/invocations_per_function_md.anon.d{day:02}.csv")
                    member.size = len(body)
                    tar.addfile(member, io.BytesIO(body))
            output = Path(folder) / "trace.csv"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                azure.export_azure(archive, output)
            with patch.object(azure, "ARCHIVE_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest()):
                azure.export_azure(archive, output)
            start, data = read_trace(output)
            self.assertEqual(start, 0)
            self.assertEqual(len(data["cpu"]), 20160)
            self.assertEqual(data["cpu"][::1440], list(range(3, 17)))
            self.assertEqual(sum(data["cpu"]), sum(range(3, 17)))
            self.assertEqual(sum(data["gpu"]), 0)


class FiveMinuteTests(unittest.TestCase):
    def test_pacing_limits_early_spend_and_bills_partial_blocks(self):
        arrivals = [100] * 61
        forecasts = [[1000] * 5] * 61
        paced = replay(arrivals, forecasts, "cpu", 1, 0, 210, burst_credit=6)
        plain = replay(arrivals, forecasts, "cpu", 1, 0, 210)
        self.assertEqual(paced["worker_minutes"], 213)
        self.assertEqual(paced["final_backlog"] + paced["completed"], sum(arrivals))
        self.assertGreater(paced["queue_job_minutes"], plain["queue_job_minutes"])
        # A full block starts with floor(210/60) + 6 credits. With no startup
        # delay, these nine ready workers leave exactly one job in the queue.
        first = replay([10] + [0]*59, forecasts[:60], "cpu", 1, 0, 210, burst_credit=6)
        self.assertEqual(first["queue_job_minutes"], 1)

    def test_steady_baseline_and_selection_tie_break(self):
        result = replay([4] * 60, None, "cpu", 1, 0, 210, steady=True)
        self.assertEqual(result["worker_minutes"], 210)
        self.assertEqual(result["queue_job_minutes"], sum(range(1, 31)))
        rows = {name: {"queue_job_minutes": 5} for name in CANDIDATES}
        self.assertEqual(select({"budgets": {210: rows}})[210], "steady")
        rows["paced_ma"]["queue_job_minutes"] = 4
        self.assertEqual(select({"budgets": {210: rows}})[210], "paced_ma")

    def test_rolling_windows_stop_before_each_decision(self):
        data = np.arange(200)
        expected = rolling_history(data, 120).copy()
        self.assertEqual(expected.shape, (80, 60))
        np.testing.assert_array_equal(expected[:, -1], np.arange(119, 199))
        data[147:] = 10000
        np.testing.assert_array_equal(rolling_history(data, 120)[:28], expected[:28])
        self.assertEqual(target("cpu", 50, [10] * 5, 5), 4)

    def test_holdout_spike_never_changes_capacity_or_first_forecast(self):
        with tempfile.TemporaryDirectory() as folder:
            trace = Path(folder) / "trace.csv"
            arrivals = [3] * 150 + [100] + [0] * 79
            trace.write_text("minute,cpu,gpu\n" + "".join(
                f"{i},{value},0\n" for i, value in enumerate(arrivals)))
            with patch.object(five_minute, "replay", wraps=five_minute.replay) as simulate:
                result = benchmark(trace, "cpu", 80, None, 210, 2, baselines_only=True)
            moving = simulate.call_args_list[1].args[1]
            np.testing.assert_array_equal(moving[0], [3] * 5)
            np.testing.assert_allclose(moving[1], [(14*3 + 100) / 15] * 5)
            self.assertEqual(result["capacity"], 1)
            for row in result["equal_spend"].values():
                self.assertEqual(row["worker_minutes"], 280)
                self.assertEqual(row["completed"] + row["final_backlog"], 100)

    @unittest.skipUnless(importlib.util.find_spec("neuralforecast"), "requires NeuralForecast")
    def test_nixtla_training_batched_inference_and_live_reload(self):
        train = np.arange(220) % 40
        with patch.object(five_minute, "TRAIN_STEPS", 2):
            model = NHITSForecaster.fit(train, 10, "cpu")
        windows = rolling_history(np.r_[train, [123, 456]], len(train))
        forecast = model.predict_windows(windows, 230)
        self.assertEqual(forecast.shape, (2, 5))
        np.testing.assert_allclose(forecast[1], model.predict(np.r_[train, 123], 231),
                                   rtol=1e-4, atol=1e-4)
        for flat in (0, 25):
            constant = np.full((1, 60), flat)
            np.testing.assert_allclose(model.predict(constant[0], 230),
                                       model.predict_windows(constant, 230)[0], atol=1e-4)
        with self.assertRaises(ValueError):
            model.predict(train, 229)
        with tempfile.TemporaryDirectory() as folder:
            model.save(folder)
            restored = NHITSForecaster.load(folder)
            rows = [{"cpu": n} for n in train[-60:]]
            with patch.object(live, "history", return_value=("", rows)) as observe, \
                    patch.object(live, "queue_depth", return_value=20), \
                    patch.object(live.time, "time", return_value=230 * 60):
                result = live.recommend(restored, 10, "", None, "default", False)
            observe.assert_called_once_with(60, 230)
            np.testing.assert_allclose(result["arrivals_next_5m"], forecast[0], atol=0.006)


if __name__ == "__main__":
    unittest.main()
