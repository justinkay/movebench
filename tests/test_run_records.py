import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from movebench import paths
from movebench.bench import artifacts, report, results, run, run_state, summary


class RunRecordsTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("MOVEBENCH_RESULTS_ROOT", None)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(patch("movebench.paths.repo_root", return_value=Path(directory.name)))

    def write_run(self, key, *, status="completed", splits=("test_temporal",)):
        payload = {
            "run_key": key, "study_id": "study", "timescale": "1d",
            "release": None, "data_root": "/data/fixture",
            "method": "issf_linear", "method_variant": "small", "covariate_set": "all",
            "seed": 3, "geometry": "local-v2", "evaluation_split_keys": list(splits),
        }
        directory = run_state.run_dir(key)
        directory.mkdir(parents=True)
        (directory / "resolved_run.json").write_text(json.dumps(payload))
        (directory / "training_summary.json").write_text(json.dumps({
            "status": status, "fit_completed": True, "reason": "example failure",
        }))
        (directory / "predictions").mkdir()
        for split in splits:
            (directory / "predictions" / f"{split}.pt").touch()
            metrics = directory / "final_metrics" / split
            metrics.mkdir(parents=True)
            (metrics / "energy_by_step.csv.gz").touch()
            (metrics / "summary.json").write_text(json.dumps({
                "energy_score": 1.25, "accuracy": 2.0, "calibration": 0.75,
                "n_steps_scored": 10, "n_steps_excluded_out_of_support": 2,
            }))
        return payload

    def test_existing_runs_reports_and_shared_checkpoints_follow_results_root(self):
        payload = self.write_run("saved")
        trainer = self.write_run("trainer", splits=())
        trainer.update(evaluates=False, shared_training_signature="trained")
        trainer_dir = run_state.run_dir("trainer")
        (trainer_dir / "resolved_run.json").write_text(json.dumps(trainer))
        (trainer_dir / "checkpoint_best.pt").touch()

        selected = paths.repo_root() / "external-results"
        (paths.repo_root() / "results").rename(selected)
        os.environ["MOVEBENCH_RESULTS_ROOT"] = str(selected)

        records = run_state.load_run_records(["saved", "trainer"])
        self.assertEqual({key: record["status"] for key, record in records.items()}, {
            "saved": "completed", "trainer": "completed",
        })
        frame = results.load_results("example", expanded_experiments=[{
            "experiment": {"name": "example"}, "runs": [payload],
        }])
        self.assertEqual(frame["run_dir"].tolist(), [str(selected / "bench/runs/saved")])
        self.assertEqual(frame["energy_score"].tolist(), [1.25])
        summaries, missing = report._final_summaries("saved", ["test_temporal"])
        self.assertEqual(missing, [])
        self.assertEqual(summaries["test_temporal"]["energy_score"], 1.25)
        self.assertEqual(report._report_root(), selected / "bench/report")

        checkpoint = artifacts._resolve_shared_checkpoint({
            "shared_checkpoint_run_key": "trainer", "shared_training_signature": "trained",
        })
        self.assertEqual(checkpoint["status"], "resolved")
        self.assertEqual(checkpoint["shared_checkpoint_path"], selected / "bench/runs/trainer/checkpoint_best.pt")
        self.assertFalse((paths.repo_root() / "results").exists())

    def test_status_and_failure_reasons_survive_the_record_shape_change(self):
        expected = {
            "completed": ("completed", None),
            "blocked": ("blocked", None),
            "failed": ("failed", "example failure"),
            "interrupted": ("failed", "example failure"),
            "running": ("failed", "stale interrupted run"),
        }
        for status in expected:
            self.write_run(status, status=status)
        self.write_run("live", status="failed")
        self.write_run("unreadable")
        (run_state.run_dir("unreadable") / "resolved_run.json").write_text("bad json")
        with run_state.active_run(run_state.run_dir("live")):
            records = run_state.load_run_records([*expected, "live", "missing", "unreadable"])
        expected["live"] = ("running", None)
        self.assertEqual(set(records), set(expected))
        for key, (status, reason) in expected.items():
            with self.subTest(key=key):
                self.assertEqual(set(records[key]), {"status", "failure_reason", "metrics"})
                self.assertEqual(records[key]["status"], status)
                self.assertEqual(records[key]["failure_reason"], reason)
                self.assertEqual(summary._classify_latest_status(records[key]), (status, None))
        self.assertEqual(summary._failed_reason(records["failed"]), "example failure")
        self.assertEqual(summary._failed_reason(records["running"]), "stale interrupted run")

    def test_split_keys_and_public_frame_values_types_and_order(self):
        payload = self.write_run("example", splits=("test_temporal", "test-temporal"))
        path = run_state.run_dir("example") / "final_metrics/test_temporal/summary.json"
        metrics = json.loads(path.read_text())
        metrics["energy_score"] = 2.5
        path.write_text(json.dumps(metrics))
        records = run_state.load_run_records(["example"])
        self.assertEqual(set(records["example"]["metrics"]), {"test-temporal", "test_temporal"})
        self.assertIsInstance(records["example"]["metrics"]["test_temporal"]["n_steps_scored"], int)
        frame = results.load_results(
            ["main_results", "covariate_comparison"],
            latest_run_records=records,
            expanded_experiments=[
                {"experiment": {"name": name}, "runs": [payload]}
                for name in ("main_results", "covariate_comparison")
            ],
        )
        expected = pd.DataFrame([
            {
                "experiment_name": "main_results",
                "experiment_names": ("main_results", "covariate_comparison"),
                "run_key": "example", "run_id": "example", "run_status": "completed",
                "run_dir": str(run_state.run_dir("example")),
                "release": None, "data_root": "/data/fixture",
                "study_id": "study", "timescale": "1d", "method": "issf_linear",
                "method_variant": "small", "covariate_set": "all", "seed": 3,
                "geometry": "local-v2", "split_key": split, "energy_score": score,
                "accuracy": 2.0, "calibration": 0.75, "n_steps_scored": 10.0,
                "n_steps_excluded_out_of_support": 2.0,
            }
            for split, score in (("test-temporal", 1.25), ("test_temporal", 2.5))
        ])
        pd.testing.assert_frame_equal(frame, expected)

    def test_missing_unreadable_and_unscored_summaries(self):
        payload = self.write_run("summaries", splits=("scored", "unreadable", "unscored"))
        metrics_dir = run_state.run_dir("summaries") / "final_metrics"
        (metrics_dir / "unreadable/summary.json").write_text("bad json")
        (metrics_dir / "unscored/summary.json").write_text(json.dumps({
            "energy_score": None, "accuracy": None, "calibration": None,
            "n_steps_scored": 0,
        }))
        records = run_state.load_run_records(["summaries"])
        self.assertEqual(records["summaries"]["status"], "completed")
        self.assertEqual(set(records["summaries"]["metrics"]), {"scored", "unscored"})
        frame = results.load_results(
            "main_results", latest_run_records=records,
            expanded_experiments=[{"experiment": {"name": "main_results"}, "runs": [payload]}],
        )
        self.assertEqual(frame["split_key"].tolist(), ["scored"])
        (metrics_dir / "scored/summary.json").unlink()
        record = run_state.load_run_records(["summaries"])["summaries"]
        self.assertEqual(set(record["metrics"]), {"unscored"})
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["failure_reason"], "missing final_metrics/scored/summary.json")

    def test_numeric_conversion_belongs_to_result_construction(self):
        payload = self.write_run("damaged")
        path = run_state.run_dir("damaged") / "final_metrics/test_temporal/summary.json"
        expanded = [{"experiment": {"name": "main_results"}, "runs": [payload]}]
        path.write_text(json.dumps({"energy_score": "bad"}))
        records = run_state.load_run_records(["damaged"])
        self.assertEqual(records["damaged"]["status"], "completed")
        with self.assertRaises(ValueError):
            results.load_results("main_results", latest_run_records=records, expanded_experiments=expanded)
        path.write_text(json.dumps({"energy_score": "1.25"}))
        frame = results.load_results(
            "main_results", latest_run_records=run_state.load_run_records(["damaged"]),
            expanded_experiments=expanded,
        )
        self.assertEqual(frame.loc[0, "energy_score"], 1.25)
        self.assertTrue(pd.isna(frame.loc[0, "accuracy"]))
        self.assertTrue(pd.isna(frame.loc[0, "n_steps_scored"]))

    def test_report_preserves_missing_identity_and_checks_energy_rows(self):
        recorded = self.write_run("recorded")
        records = run_state.load_run_records(["recorded", "pending"])
        pending = {**recorded, "run_key": "pending"}
        (run_state.run_dir("recorded") / "final_metrics/test_temporal/energy_by_step.csv.gz").unlink()
        entries, completed, missing = report._planned_run_entries(
            {"recorded": recorded, "pending": pending}, latest_run_records=records,
        )
        self.assertEqual([entry["run_key"] for entry in entries], ["pending", "recorded"])
        self.assertEqual([entry["run_id"] for entry in entries], ["", "recorded"])
        self.assertEqual(entries[0]["latest_status"], "pending")
        self.assertEqual(completed[0]["missing_final_metrics_splits"], ["test_temporal"])
        self.assertEqual(missing[0]["split_key"], "test_temporal")

    def test_pending_selection_uses_direct_failure_reason_to_clear_stale_marker(self):
        payload = self.write_run("stale", status="running")
        marker = run_state.run_dir("stale") / "active_run.json"
        marker.write_text(json.dumps({"pid": 0}))
        with (
            patch.object(run.bench_planning, "load_experiment", return_value={"blocked": []}),
            patch.object(run.bench_planning, "expand_experiment", return_value=[payload]),
        ):
            pending = run.resolve_pending_runs("unused")
        self.assertEqual(pending["pending_runs"], [payload])
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
