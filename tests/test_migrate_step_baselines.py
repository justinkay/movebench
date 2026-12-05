import hashlib
import json
import math
import unittest
from unittest.mock import patch

import pandas as pd

import migrate_step_baselines as migration
import test_step_baselines
from movebench.bench import artifacts, planning, report, results, run, run_state
from scripts import export_baseline_scores


class MigrateStepBaselinesTest(unittest.TestCase):
    def setUp(self):
        self.fixture = test_step_baselines.StepBaselinesTest()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.root = self.fixture.root
        self.runs = self.root / "results/bench/runs"
        self.mapping = self.root / "mapping.json"
        manifest_path = self.fixture.study.manifest_path
        manifest = json.loads(manifest_path.read_text())
        manifest["preparation"]["1h"]["input_hash"] = "fixture-inputs"
        manifest_path.write_text(json.dumps(manifest))

    def save_old(self, payload, *, splits=None):
        old = {**payload, "artifact_requirement": "points"}
        if splits is not None:
            old["evaluation_split_keys"] = splits
        old["run_key"] = planning._run_key(old)
        self.assertEqual(run.execute_run_payload(old)["status"], "completed")
        directory = run_state.run_dir(old["run_key"])
        run._write_json(directory / "history.json", {"run_key": old["run_key"]})
        return directory

    def prepare(self, payloads):
        mapping = migration.prepare_migration(self.runs, payloads)
        run._write_json(self.mapping, mapping)
        return mapping

    def test_migration_preserves_files_and_is_discovered_resolved_reported_repaired_and_exported(self):
        experiment = self.fixture.experiment()
        planned = planning.expand_experiment(experiment)
        originals = {}
        for payload in planned:
            directory = self.save_old(payload)
            originals[payload["run_key"]] = {
                str(path.relative_to(directory)): (path.stat().st_ino, path.read_bytes())
                for path in directory.rglob("*") if path.is_file()
                and path.name not in {"resolved_run.json", "history.json"}
            }
        mapping = self.prepare(planned)
        self.assertEqual(len(mapping["runs"]), 2)
        with patch.object(run, "_predict_and_score", side_effect=AssertionError("recomputed scores")):
            migration.apply_migration(self.mapping)
        for entry in mapping["runs"]:
            self.assertFalse((self.runs / entry["source"]).exists())
            directory = self.runs / entry["destination"]
            for name, (inode, contents) in originals[entry["destination"]].items():
                self.assertEqual((directory / name).stat().st_ino, inode)
                self.assertEqual((directory / name).read_bytes(), contents)
            self.assertEqual(json.loads((directory / "history.json").read_text())["run_key"], entry["destination"])
            saved = json.loads((directory / "resolved_run.json").read_text())
            self.assertEqual(artifacts._resolve_artifacts_for_run(saved)["status"], "resolved")
            self.assertEqual(run_state._load_run_record(entry["destination"])["status"], "completed")
        expanded = [{"experiment": experiment, "runs": planned}]
        frame = results.load_results("step-baselines", expanded_experiments=expanded)
        self.assertEqual(set(frame.run_key), set(originals))
        with (
            patch.object(export_baseline_scores.bench_results, "load_results", return_value=frame),
            patch.object(export_baseline_scores, "build_study_groups", return_value=pd.DataFrame([{
                "study_id": "fixture", "study_species": "Fixture", "high_level_group": "Birds",
                "median_max_displacement_km": 10., "distance_bin": "short", "panel": "Short",
            }])),
        ):
            path = export_baseline_scores.export_baseline_scores(
                release="1.0.0", data_root=self.root, output=self.root / "scores.csv",
            )
        self.assertEqual(set(pd.read_csv(path).run_key), set(originals))
        for payload in planned:
            (run_state.run_dir(payload["run_key"]) / "final_metrics/test_temporal/summary.json").unlink()
        _, repaired, errors = report._refresh_final_metrics(
            {payload["run_key"]: payload for payload in planned},
            latest_run_records=run_state.load_run_records(list(originals)),
            refresh_metrics=False, allow_metric_repair=True,
        )
        self.assertEqual(set(repaired), set(originals))
        self.assertEqual(errors, [])
        refreshed = results.load_results("step-baselines", expanded_experiments=expanded)
        pd.testing.assert_frame_equal(frame, refreshed)

    def test_collision_active_and_changed_input_guards(self):
        payload = planning.expand_experiment(self.fixture.experiment(methods=["baseline_nomove"]))[0]
        source = self.save_old(payload)
        destination = self.runs / payload["run_key"]
        destination.mkdir()
        with self.assertRaisesRegex(ValueError, "collision"):
            self.prepare([payload])
        destination.rmdir()
        (source / "active_run.json").write_text("{}")
        self.assertEqual(self.prepare([payload])["runs"], [])
        (source / "active_run.json").unlink()
        self.prepare([payload])
        (source / "history.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Source changed"):
            migration.apply_migration(self.mapping)
        self.assertTrue(source.exists())
        self.assertFalse(destination.exists())
        with self.assertRaisesRegex(ValueError, "No equivalent"):
            self.prepare([{**payload, "input_hash": "different"}])
        metrics_path = source / "final_metrics/test_temporal/summary.json"
        metrics = json.loads(metrics_path.read_text())
        metrics["support_buffer_m"] *= 2
        run._write_json(metrics_path, metrics)
        with self.assertRaisesRegex(ValueError, "Changed scoring support"):
            self.prepare([payload])

    def test_added_evaluation_split_is_scored_before_destination_is_completed(self):
        study = self.fixture.study
        manifest = json.loads(study.manifest_path.read_text())
        record = manifest["preparation"]["1h"]
        steps_path = study.study_dir / record["examples"]
        rows = pd.read_csv(steps_path)
        extra = rows.loc[rows["set"] == "test_temporal"].iloc[:1].copy()
        extra["set"], extra["point_id_start"], extra["point_id_end"] = "test_individual", 40, 90
        pd.concat([rows, extra]).to_csv(steps_path, index=False)
        record["examples_sha256"] = hashlib.sha256(steps_path.read_bytes()).hexdigest()
        record["split_counts"]["test_individual"] = 1
        study.manifest_path.write_text(json.dumps(manifest))
        payload = planning.expand_experiment(self.fixture.experiment(methods=["baseline_nomove"]))[0]
        source = self.save_old(payload, splits=["test_temporal"])
        # The existing split has no dependency on the newly available point store.
        existing = (source / "predictions/test_temporal.pt").read_bytes()
        mapping = self.prepare([payload])
        self.assertEqual(mapping["runs"][0]["additional_splits"], ["test_individual"])
        with patch.object(run, "_predict_and_score", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                migration.apply_migration(self.mapping)
        self.assertFalse((self.runs / payload["run_key"]).exists())
        self.assertEqual((source / "predictions/test_temporal.pt").read_bytes(), existing)
        migration.apply_migration(self.mapping)
        destination = self.runs / payload["run_key"]
        self.assertEqual(run_state._load_run_record(payload["run_key"])["status"], "completed")
        self.assertEqual((destination / "predictions/test_temporal.pt").read_bytes(), existing)
        self.assertEqual(json.loads((destination / "final_metrics/test_individual/summary.json").read_text())["n_steps_scored"], 1)

    def test_existing_release_rounding_is_recorded_and_population_is_checked(self):
        payload = planning.expand_experiment(self.fixture.experiment(methods=["baseline_nomove"]))[0]
        source = self.save_old(payload)
        metrics_path = source / "final_metrics/test_temporal/summary.json"
        metrics = json.loads(metrics_path.read_text())
        metrics["support_buffer_m"] = math.nextafter(metrics["support_buffer_m"], math.inf)
        run._write_json(metrics_path, metrics)
        entry = self.prepare([payload])["runs"][0]
        self.assertEqual(entry["existing_rounding"][0]["field"], "support_buffer_m")
        energy_path = source / "final_metrics/test_temporal/energy_by_step.csv.gz"
        pd.read_csv(energy_path).iloc[:1].to_csv(energy_path, index=False)
        with self.assertRaisesRegex(ValueError, "Changed support exclusions"):
            self.prepare([payload])


if __name__ == "__main__":
    unittest.main()
