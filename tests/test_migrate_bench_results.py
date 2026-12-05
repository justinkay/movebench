import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

import migrate_bench_results as migration
from movebench.bench import artifacts, config, planning, results, run_state
from movebench.training import read_checkpoint
from movebench.trajectories import INDIVIDUAL_COL, read_prepared_steps
from scripts.stage_release import stage_release


class MigrateBenchResultsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / "data"
        self.runs = self.root / "results/bench/runs"
        self.runs.mkdir(parents=True)
        self.enterContext(patch("movebench.paths.repo_root", return_value=self.root))
        for study in ("a", "b"):
            source = self.data / "studies" / study
            source.mkdir(parents=True)
            pd.DataFrame({
                "point_id": [80, 20, 70, 10, 60, 30, 50, 40, 90],
                "timestamp": pd.date_range("2020-01-01", periods=9, freq="h"),
                INDIVIDUAL_COL: "001", "location-lat": 0.,
                "location-long": [0, .001, .003, .006, .007, .008, .009, .010, .011],
                "set": ["train"] * 4 + ["test_temporal"] * 4 + ["test_individual"],
            }).to_csv(source / "trajectories.csv", index=False)
            (source / "manifest.json").write_text(json.dumps({"study_id": study}))
        self.layers = self.root / "layers.yaml"
        self.layers.write_text(yaml.safe_dump({
            "layers": ["dem"], "raster_params": {"buffer": {"step_time": "1h"}},
        }))
        self.sampler = self.root / "sampler.yaml"
        self.sampler.write_text(yaml.safe_dump({
            "version": 1, "type": "parametric", "num_candidates": 2, "random_seed": 0,
        }))
        self.enterContext(patch.dict(config.TIMESCALES, {"1h": {
            **config.TIMESCALES["1h"], "layers_config": str(self.layers),
            "sampler_config": str(self.sampler),
        }}))
        recipe = self.root / "recipe.yaml"
        recipe.write_text(yaml.safe_dump({
            "studies": ["a", "b"], "timescales": {"1h": {
                "layers_config": "layers.yaml", "marine_layers_config": "layers.yaml",
            }}, "sampler_config": "sampler.yaml", "splits": ["train", "test_temporal"],
            "raster_revision": 1, "point_revision": 1,
        }))
        self.release = stage_release(
            release="1.0.0", recipe=recipe, input_dir=self.data / "studies", data_root=self.data,
        )
        definition = yaml.safe_load((self.release / "release.yaml").read_text())
        definition["status"] = "final"
        (self.release / "release.yaml").write_text(yaml.safe_dump(definition))
        for study in ("a", "b"):
            steps, _, record = read_prepared_steps(self.release / "studies" / study, timescale="1h")
            for split in record["selected_splits"]:
                rows = steps[steps["set"] == split]
                store = migration.point_store_dir(
                    study_dir=self.data / "studies" / study, split=split,
                    rasters_hash=record["rasters_hash"], sampler_hash=record["sampler_hash"],
                )
                (store / "shared").mkdir(parents=True)
                shared = np.zeros(len(rows), dtype=[
                    ("point_id_start", "i8"), ("point_id_end", "i8"), ("individual_id", "U3"),
                ])
                shared["point_id_start"] = rows["point_id_start"]
                shared["point_id_end"] = rows["point_id_end"]
                shared["individual_id"] = rows[INDIVIDUAL_COL]
                np.save(store / "shared/shared.npy", shared)
                run_state._write_json(store / "manifest.json", {
                    "shared": {"path": "shared/shared.npy"}, "sampler": record["sampler"],
                })
        self.enterContext(patch.object(artifacts, "_study_timescale_readiness", return_value={
            "available_point_splits": ["test_temporal"], "early_stop_point_split": "test_temporal",
            "train_point_ready": True, "point_ready": True,
        }))
        self.enterContext(patch.object(artifacts, "_resolve_artifacts_for_run", return_value={"status": "resolved"}))
        self.mapping = self.root / "mapping.json"

    def planned(self, method, studies=None, **extra):
        experiment = {
            "name": "migration-test", "studies": studies or ["a", "b"], "timescales": ["1h"],
            "covariate_sets": ["all"], "methods": [method], "release": "1.0.0",
            "data_root": str(self.data), **extra,
        }
        return planning.expand_experiment(experiment)

    def old_study(self, run):
        return {**{key: value for key, value in run.items() if key not in {
            "release", "data_root", "input_hash", "run_key",
        }}, "layers_config": str(self.layers), "sampler_config": str(self.sampler)}

    def save_old(self, new, trainer=None):
        old = self.old_study(new)
        old.pop("implementation")
        old_method, (_, executor) = next(
            (key, value) for key, value in migration.METHODS.items() if value[0] == new["method"]
        )
        old.update(method=old_method, executor=f"movebench.bench.executors.{executor}")
        if new.get("shared_training_run"):
            old.update(shared_group_signature="old-group", shared_training_signature="old-training")
            old["shared_studies"] = [self.old_study(study) for study in new["shared_studies"]]
        if trainer:
            old.update(shared_checkpoint_run_key=trainer.name, shared_training_signature="old-training")
        directory = self.runs / planning._run_key(old)
        directory.mkdir()
        run_state._write_json(directory / "resolved_run.json", old)
        summary = {"status": "completed", "best_step": 2, "train_steps": 3,
                   "train_metrics": {"nll": .1}, "eval_metrics": {"nll": .2}}
        metadata = {"method": old_method, "best_step": 2}
        if new.get("shared_training_run"):
            metadata.update(shared_training_signature="old-training", shared_study_ids=["a", "b"],
                            shared_data_study_ids=new.get("shared_data_study_ids", ["a", "b"]),
                            shared_zero_step_studies=new.get("shared_zero_step_studies", []))
            summary.update(metadata)
        if trainer:
            summary["shared_checkpoint_run_key"] = trainer.name
        else:
            torch.save({"state_dict": torch.nn.Linear(2, 3).state_dict(), "meta": metadata},
                       directory / "checkpoint_best.pt")
        run_state._write_json(directory / "training_summary.json", summary)
        (directory / "history.json").write_text('[{"step": 2, "nll": 0.2}]')
        for split in old["evaluation_split_keys"]:
            (directory / "predictions").mkdir(exist_ok=True)
            torch.save({"point_id_start": torch.tensor([10, 60, 30, 50]), "scores": torch.zeros(4, 3, 3)},
                       directory / "predictions" / f"{split}.pt")
            metrics = directory / "final_metrics" / split
            metrics.mkdir(parents=True)
            run_state._write_json(metrics / "summary.json", {"energy_score": 12.5, "n_steps_scored": 4})
            pd.DataFrame({"point_id_start": [10, 60, 30, 50], "energy_score": 12.5}).to_csv(
                metrics / "energy_by_step.csv.gz", index=False,
            )
        return directory

    def prepare(self):
        report = migration.prepare_migration(self.runs, self.data)
        run_state._write_json(self.mapping, report)
        return report

    def test_ordinary_and_shared_results_match_current_plans_without_recomputation(self):
        ordinary = self.planned("issf_linear", ["a"], method_variants={
            "issf_linear": [{"key": "custom", "hparams": {"lr": .0123}}],
        })[0]
        trainer = self.planned("moveformer_full_trainonly")[0]
        predictions = self.planned("moveformer_full_predictonly")
        self.save_old(ordinary)
        old_trainer = self.save_old(trainer)
        for run in predictions:
            self.save_old(run, old_trainer)
        unchanged = {}
        original_weights = {}
        for directory in self.runs.iterdir():
            unchanged[directory.name] = {
                str(path.relative_to(directory)): (path.stat().st_ino, hashlib.sha256(path.read_bytes()).hexdigest())
                for path in directory.rglob("*") if path.is_file()
            }
            if (directory / "checkpoint_best.pt").exists():
                original_weights[directory.name] = torch.load(
                    directory / "checkpoint_best.pt", weights_only=True,
                )["state_dict"]
        report = self.prepare()
        self.assertEqual(report["counts"], {"ready": 4}, report)
        expected = {run["run_key"]: run for run in [ordinary, trainer, *predictions]}
        self.assertEqual({item["destination"]: item["run"] for item in report["runs"]}, expected)
        for item in report["runs"]:
            self.assertNotIn("fit_completed", run_state.load_training_summary(self.runs / item["source"]))
        with patch("movebench.bench.run.run_experiment", side_effect=AssertionError("No training")), \
             patch("movebench.bench.evaluation.runner.evaluate_run_dir", side_effect=AssertionError("No scoring")):
            self.assertEqual(migration.apply_migration(self.mapping), 4)
        records = run_state.load_run_records(list(expected))
        self.assertEqual(len(records), 4)
        self.assertTrue(all(record["status"] == "completed" for record in records.values()))
        frame = results.load_results("migration-test", expanded_experiments=[{
            "experiment": {"name": "migration-test"}, "runs": list(expected.values()),
        }])
        self.assertEqual(len(frame), 3)
        self.assertEqual(frame["energy_score"].tolist(), [12.5] * 3)
        for item in report["runs"]:
            source = self.runs / item["source"]
            target = self.runs / item["destination"]
            self.assertTrue(source.is_dir())
            for name, original in unchanged[item["source"]].items():
                path = source / name
                self.assertEqual((path.stat().st_ino, hashlib.sha256(path.read_bytes()).hexdigest()), original)
                path = target / name
                linked = name.startswith("predictions/")
                self.assertEqual(path.is_symlink(), linked)
                if linked:
                    self.assertEqual(path.resolve(), source / name)
                else:
                    self.assertNotEqual(path.stat().st_ino, original[0])
                if name.startswith(("predictions/", "final_metrics/")) or name == "history.json":
                    self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), original[1])
            if item["source"] in original_weights:
                loaded = read_checkpoint({"checkpoint_path": target / "checkpoint_best.pt",
                                          "training_run_key": item["destination"],
                                          "training_signature": item["run"].get("shared_training_signature")})
                for key, weight in original_weights[item["source"]].items():
                    self.assertTrue(torch.equal(loaded["model_state"][key], weight))
            self.assertNotIn("fit_completed", run_state.load_training_summary(source))
        trainer_key = trainer["run_key"]
        for run in predictions:
            summary = run_state.load_training_summary(self.runs / run["run_key"])
            self.assertEqual(summary["shared_checkpoint_run_key"], trainer_key)
        for item in report["runs"]:
            shutil.rmtree(self.runs / item["destination"])
        for name, files in unchanged.items():
            source = self.runs / name
            self.assertEqual(files, {
                str(path.relative_to(source)): (path.stat().st_ino, hashlib.sha256(path.read_bytes()).hexdigest())
                for path in source.rglob("*") if path.is_file()
            })

    def test_inventory_waits_for_release_and_reports_incomplete_missing_and_active_runs(self):
        source = self.save_old(self.planned("issf_linear", ["a"])[0])
        (self.release / "release.yaml").unlink()
        report = self.prepare()
        self.assertEqual(report["counts"], {"pending_release": 1})
        self.assertIsNone(report["runs"][0]["destination"])
        with self.assertRaisesRegex(ValueError, "no runs ready"):
            migration.apply_migration(self.mapping)
        (source / "predictions/test_temporal.pt").unlink()
        self.assertEqual(self.prepare()["counts"], {"incomplete": 1})
        run_state._write_json(source / "active_run.json", {"pid": 123})
        self.assertEqual(self.prepare()["counts"], {"check_job": 1})
        (source / "active_run.json").unlink()
        (source / "training_summary.json").write_text("invalid JSON")
        self.assertEqual(self.prepare()["saved_status_counts"], {"missing or unreadable": 1})

    def test_different_observation_pairs_are_not_assigned_release_names(self):
        source = self.save_old(self.planned("issf_linear", ["a"])[0])
        shared_path = next((self.data / "studies/a/points/train").rglob("shared.npy"))
        shared = np.load(shared_path)
        shared["point_id_end"][0] += 1
        np.save(shared_path, shared)
        entry = self.prepare()["runs"][0]
        self.assertEqual(entry["status"], "unmatched")
        self.assertIn("changed point_id_end", entry["reason"])
        self.assertTrue(source.exists())

    def test_sampler_rounding_is_allowed_but_changed_values_are_rejected(self):
        self.save_old(self.planned("issf_linear", ["a"])[0])
        manifest_path = next((self.data / "studies/a/points/train").rglob("manifest.json"))
        original = manifest_path.read_text()
        manifest = json.loads(original)
        sampler = manifest["sampler"]
        for name in ("gamma", "vonmises"):
            if sampler[name]["used"]:
                sampler[name]["params"] = [
                    value * (1 + 1e-12) + 1e-13 for value in sampler[name]["params"]
                ]
        sampler["max_step_len_m_train"] *= 1 + 1e-12
        run_state._write_json(manifest_path, manifest)
        self.assertEqual(self.prepare()["counts"], {"ready": 1})
        for key in ("gamma", "vonmises", "max_step_len_m_train", "num_candidates"):
            with self.subTest(changed=key):
                manifest = json.loads(original)
                sampler = manifest["sampler"]
                if key in {"gamma", "vonmises"}:
                    if sampler[key]["used"]:
                        sampler[key]["params"][0] *= 1.01
                    else:
                        sampler[key]["used"] = True
                else:
                    sampler[key] += 1
                run_state._write_json(manifest_path, manifest)
                entry = self.prepare()["runs"][0]
                self.assertEqual(entry["status"], "unmatched")
                self.assertIn("changed fitted sampler", entry["reason"])

    def test_shared_trainer_keeps_studies_that_had_no_training_examples(self):
        source = self.data / "studies/b"
        observations = pd.read_csv(source / "trajectories.csv", dtype={INDIVIDUAL_COL: str})
        observations["timestamp"] = pd.date_range("2020-01-01", periods=9, freq="D")
        observations.to_csv(source / "trajectories.csv", index=False)
        shutil.copyfile(source / "trajectories.csv", self.release / "studies/b/trajectories.csv")
        shutil.rmtree(source / "points")
        manifest_path = self.release / "studies/b/manifest.json"
        manifest = run_state._load_json(manifest_path)
        manifest["preparation"]["1h"] = {"status": "unsupported", "reason": "No hourly steps"}
        run_state._write_json(manifest_path, manifest)
        readiness = artifacts._study_timescale_readiness.return_value
        empty = {**readiness, "available_point_splits": [], "early_stop_point_split": None,
                 "train_point_ready": False, "point_ready": False, "train_steps_empty": True,
                 "point_blocked_reasons": ["train split has zero usable 1h steps"]}
        with patch.object(artifacts, "_study_timescale_readiness", side_effect=(readiness, empty)):
            expected = self.planned("moveformer_full_trainonly")[0]
        self.save_old(expected)
        report = self.prepare()
        self.assertEqual(report["counts"], {"ready": 1}, report)
        self.assertEqual(report["runs"][0]["run"], expected)
        migration.apply_migration(self.mapping)
        checkpoint = read_checkpoint({
            "checkpoint_path": self.runs / expected["run_key"] / "checkpoint_best.pt",
            "training_run_key": expected["run_key"], "training_signature": expected["shared_training_signature"],
        })
        self.assertEqual(checkpoint["model_metadata"]["shared_study_ids"], ["a", "b"])
        self.assertEqual(checkpoint["model_metadata"]["shared_data_study_ids"], ["a"])

    def test_changed_configuration_is_not_matched_by_directory_name_alone(self):
        self.save_old(self.planned("issf_linear", ["a"])[0])
        saved = self.release / "layers-1h.yaml"
        definition = yaml.safe_load(saved.read_text())
        definition["chip_groups"] = {"example": {"layers": ["dem"], "target_scale_m": 12}}
        saved.write_text(yaml.safe_dump(definition))
        entry = self.prepare()["runs"][0]
        self.assertEqual(entry["status"], "unmatched")
        self.assertIn("configuration contents", entry["reason"])

    def test_invalid_checkpoint_stops_before_any_source_is_changed(self):
        source = self.save_old(self.planned("issf_linear", ["a"])[0])
        checkpoint = torch.load(source / "checkpoint_best.pt", weights_only=True)
        checkpoint["meta"]["best_step"] = 1
        torch.save(checkpoint, source / "checkpoint_best.pt")
        original = {path.name: path.read_bytes() for path in source.iterdir() if path.is_file()}
        report = self.prepare()
        with self.assertRaisesRegex(ValueError, "disagree on best_step"):
            migration.apply_migration(self.mapping)
        self.assertEqual(original, {path.name: path.read_bytes() for path in source.iterdir() if path.is_file()})
        target = self.runs / report["runs"][0]["destination"]
        self.assertFalse((target / "training_summary.json").exists())

    def test_missing_shared_training_run_and_destination_collisions_are_reported(self):
        trainer = self.save_old(self.planned("moveformer_full_trainonly")[0])
        for run in self.planned("moveformer_full_predictonly"):
            self.save_old(run, trainer)
        shutil.copytree(trainer, trainer.with_name(trainer.name + "-duplicate"))
        report = self.prepare()
        self.assertEqual(report["counts"], {"unmatched": 4})
        shutil.rmtree(trainer)
        shutil.rmtree(trainer.with_name(trainer.name + "-duplicate"))
        report = self.prepare()
        self.assertEqual(report["counts"], {"unmatched": 2})
        self.assertTrue(all("Shared training run" in entry["reason"] for entry in report["runs"]))

    def test_apply_rechecks_activity_changes_and_existing_destinations(self):
        source = self.save_old(self.planned("issf_linear", ["a"])[0])
        report = self.prepare()
        run_state._write_json(source / "active_run.json", {"pid": 123})
        with self.assertRaisesRegex(ValueError, "active-run marker"):
            migration.apply_migration(self.mapping)
        (source / "active_run.json").unlink()
        target = self.runs / report["runs"][0]["destination"]
        target.mkdir()
        with self.assertRaises(FileExistsError):
            migration.apply_migration(self.mapping)
        target.rmdir()
        (source / "training_summary.json").write_text('{}')
        with self.assertRaisesRegex(ValueError, "Run changed"):
            migration.apply_migration(self.mapping)
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
