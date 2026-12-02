import copy
import json
import os
import shutil
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from movebench.bench import artifacts, config, planning, report, results, run, run_state, summary
from movebench.bench.evaluation import runner as evaluation
from movebench.datasets import steps
from movebench.datasets.types import DataSplit
from movebench.features import points
from movebench.models import baselines
import test_public_loaders


class StepBaselinesTest(unittest.TestCase):
    def setUp(self):
        fixture = test_public_loaders.PublicCandidateLoaderTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture
        self.study = fixture.study
        self.root = fixture.fixture.root
        definition = fixture.fixture.definition
        definition["timescales"]["1h"]["marine_layers_config"] = "layers.yaml"
        fixture.fixture._write_definition()
        config.resolve_timescale.cache_clear()
        self.addCleanup(config.resolve_timescale.cache_clear)
        self.addCleanup(artifacts._train_step_count.cache_clear)
        self.enterContext(patch("movebench.paths.repo_root", return_value=self.root))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("SLURM_JOB_ID", None)

    def experiment(self, **changes):
        return {
            "name": "step-baselines", "release": "1.0.0", "data_root": str(self.root),
            "studies": ["fixture"], "timescales": ["1h"], "covariate_sets": ["all"],
            "methods": ["baseline_nomove", "baseline_randomwalk"], **changes,
        }

    def forbid_environment(self):
        for target in (
            "movebench.bench.artifacts._point_store_state",
            "movebench.bench.artifacts._deepssf_cache_state",
            "movebench.bench.artifacts._alphaearth_tile_state",
            "movebench.bench.artifacts.load_points_normalization_mean_std",
            "movebench.datasets.rasters.RasterDataset",
            "movebench.datasets.step_candidates.PointStoreReader",
        ):
            self.enterContext(patch(target, side_effect=AssertionError(target)))

    def test_plan_execute_report_and_repair_without_environmental_inputs(self):
        shutil.rmtree(self.study.study_dir / "points")
        self.forbid_environment()
        for target in ("build_train_sampler", "training_steps"):
            self.enterContext(patch.object(steps, target, side_effect=AssertionError("released sampler refit")))
        experiment = self.experiment()
        planned = planning.expand_experiment(experiment)
        self.assertEqual(len(planned), 2, experiment["blocked"])
        for payload in planned:
            resolved = artifacts._resolve_artifacts_for_run(payload)
            self.assertEqual(resolved["splits"]["train"].inputs["kind"], "steps")
            self.assertNotIn("point_stores", resolved["splits"]["train"].inputs)
            self.assertEqual(run.execute_run_payload(payload)["status"], "completed")
            directory = run_state.run_dir(payload["run_key"])
            prediction_path = directory / "predictions/test_temporal.pt"
            saved = prediction_path.read_bytes()
            prediction = torch.load(prediction_path, weights_only=True)
            self.assertEqual(prediction["point_id_start"].tolist(), [60, 30, 50])
            summary = json.loads((directory / "final_metrics/test_temporal/summary.json").read_text())
            self.assertEqual(summary["n_steps_scored"], 3)
            (directory / "final_metrics/test_temporal/summary.json").unlink()
            report._refresh_final_metrics(
                {payload["run_key"]: payload}, latest_run_records=run_state.load_run_records([payload["run_key"]]),
                refresh_metrics=False, allow_metric_repair=True,
            )
            self.assertEqual(prediction_path.read_bytes(), saved)
            self.assertEqual(json.loads((directory / "final_metrics/test_temporal/summary.json").read_text()), summary)
            self.assertEqual(run_state._load_run_record(payload["run_key"])["status"], "completed")
        frame = results.load_results("step-baselines", expanded_experiments=[{"experiment": experiment, "runs": planned}])
        self.assertEqual(set(frame.method), set(experiment["methods"]))
        self.assertTrue(np.isfinite(frame.energy_score).all())
        with patch.object(planning, "expanded_checked_in_experiments", return_value=[{"experiment": experiment, "runs": planned}]):
            snapshot = planning.status_snapshot(studies_override=["fixture"], data_selection={
                "release": "1.0.0", "data_root": str(self.root),
            })
        self.assertEqual(snapshot["counts"]["step_ready_pairs"], 1)
        self.assertEqual(snapshot["counts"]["ssf_ready_pairs"], 0)
        self.assertEqual(snapshot["counts"]["raster_ready_pairs"], 0)
        self.assertEqual(snapshot["counts"]["fully_runnable_pairs"], 1)

    def test_mixed_readiness_cache_does_not_block_baselines_or_invent_point_availability(self):
        shutil.rmtree(self.study.study_dir / "points")
        cache = {}
        baseline = self.experiment()
        self.assertEqual(len(planning.expand_experiment(baseline, readiness_map=cache)), 2)
        mixed = self.experiment(methods=[*baseline["methods"], "issf_linear", "deepssf"])
        planned = planning.expand_experiment(mixed, readiness_map=cache)
        self.assertEqual({payload["method"] for payload in planned}, set(baseline["methods"]))
        self.assertEqual({payload["method"] for payload in mixed["blocked"]}, {"issf_linear", "deepssf"})
        self.assertEqual(len(cache), 2)
        for readiness in cache.values():
            self.assertTrue(readiness["step_ready"])
            self.assertFalse(readiness["point_ready"])
            self.assertFalse(readiness["raster_ready"])
        self.assertEqual({entry["needs_points"] for entry in cache.values()}, {False, True})

    def test_combined_status_preserves_step_and_point_details_in_either_order(self):
        expanded = [
            {"experiment": config.normalize_experiment(self.experiment(methods=methods)), "runs": []}
            for methods in (["baseline_nomove"], ["issf_linear"])
        ]
        expected = {
            "step_ready": True, "point_ready": True, "train_point_ready": True,
            "train_steps_empty": False,
            "available_step_splits": ["test_temporal"],
            "available_point_splits": ["test_temporal"],
            "early_stop_point_split": "test_temporal",
        }
        for order in (expanded, list(reversed(expanded))):
            with patch.object(planning, "expanded_checked_in_experiments", return_value=order):
                snapshot = planning.status_snapshot(studies_override=["fixture"], data_selection={
                    "release": "1.0.0", "data_root": str(self.root),
                })
            readiness = snapshot["studies"][0]["timescales"][0]
            self.assertEqual({key: readiness[key] for key in expected}, expected)

    def test_unavailable_steps_are_blocked_before_execution(self):
        self.forbid_environment()
        original = json.loads(self.study.manifest_path.read_text())
        for preparation, reason in (
            ({"status": "unsupported", "reason": "Too few observations."}, "unsupported 1h"),
            ({**original["preparation"]["1h"], "split_counts": {"train": 2}}, "no held-out forecast steps"),
            ({**original["preparation"]["1h"], "split_counts": {"test_temporal": 3}}, "train split has zero"),
            ({**original["preparation"]["1h"], "examples": "missing.csv"}, "missing saved steps"),
        ):
            with self.subTest(reason=reason):
                manifest = copy.deepcopy(original)
                manifest["preparation"]["1h"] = preparation
                self.study.manifest_path.write_text(json.dumps(manifest))
                config.resolve_timescale.cache_clear()
                experiment = self.experiment(covariate_sets=["alphaearth_only"])
                self.assertEqual(planning.expand_experiment(experiment), [])
                self.assertEqual(len(experiment["blocked"]), 2)
                self.assertTrue(all(reason in row["reason"] for row in experiment["blocked"]))

    def test_only_baseline_requirements_change_run_keys(self):
        methods = ["baseline_nomove", "baseline_randomwalk", "issf_linear"]
        with patch.dict(config.METHODS, {
            method: {**config.METHODS[method], "artifact_requirement": "points"}
            for method in methods[:2]
        }):
            old = {row["method"]: row for row in planning.expand_experiment(self.experiment(methods=methods))}
        new = {row["method"]: row for row in planning.expand_experiment(self.experiment(methods=methods))}
        self.assertEqual(old["issf_linear"], new["issf_linear"])
        for method in methods[:2]:
            previous, current = old[method], new[method]
            self.assertNotEqual(previous["run_key"], current["run_key"])
            self.assertEqual(
                planning._canonical_run_payload(current),
                {**planning._canonical_run_payload(previous), "artifact_requirement": "steps"},
            )

    def test_steps_only_summary_does_not_diagnose_environmental_downloads(self):
        self.fixture.fixture.definition["status"] = "draft"
        self.fixture.fixture._write_definition()
        manifest = json.loads(self.study.manifest_path.read_text())
        manifest["preparation"]["1h"]["split_counts"] = {"train": 2}
        self.study.manifest_path.write_text(json.dumps(manifest))
        experiment = self.experiment(name="baselines")
        module = self.root / "experiment.py"
        module.write_text(f"EXPERIMENT = {experiment!r}")
        self.forbid_environment()
        with (
            patch.object(planning, "checked_in_experiment_module_paths", return_value=[str(module)]),
            patch.object(summary, "load_chip_request_status_for_extract", side_effect=AssertionError("raster request")),
        ):
            payload = summary.build_current_summary_payload(
                studies_override=["fixture"], experiments_override=["baselines"],
            )
        self.assertEqual(payload["overall"]["blocked_runs"], 2)
        self.assertEqual(payload["download_status"]["pairs_considered"], 0)

    def test_unversioned_selection_and_sampler_ignore_unrelated_point_stores(self):
        directory = self.root / "studies/fixture"
        shutil.copytree(self.study.study_dir, directory)
        with patch.dict(config.TIMESCALES, {"1h": {
            **config.TIMESCALES["1h"], "layers_config": str(self.fixture.fixture.release_dir / "layers.yaml"),
            "sampler_config": str(self.fixture.fixture.release_dir / "sampler.yaml"), "output_hw": (5, 5),
        }}):
            config.resolve_timescale.cache_clear()
            experiment = self.experiment(release=None)
            planned = planning.expand_experiment(experiment)
            self.assertEqual(len(planned), 2, experiment["blocked"])
            payload = planned[0]
            old = {**payload, "artifact_requirement": "points"}
            self.assertEqual(evaluation._evaluation_inputs(run_payload=old, split_key="test_temporal")["steps"].point_id_start.tolist(), [60, 30, 50])
            self.assertEqual(evaluation._evaluation_inputs(run_payload=payload, split_key="test_temporal")["steps"].point_id_start.tolist(), [30, 50])
            train = artifacts._resolve_artifacts_for_run(payload)["splits"]["train"]
            support, rows = steps.training_steps(train)
            sampler, expected_state, _ = points.build_train_sampler(
                rows, sampler_config=train.inputs["sampler"], step_spec=train.inputs["plan"].step_spec,
                max_step_len_m_train=support.max_step_length_m,
            )
            point_train = DataSplit("train", train.metadata, {
                **train.inputs, "kind": "points",
                "point_stores": {"train": {"manifest": SimpleNamespace(sampler=sampler)}},
            })
            for state in (steps.training_sampler(train), steps.training_sampler(point_train)):
                for key, expected in expected_state.items():
                    if isinstance(expected, np.ndarray):
                        np.testing.assert_array_equal(state[key], expected)
                    else:
                        self.assertEqual(state[key], expected)
            before = {}
            for payload in planned:
                self.assertEqual(run.execute_run_payload(payload)["status"], "completed")
                prediction = torch.load(run_state.run_dir(payload["run_key"]) / "predictions/test_temporal.pt", weights_only=True)
                self.assertEqual(prediction["point_id_start"].tolist(), [30, 50])
                before[payload["method"]] = prediction
            shutil.rmtree(directory / "points")
            self.forbid_environment()
            self.assertEqual(planning.expand_experiment(self.experiment(release=None)), planned)
            for payload in planned:
                splits = artifacts._resolve_artifacts_for_run(payload)["splits"]
                cls = baselines.NoMove if payload["method"] == "baseline_nomove" else baselines.RandomWalk
                method = cls(model_config={}, hparams={}, seed=0).fit(splits["train"], None, work_dir=self.root)
                prediction = method.predict(splits["test_temporal"])
                self.fixture._assert_batch_equal(prediction, before[payload["method"]])


if __name__ == "__main__":
    unittest.main()
