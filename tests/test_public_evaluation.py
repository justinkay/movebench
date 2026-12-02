import copy
import json
import shutil
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from movebench import Study, evaluation
from movebench.bench import config
from movebench.bench.evaluation import runner
from movebench.features.points import point_store_manifest_path
from movebench.geometry import LOCAL_GEOMETRY, centered_grid_coordinates_m, lonlat_from_local_xy_m
import test_public_loaders as public_loaders


class PublicEvaluationTest(unittest.TestCase):
    def setUp(self):
        starts = [(0., 0.), (-70., 75.), (179.99, 10.)]
        offsets = [(3., 4.), (-7., 2.), (80., 0.)]
        ends = [lonlat_from_local_xy_m(*start, *offset) for start, offset in zip(starts, offsets)]
        self.steps = pd.DataFrame({
            "point_id_start": [10, 20, 30], "point_id_end": [11, 21, 31],
            "start_lon": [p[0] for p in starts], "start_lat": [p[1] for p in starts],
            "end_lon": [float(p[0]) for p in ends], "end_lat": [float(p[1]) for p in ends],
        })
        self.inputs = {"steps": self.steps, "split": "test_temporal", "output_hw": (5, 5), "support_buffer_m": 10.}
        common = {"geometry": LOCAL_GEOMETRY, "point_id_start": torch.tensor([20, 30, 10])}
        scores = torch.linspace(-1.7, 2.3, 75, dtype=torch.float64).reshape(3, 5, 5)
        x, y = centered_grid_coordinates_m((5, 5), 5.)
        self.predictions = {
            "deterministic": {**common, "prediction_kind": "deterministic",
                "dx_m": torch.tensor([-2., 100., 1.23456789012345], dtype=torch.float64),
                "dy_m": torch.tensor([3., 100., -1.123456789012345], dtype=torch.float64)},
            "discrete": {**common, "prediction_kind": "discrete",
                "coords_m": torch.arange(18, dtype=torch.float64).reshape(3, 3, 2) / 7 - 5,
                "probs": torch.tensor([[.1, .2, .7], [.4, .3, .3], [.2, .5, .3]], dtype=torch.float64)},
            "grid_scores": {**common, "prediction_kind": "grid", "scores": scores, "pixel_size_m": 5.},
            "grid_probs": {**common, "prediction_kind": "grid",
                "probs_hw": scores.flatten(1).softmax(dim=1).reshape(3, 5, 5),
                "x_coords_m": torch.from_numpy(x), "y_coords_m": torch.from_numpy(y)},
        }

    def test_matches_recorded_pre_extraction_scores_terms_counts_and_order(self):
        # Captured from the original benchmark evaluator before moving its code.
        expected = {
            "deterministic": (
                [(5.099019513403126, 5.099019513403126, 0.),
                 (5.419092175213492, 5.419092175213492, 0.)],
                (5.259055844308309, 5.259055844308309, 0.),
            ),
            "discrete": (
                [(6.738532643177197, 6.8597509485234625, 0.24243661069253042),
                 (8.92175440446845, 9.071256981062177, 0.29900515318745424)],
                (7.830143523822823, 7.96550396479282, 0.27072088193999233),
            ),
            "grid_scores": (
                [(5.9763289165223, 12.160059704337655, 12.36746157563071),
                 (5.038065740409282, 11.221796528224637, 12.36746157563071)],
                (5.507197328465791, 11.690928116281146, 12.36746157563071),
            ),
        }
        expected["grid_probs"] = expected["grid_scores"]
        for name, prediction in self.predictions.items():
            with self.subTest(kind=name):
                rows, summary = evaluation.evaluate(prediction, **self.inputs)
                self.assertEqual([row["point_id_start"] for row in rows], [20, 10])
                self.assertEqual([row["step_index"] for row in rows], [1, 0])
                terms, means = expected[name]
                for row, values in zip(rows, terms):
                    for field, value in zip(("energy_score", "accuracy", "calibration"), values):
                        self.assertAlmostEqual(row[field], value, places=8)
                for field, value in zip(("energy_score", "accuracy", "calibration"), means):
                    self.assertAlmostEqual(summary[field], value, places=8)
                self.assertEqual({key: value for key, value in summary.items() if key not in {
                    "energy_score", "accuracy", "calibration",
                }}, {
                    "split_key": "test_temporal", "prediction_kind": prediction["prediction_kind"],
                    "geometry": LOCAL_GEOMETRY, "n_steps_total": 3, "n_steps_scored": 2,
                    "n_steps_excluded_out_of_support": 1, "support_buffer_m": 10., "support_pixel_size_m": 5.,
                })

    def test_tensor_numpy_and_list_inputs_preserve_values_without_mutation(self):
        for name, original in self.predictions.items():
            expected = evaluation.evaluate(original, **self.inputs)
            for form in ("tensor", "numpy", "list"):
                prediction = copy.deepcopy(original)
                for field, value in prediction.items():
                    if isinstance(value, torch.Tensor):
                        if form == "numpy":
                            prediction[field] = value.numpy().copy()
                        elif form == "list":
                            prediction[field] = value.tolist()
                before = copy.deepcopy(prediction)
                with self.subTest(kind=name, form=form):
                    self.assertEqual(evaluation.evaluate(prediction, **self.inputs), expected)
                    self.assertEqual(prediction.keys(), before.keys())
                    for field, value in prediction.items():
                        if isinstance(value, (torch.Tensor, np.ndarray)):
                            np.testing.assert_array_equal(value, before[field])
                        else:
                            self.assertEqual(value, before[field])

    def _check_detached_scoring(self, device):
        for name, original in self.predictions.items():
            prediction = copy.deepcopy(original)
            for field, value in prediction.items():
                if isinstance(value, torch.Tensor):
                    prediction[field] = value.to(device).detach().requires_grad_(value.is_floating_point())
            if "pixel_size_m" in prediction:
                prediction["pixel_size_m"] = torch.tensor(5., dtype=torch.float64, device=device, requires_grad=True)
            kernel_name = "_energy_terms_" + prediction["prediction_kind"]
            kernel = getattr(evaluation.energy, kernel_name)
            with self.subTest(kind=name), patch.object(evaluation.energy, kernel_name, wraps=kernel) as score:
                actual = evaluation.evaluate(prediction, **self.inputs)
                for call in score.call_args_list:
                    for value in [*call.args[0].values(), call.args[1]]:
                        if isinstance(value, torch.Tensor):
                            self.assertEqual(value.device.type, "cpu")
                            self.assertFalse(value.requires_grad)
                            self.assertIsNone(value.grad_fn)
            self.assertEqual(actual, evaluation.evaluate(original, **self.inputs))
            for field, value in prediction.items():
                if isinstance(value, torch.Tensor):
                    self.assertIsNone(value.grad)
                    self.assertEqual(value.requires_grad, value.is_floating_point())
                    torch.testing.assert_close(value.detach().cpu(), torch.as_tensor(original[field], dtype=value.dtype))

    def test_cpu_predictions_requiring_grad_are_detached_before_scoring(self):
        self._check_detached_scoring("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_predictions_match_cpu_scoring(self):
        self._check_detached_scoring("cuda")

    def test_integer_ids_keep_precision_for_all_prediction_types(self):
        rows = self.steps.copy()
        rows[["point_id_start", "point_id_end"]] += 2**53
        for name, original in self.predictions.items():
            prediction = {**original, "point_id_start": (original["point_id_start"] + 2**53).tolist()}
            with self.subTest(kind=name):
                scored, _ = evaluation.evaluate(prediction, **{**self.inputs, "steps": rows})
                self.assertEqual([row["point_id_start"] for row in scored], [2**53 + 20, 2**53 + 10])

    def test_identity_shape_and_geometry_errors_are_preserved(self):
        base = self.predictions["deterministic"]
        cases = [
            ({"point_id_start": [10, 10, 30]}, "duplicate point_id_start"),
            ({"point_id_start": [10, 20, 999]}, "do not match reconstructed steps"),
            ({"point_id_start": [10, 20], "dx_m": [0., 0.], "dy_m": [0., 0.]}, "contains 2 rows but 3 steps"),
            ({"dx_m": [[0.], [0.], [0.]]}, "rank-1"),
            ({"geometry": "wrong"}, "geometry"),
            ({"prediction_kind": "unknown"}, "Unsupported prediction_kind"),
        ]
        for updates, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                evaluation.evaluate({**base, **updates}, **self.inputs)
        duplicate = self.steps.copy()
        duplicate["point_id_start"] = [10, 10, 30]
        with self.assertRaisesRegex(ValueError, "duplicate point_id_start 10 in support"):
            evaluation.evaluate(base, **{**self.inputs, "steps": duplicate})

    def test_grid_contracts_keep_dimensions_spacing_and_unbatched_probabilities(self):
        cases = [
            ({**self.predictions["grid_scores"], "scores": torch.zeros(3, 3, 3)}, "does not match expected output_hw"),
            ({**self.predictions["grid_scores"], "pixel_size_m": 6.}, "pixel_size_m"),
            ({**self.predictions["grid_probs"], "x_coords_m": [-5., 0., 5.]}, "coordinate arrays"),
            ({**self.predictions["grid_probs"], "x_coords_m": [-12., -6., 0., 6., 12.]}, "pixel_size_m"),
        ]
        for prediction, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                evaluation.evaluate(prediction, **self.inputs)
        base = self.predictions["grid_probs"]
        single = {**base, "point_id_start": [20], "probs_hw": base["probs_hw"][0]}
        scored, _ = evaluation.evaluate(single, **{**self.inputs, "steps": self.steps.iloc[1:2]})
        expected, _ = evaluation.evaluate(base, **self.inputs)
        self.assertEqual(scored[0], {**expected[0], "step_index": 0})

    def test_empty_and_fully_excluded_splits_return_empty_scores(self):
        for rows, ids in ((self.steps.iloc[2:], [30]), (self.steps.iloc[:0], [])):
            with self.subTest(count=len(rows)):
                prediction = {"geometry": LOCAL_GEOMETRY, "prediction_kind": "deterministic",
                              "point_id_start": ids, "dx_m": [0.] * len(ids), "dy_m": [0.] * len(ids)}
                scored, summary = evaluation.evaluate(prediction, **{**self.inputs, "steps": rows})
                self.assertEqual(scored, [])
                self.assertEqual(summary["n_steps_total"], len(rows))
                self.assertEqual(summary["n_steps_scored"], 0)
                self.assertEqual(summary["n_steps_excluded_out_of_support"], len(rows))
                for field in ("energy_score", "accuracy", "calibration"):
                    self.assertIsNone(summary[field])


class EvaluationContextTest(unittest.TestCase):
    def setUp(self):
        fixture = public_loaders.PublicStepLoaderTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture
        self.study = fixture.study
        self.addCleanup(config.resolve_timescale.cache_clear)
        fixture.definition["sampler_config"] = "sampler.yaml"
        fixture.definition["timescales"]["1h"]["marine_layers_config"] = "layers.yaml"
        (fixture.release_dir / "sampler.yaml").write_text(
            "version: 1\ntype: empirical\nnum_candidates: 16\nrandom_seed: 7\n"
        )
        fixture._write_definition()
        self.payload = {
            "study_id": "fixture", "timescale": "1h", "geometry": LOCAL_GEOMETRY,
            "release": "1.0.0", "data_root": str(fixture.root), "artifact_requirement": "points",
        }

    @staticmethod
    def _origin_prediction(ids):
        return {"prediction_kind": "deterministic", "geometry": LOCAL_GEOMETRY,
                "point_id_start": list(ids), "dx_m": [0.] * len(ids), "dy_m": [0.] * len(ids)}

    def test_study_and_benchmark_use_saved_rows_without_preparing_or_writing(self):
        self.fixture._forbid_environment_and_preparation()
        before = {path: path.read_bytes() for path in self.fixture.root.rglob("*") if path.is_file()}
        with patch.object(runner, "point_store_manifest_path", side_effect=AssertionError("point store")):
            for split in ("train", "test_temporal", "test_individual"):
                with self.subTest(split=split):
                    inputs = runner._evaluation_inputs(run_payload=self.payload, split_key=split)
                    prediction = self._origin_prediction(inputs["steps"].point_id_start.tolist()[::-1])
                    public = self.study.evaluate(prediction, timescale="1h", split=split.replace("_", "-"))
                    self.assertEqual(public, evaluation.evaluate(prediction, **inputs))
                    self.assertEqual(public[1]["n_steps_total"], len(inputs["steps"]))
                    self.assertEqual(inputs["output_hw"], (5, 5))
        self.assertEqual(before, {path: path.read_bytes() for path in self.fixture.root.rglob("*") if path.is_file()})

    def test_unversioned_point_selection_is_preserved_and_steps_ignore_point_manifests(self):
        source = self.fixture.root / "studies/fixture"
        source.mkdir(parents=True)
        shutil.copyfile(self.fixture.fixture.raw_path, source / "trajectories.csv")
        study = Study("fixture", release=None, data_root=self.fixture.root)
        timescale = config.resolve_timescale("1h", study_id="fixture", data_root=str(self.fixture.root))
        payload = {**self.payload, "release": None, "rasters_hash": timescale["rasters_hash"],
                   "sampler_hash": timescale["sampler_hash"], "selected_splits": ["train", "test_temporal"]}
        manifest = point_store_manifest_path(
            study_dir=source, split="test_temporal", rasters_hash=payload["rasters_hash"],
            sampler_hash=payload["sampler_hash"],
        )
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({"extraction": {"selected_splits": ["train", "test-temporal", "test_temporal"]}}))
        point_inputs = runner._evaluation_inputs(run_payload=payload, split_key="test_temporal")
        self.assertEqual(point_inputs["steps"].point_id_start.tolist(), [60, 30, 50])
        steps_payload = {key: value for key, value in payload.items() if key not in {"rasters_hash", "sampler_hash"}}
        steps_payload.update(artifact_requirement="steps", deepssf_data="gpu")
        with patch.object(runner, "point_store_manifest_path", side_effect=AssertionError("point store")):
            step_inputs = runner._evaluation_inputs(run_payload=steps_payload, split_key="test_temporal")
            gpu_inputs = runner._evaluation_inputs(run_payload={**payload, "deepssf_data": "gpu"}, split_key="test_temporal")
        self.assertEqual(step_inputs["steps"].point_id_start.tolist(), [30, 50])
        self.assertEqual(gpu_inputs["steps"].point_id_start.tolist(), [60, 30, 50])
        prediction = self._origin_prediction([50, 30])
        self.assertEqual(study.evaluate(prediction, timescale="1h", split="test_temporal"),
                         evaluation.evaluate(prediction, **step_inputs))
        manual = self._origin_prediction([50, 30, 60])
        with self.assertRaisesRegex(ValueError, "contains 3 rows but 2 steps"):
            study.evaluate(manual, timescale="1h", split="test_temporal")
        self.assertEqual(evaluation.evaluate(manual, **point_inputs)[1]["n_steps_total"], 3)
        manifest.unlink()
        self.assertEqual(runner._evaluation_inputs(run_payload=payload, split_key="test_temporal")["steps"].point_id_start.tolist(), [30, 50])
        # Preserve the benchmark's resolved interval even with an explicit plan
        # whose step time differs from that interval.
        changed = {**timescale, "plan": replace(timescale["plan"], step=replace(timescale["plan"].step_spec, step_time_s=43200))}
        with patch.object(config, "resolve_timescale", return_value=changed):
            self.assertEqual(runner._evaluation_inputs(run_payload=payload, split_key="test_temporal")["steps"].point_id_start.tolist(), [30, 50])

    def test_benchmark_still_validates_run_geometry(self):
        with self.assertRaisesRegex(ValueError, "run payload geometry"):
            runner._evaluation_inputs(run_payload={**self.payload, "geometry": "wrong"}, split_key="train")


if __name__ == "__main__":
    unittest.main()
