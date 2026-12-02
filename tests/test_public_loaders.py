import json
import shutil
import unittest
import warnings
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import rasterio
import torch
import yaml
from rasterio.transform import from_bounds
from torch.utils.data import RandomSampler, SequentialSampler

from movebench import Study, ssf_grid
from movebench.datasets import rasters, step_candidates, steps
from movebench.datasets.types import DataSplit, StepInputs
from movebench.evaluation import _truth_xy_m_for_step
from movebench.features import points as point_features
from movebench.features.config import SamplerConfig
from movebench.features.manifest import PointFeatureManifest, write_manifest
from movebench.geometry import (
    DEFAULT_OUTPUT_HW, LOCAL_GEOMETRY, grid_pixel_size_m,
    local_bounds_to_wgs84_parts, lonlat_from_local_xy_m,
)
from movebench.layers import REGISTRY
from movebench.layers.selection import subset_plan
from movebench.models import ssf
from movebench.trajectories import INDIVIDUAL_COL, load_step_rows, write_prepared_steps
import test_prepared_steps as prepared_steps


class PublicStepLoaderTest(unittest.TestCase):
    def setUp(self):
        fixture = prepared_steps.PreparedStepsTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture
        self.root = fixture.study_dir
        self.release_dir = self.root / "releases/1.0.0"
        self.study_dir = self.release_dir / "studies/fixture"
        self.study_dir.mkdir(parents=True)
        for name in ("trajectories.csv", "manifest.json", "steps-1h.csv"):
            shutil.copyfile(self.root / name, self.study_dir / name)
        (self.release_dir / "layers.yaml").write_text(yaml.safe_dump({
            "layers": ["dem"], "raster_params": {"buffer": {"step_time": "1h"}},
        }))
        self.definition = {
            "release": "1.0.0", "status": "final", "studies": ["fixture"],
            "layer_definitions": {"dem": asdict(REGISTRY.get("dem"))},
            "timescales": {"1h": {"layers_config": "layers.yaml", "output_hw": [5, 5]}},
        }
        self._write_definition()
        self.study = Study("fixture", release="1.0.0", data_root=self.root)

    def _write_definition(self):
        (self.release_dir / "release.yaml").write_text(yaml.safe_dump(self.definition))

    def _forbid_environment_and_preparation(self):
        for target in (
            "movebench.trajectories.fit_train_step_support",
            "movebench.trajectories.select_step_starts_with_support",
            "movebench.features.points.build_train_sampler",
            "movebench.datasets.rasters.LayerIO",
            "movebench.datasets.points.PointStoreReader",
        ):
            self.enterContext(patch(target, side_effect=AssertionError(target)))

    def test_release_batches_need_only_trajectories_configuration_and_saved_steps(self):
        self._forbid_environment_and_preparation()
        before = {path: path.read_bytes() for path in self.release_dir.rglob("*") if path.is_file()}
        self.assertEqual(
            sorted(path.name for path in self.study_dir.iterdir()),
            ["manifest.json", "steps-1h.csv", "trajectories.csv"],
        )
        expected = self.fixture.steps[self.fixture.steps["set"] == "test_temporal"]
        for workers in (0, 1):
            with self.subTest(workers=workers):
                loader = self.study.step_loader("1h", split="test-temporal", batch_size=2, num_workers=workers)
                dataset = loader.dataset
                self.assertEqual(dataset.output_hw, (5, 5))
                self.assertEqual(dataset.pixel_size_m, self.fixture.support.max_step_length_m / 2)
                self.assertEqual(dataset.geometry, LOCAL_GEOMETRY)
                self.assertEqual(dataset.step_time_s, 3600)
                batches = list(loader)
                self.assertEqual([len(batch["point_id_start"]) for batch in batches], [2, 1])
                batch = {key: torch.cat([row[key] for row in batches]) for key in batches[0] if key != "individual_id"}
                self.assertEqual(batch["point_id_start"].tolist(), [60, 30, 50])
                self.assertEqual(batch["point_id_end"].tolist(), [30, 50, 40])
                self.assertEqual([animal for row in batches for animal in row["individual_id"]], ["animal"] * 3)
                for name in ("point_id_start", "point_id_end", "timestamp_ns", "timestamp_end_ns"):
                    self.assertEqual(batch[name].dtype, torch.int64)
                    self.assertEqual(batch[name].shape, (3,))
                for name in ("start_lonlat", "end_lonlat", "truth_xy_m"):
                    self.assertEqual(batch[name].dtype, torch.float64)
                    self.assertEqual(batch[name].shape, (3, 2))
                for field, column in (("timestamp_ns", "timestamp"), ("timestamp_end_ns", "timestamp_end")):
                    np.testing.assert_array_equal(batch[field], expected[column].to_numpy(dtype="datetime64[ns]").astype(np.int64))
                np.testing.assert_array_equal(batch["start_lonlat"], expected[["start_lon", "start_lat"]])
                np.testing.assert_array_equal(batch["end_lonlat"], expected[["end_lon", "end_lat"]])
                np.testing.assert_array_equal(batch["start_bearing_rad"], expected["start_bearing"])
                truth = torch.stack([
                    _truth_xy_m_for_step(row.start_lon, row.start_lat, row.end_lon, row.end_lat)
                    for row in expected.itertuples(index=False)
                ])
                torch.testing.assert_close(batch["truth_xy_m"], truth, rtol=0, atol=0)
        self.assertEqual(before, {path: path.read_bytes() for path in self.release_dir.rglob("*") if path.is_file()})

    def test_shuffle_defaults_and_overrides_preserve_whole_steps(self):
        for split in ("train", "test-temporal"):
            expected = self.study.step_loader("1h", split=split, shuffle=False).dataset
            rows_by_id = {
                int(expected.load_batch([idx])["point_id_start"][0]): expected.load_batch([idx])
                for idx in range(len(expected))
            }
            for options in ({}, {"shuffle": None}, {"shuffle": False}, {"shuffle": True}):
                with self.subTest(split=split, **options):
                    loader = self.study.step_loader("1h", split=split, batch_size=2, **options)
                    shuffle = options.get("shuffle")
                    shuffled = split == "train" if shuffle is None else shuffle
                    self.assertIsInstance(loader.sampler, RandomSampler if shuffled else SequentialSampler)
                    ids = []
                    for batch in loader:
                        for idx, point_id in enumerate(batch["point_id_start"].tolist()):
                            ids.append(point_id)
                            expected_row = rows_by_id[point_id]
                            for key, value in batch.items():
                                if isinstance(value, list):
                                    self.assertEqual(value[idx], expected_row[key][0])
                                else:
                                    torch.testing.assert_close(value[idx], expected_row[key][0], rtol=0, atol=0)
                    self.assertCountEqual(ids, rows_by_id)
                    if not shuffled:
                        self.assertEqual(ids, list(rows_by_id))

    def test_unsupported_interval_reports_saved_reason_before_loading_inputs(self):
        manifest = json.loads(self.study.manifest_path.read_text())
        manifest["preparation"]["7d"] = {"status": "unsupported", "reason": "Too few observations."}
        self.study.manifest_path.write_text(json.dumps(manifest))
        with (
            patch.object(Study, "layer_plan", side_effect=AssertionError("layer plan")),
            patch.object(steps, "step_loader", side_effect=AssertionError("loader")),
        ):
            with self.assertRaisesRegex(ValueError, "7d.*Too few observations"):
                self.study.step_loader("7d")

    def test_empty_splits_are_allowed_by_readers_and_rejected_by_public_loader(self):
        saved = self.fixture.steps[self.fixture.steps["set"] != "train"]
        saved.to_csv(self.study_dir / "steps-1h.csv", index=False)
        for split in ("train", "test_individual"):
            rows, _ = load_step_rows(
                study_dir=self.study_dir, trajectories_path=self.study.trajectories_path,
                split=split, step_spec=self.fixture.step, prepared_timescale="1h",
            )
            self.assertEqual(len(rows), 0)
            dataset = steps.StepDataset(
                study_dir=self.study_dir, trajectories_path=self.study.trajectories_path,
                split=split, step_spec=self.fixture.step, prepared_timescale="1h",
            )
            self.assertEqual(dataset.load_batch([])["truth_xy_m"].shape, (0, 2))
            with patch.object(steps, "step_loader", side_effect=AssertionError("loader")):
                for options in ({}, {"shuffle": None}, {"shuffle": True}, {"shuffle": False}):
                    with self.subTest(split=split, **options):
                        with self.assertRaisesRegex(ValueError, "No forecast steps.*" + split):
                            self.study.step_loader("1h", split=split, **options)

    def test_unversioned_selection_preserves_explicit_context_and_default_split_scope(self):
        source = self.root / "studies/fixture"
        source.mkdir(parents=True)
        shutil.copyfile(self.fixture.raw_path, source / "trajectories.csv")
        study = Study("fixture", release=None, data_root=self.root)
        plan = study.layer_plan()
        inputs: StepInputs = {
            "kind": "steps", "study_dir": source, "trajectories_path": study.trajectories_path,
            "plan": plan, "sampler": study._load_sampler(None),
            "selected_splits": ("train", "test_temporal"),
        }
        metadata = {"study_id": "fixture", "timescale": "1h", "band_ids": (), "geometry": LOCAL_GEOMETRY, "output_hw": (5, 5)}
        with patch("movebench.trajectories.read_prepared_steps", side_effect=AssertionError("released reader")):
            for split, expected, combined in (("train", [20], [20, 10]), ("test_temporal", [30, 50], [60, 30, 50])):
                with self.subTest(split=split):
                    loader = study.step_loader("1h", split=split, shuffle=False)
                    self.assertEqual(next(iter(loader))["point_id_start"].tolist(), expected)
                    self.assertEqual(loader.dataset.output_hw, DEFAULT_OUTPUT_HW)
                    dataset = steps.step_dataset(DataSplit(split, metadata, inputs))
                    self.assertEqual(dataset.load_batch(range(len(dataset)))["point_id_start"].tolist(), combined)
            with self.assertRaisesRegex(ValueError, "No forecast steps.*test_individual"):
                study.step_loader("1h", split="test_individual")

    def test_grid_settings_use_release_override_or_shared_default_and_keep_limits(self):
        self.definition["timescales"]["1h"].pop("output_hw")
        self._write_definition()
        dataset = self.study.step_loader("1h").dataset
        self.assertEqual(dataset.output_hw, DEFAULT_OUTPUT_HW)
        self.assertEqual(dataset.pixel_size_m, self.fixture.support.max_step_length_m / 50)
        for output_hw in ((1, 1), (3, 5)):
            self.definition["timescales"]["1h"]["output_hw"] = output_hw
            self._write_definition()
            with self.subTest(output_hw=output_hw), self.assertRaises(ValueError):
                self.study.step_loader("1h")
        self.assertEqual(grid_pixel_size_m(output_hw=(2, 2), buffer_m=100), 200)

    def test_released_batches_do_not_reread_raw_trajectories(self):
        dataset = self.study.step_loader("1h", split="test_temporal").dataset
        expected = dataset.load_batch(range(len(dataset)))
        self.study.trajectories_path.unlink()
        dataset = self.study.step_loader("1h", split="test_temporal").dataset
        batch = dataset.load_batch(range(len(dataset)))
        self.assertEqual(batch.keys(), expected.keys())
        for field, value in batch.items():
            if isinstance(value, list):
                self.assertEqual(value, expected[field])
            else:
                torch.testing.assert_close(value, expected[field], rtol=0, atol=0)

    def test_step_fields_preserve_saved_bearings_identifiers_and_timestamps(self):
        ids = np.array([11, 22, 33, 44], dtype=np.int64) + 2**53
        times = pd.Timestamp("2020-01-01T00:00:00.123456789Z") + pd.to_timedelta([0, 1, 12, 13], unit="h")
        bearing = 0.12345678901234567
        rows = pd.DataFrame({
            "point_id_start": ids[[2, 0]], "point_id_end": ids[[3, 1]],
            "timestamp": times[[2, 0]], "timestamp_end": times[[3, 1]],
            "start_lon": [-69.997, -70.], "start_lat": [75.0004, 75.],
            "end_lon": [-69.996, -69.999], "end_lat": [75.0006, 75.0002],
            "start_bearing": [bearing, float("nan")], INDIVIDUAL_COL: "007",
        })
        fields = steps.prepare_step_fields(rows)
        self.assertEqual(fields["point_id_start"].tolist(), ids[[2, 0]].tolist())
        self.assertEqual(fields["point_id_end"].tolist(), ids[[3, 1]].tolist())
        self.assertEqual(fields["timestamp_ns"].tolist(), times[[2, 0]].asi8.tolist())
        self.assertEqual(fields["timestamp_end_ns"].tolist(), times[[3, 1]].asi8.tolist())
        self.assertEqual(fields["individual_id"], ["007", "007"])
        self.assertEqual(fields["start_bearing_rad"][0], bearing)
        self.assertTrue(torch.isnan(fields["start_bearing_rad"][1]))


class PublicCandidateLoaderTest(unittest.TestCase):
    def setUp(self):
        fixture = PublicStepLoaderTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture
        self.study = fixture.study
        self.rows = fixture.fixture.steps
        self.sampler = SamplerConfig("parametric", 2, 7)
        self.sampler_hash = point_features.resolve_sampler_hash(self.sampler)
        self.movement_stats = {
            "sl_mean": 10., "sl_std": 20., "log_sl_mean": 2., "log_sl_std": 3.,
            "cos_ta_mean": .1, "cos_ta_std": .5,
        }
        self.layers = {
            "layers": ["dem", "landsat_ndvi"], "raster_params": {"buffer": {"step_time": "1h"}},
            "chip_groups": {"high_res": {"layers": ["landsat"], "target_scale_m": 30.}},
        }
        (fixture.release_dir / "layers.yaml").write_text(yaml.safe_dump(self.layers))
        (fixture.release_dir / "sampler.yaml").write_text(yaml.safe_dump({"version": 1, **asdict(self.sampler)}))
        fixture.definition["sampler_config"] = "sampler.yaml"
        for layer in ("landsat_ndvi", "landsat"):
            fixture.definition["layer_definitions"][layer] = asdict(REGISTRY.get(layer))
        fixture._write_definition()
        self.plan = self.study.layer_plan()
        self.stores = {
            split: self._write_store(split, self.rows[self.rows["set"] == split].iloc[::-1])
            for split in ("train", "test_temporal", "test_individual")
        }

    def _write_store(self, split, rows, *, study_dir=None, plan=None, sampler=None):
        plan = self.plan if plan is None else plan
        sampler = self.sampler if sampler is None else sampler
        sampler_hash = point_features.resolve_sampler_hash(sampler)
        store = point_features.point_store_dir(
            study_dir=self.study.study_dir if study_dir is None else study_dir,
            split=split, rasters_hash=plan.rasters_hash, sampler_hash=sampler_hash,
        )
        (store / "shared").mkdir(parents=True, exist_ok=True)
        n, p = len(rows), sampler.num_candidates + 1
        shared, meta = point_features._empty_shared_array(
            [SimpleNamespace(individual_id=animal) for animal in rows[INDIVIDUAL_COL]],
            points_per_step=p,
        )
        for field in ("point_id_start", "point_id_end", "start_lon", "start_lat", "burst_id"):
            shared[field] = rows[field]
        shared["individual_id"] = rows[INDIVIDUAL_COL]
        for field, column in (("timestamp_ns", "timestamp"), ("timestamp_end_ns", "timestamp_end")):
            shared[field] = rows[column].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        shared["candidate_x_m"] = rows.point_id_start.to_numpy()[:, None] + np.arange(p) * 4 - 20
        shared["candidate_y_m"] = np.arange(p) * 5 + 7
        for index, row in enumerate(rows.itertuples(index=False)):
            truth = _truth_xy_m_for_step(row.start_lon, row.start_lat, row.end_lon, row.end_lat)
            shared["candidate_x_m"][index, -1], shared["candidate_y_m"][index, -1] = truth.tolist()
        shared["step_length_m"] = np.hypot(shared["candidate_x_m"], shared["candidate_y_m"])
        shared["turn_angle_rad"] = (
            np.arctan2(shared["candidate_x_m"], shared["candidate_y_m"])
            - rows.start_bearing.to_numpy()[:, None] + np.pi
        ) % (2 * np.pi) - np.pi
        np.save(store / "shared/shared.npy", shared)
        env = torch.arange(n * plan.num_channels() * p, dtype=torch.float32).reshape(n, plan.num_channels(), p) + 5
        valid = torch.ones_like(env, dtype=torch.bool)
        if n:
            valid[0, 0, 0] = False
        layers, bands = point_features._layer_store_meta(
            plan=plan, env=env, valid=valid, out_dir=store, n_rows=n, points_per_step=p,
        )
        write_manifest(store / "manifest.json", PointFeatureManifest(
            "6", "fixture", split, "", plan.rasters_hash, sampler_hash, asdict(sampler),
            {"step_selector": "interval", "step_time_s": plan.step_spec.step_time_s,
             "gap_q": plan.step_spec.gap_q, "points_per_step": p, "choice_policy": "last_is_true",
             "geometry": LOCAL_GEOMETRY, "selected_splits": ["train", "test_temporal"]},
            meta, layers, bands,
        ))
        if split == "train":
            (store / "train_stats.json").write_text(json.dumps({
                "schema_version": "4", "geometry": LOCAL_GEOMETRY,
                "rasters_hash": plan.rasters_hash, "sampler_hash": sampler_hash,
                "band_stats": {band: {"mean": 2., "std": 3.} for band in bands},
                "movement_stats": self.movement_stats,
            }))
        return store, shared, env, valid

    def _assert_batch_equal(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for field, value in actual.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, expected[field], rtol=0, atol=0)
            else:
                self.assertEqual(value, expected[field])

    def test_saved_metadata_aligns_to_reordered_candidates_without_preparation(self):
        self.study.trajectories_path.unlink()
        for target in ("fit_train_step_support", "select_step_starts_with_support", "load_trajectories_csv"):
            self.enterContext(patch(f"movebench.trajectories.{target}", side_effect=AssertionError(target)))
        for workers in (0, 1):
            with self.subTest(workers=workers):
                loader = self.study.step_candidate_loader(
                    "1h", layers="lite", split="test-temporal", batch_size=2, num_workers=workers,
                    normalize_env=False, normalize_movement=False, include_time=True,
                )
                self.assertEqual(loader.dataset.step_time_s, 3600)
                self.assertEqual(loader.dataset.band_ids, ["dem.elevation", "landsat_ndvi.NDVI"])
                batches = list(loader)
                self.assertEqual([len(batch["point_id_start"]) for batch in batches], [2, 1])
                batch = loader.dataset.load_batch([0, 1, 2])
                self.assertEqual(batch["point_id_start"].tolist(), [50, 30, 60])
                expected = self.rows.set_index("point_id_start", drop=False).loc[[50, 30, 60]]
                for field, value in steps.prepare_step_fields(expected).items():
                    if isinstance(value, torch.Tensor):
                        torch.testing.assert_close(batch[field], value, rtol=0, atol=0)
                    else:
                        self.assertEqual(batch[field], value)
                _, shared, env, valid = self.stores["test_temporal"]
                torch.testing.assert_close(batch["env"], torch.where(valid, env, 0.))
                torch.testing.assert_close(batch["valid"], valid)
                for field in ("step_length_m", "turn_angle_rad"):
                    torch.testing.assert_close(batch[field], torch.from_numpy(shared[field].copy()), rtol=0, atol=0)
                xy = np.stack([shared["candidate_x_m"], shared["candidate_y_m"]], axis=-1)
                np.testing.assert_array_equal(batch["candidate_xy_m"], xy)
                torch.testing.assert_close(batch["candidate_xy_m"][:, -1], batch["truth_xy_m"].float(), rtol=0, atol=0)

    def test_shuffle_changes_only_whole_step_order(self):
        for split in ("train", "test-temporal"):
            dataset = self.study.step_candidate_loader("1h", layers="all", split=split, include_time=True).dataset
            expected = {
                int(dataset.load_batch([idx])["point_id_start"][0]): dataset.load_batch([idx])
                for idx in range(len(dataset))
            }
            for options in ({}, {"shuffle": None}, {"shuffle": False}, {"shuffle": True}):
                with self.subTest(split=split, **options):
                    loader = self.study.step_candidate_loader(
                        "1h", layers="all", split=split, batch_size=2, include_time=True, **options,
                    )
                    shuffle = split == "train" if options.get("shuffle") is None else options["shuffle"]
                    self.assertIsInstance(loader.sampler, RandomSampler if shuffle else SequentialSampler)
                    ids = []
                    for batch in loader:
                        for idx, point_id in enumerate(batch["point_id_start"].tolist()):
                            ids.append(point_id)
                            row = {key: value[idx:idx + 1] for key, value in batch.items()}
                            self._assert_batch_equal(row, expected[point_id])
                    self.assertCountEqual(ids, expected)
                    if not shuffle:
                        self.assertEqual(ids, list(expected))
            evaluation_loader = step_candidates.step_candidate_eval_loader(
                dataset, batch_size=2, seed=0, max_items=None, num_workers=0, device=torch.device("cpu"),
            )
            self.assertIsInstance(evaluation_loader.sampler, SequentialSampler)

    def test_excluding_observed_endpoint_preserves_candidates_and_step_metadata(self):
        for split, workers in (("train", 0), ("test-temporal", 1)):
            for layers, normalize in (("lite", True), (None, False)):
                with self.subTest(split=split, layers=layers):
                    options = dict(
                        layers=layers, split=split, batch_size=3, shuffle=False,
                        normalize_env=normalize, normalize_movement=normalize, include_time=normalize,
                    )
                    included = self.study.step_candidate_loader("1h", **options)
                    self.assertTrue(included.dataset.include_observed_endpoint)
                    expected = next(iter(included))
                    for field in ("env", "valid", "move", "step_length_m", "turn_angle_rad"):
                        expected[field] = expected[field][..., :-1]
                    expected["candidate_xy_m"] = expected["candidate_xy_m"][:, :-1]
                    excluded = self.study.step_candidate_loader(
                        "1h", **options, num_workers=workers, include_observed_endpoint=False,
                    )
                    self.assertFalse(excluded.dataset.include_observed_endpoint)
                    self._assert_batch_equal(next(iter(excluded)), expected)

    def test_observed_endpoint_warning_only_for_test_splits_when_included(self):
        for split in ("train", "test-temporal", "test-individual"):
            for options in ({}, {"include_observed_endpoint": True}, {"include_observed_endpoint": False}):
                with self.subTest(split=split, **options), warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    dataset = self.study.step_candidate_dataset(split=split, **options)
                    dataset.load_batch(range(len(dataset)))
                    dataset.load_batch(range(len(dataset)))
                    should_warn = split.startswith("test-") and options.get("include_observed_endpoint", True)
                    self.assertEqual(len(caught), int(should_warn))
                    if should_warn:
                        self.assertIs(caught[0].category, UserWarning)
                        message = str(caught[0].message)
                        self.assertIn(f"split={dataset.split!r}", message)
                        self.assertIn("okay for computing validation loss", message)
                        self.assertIn("should not be used for computing energy scores or forecasting", message)
                        self.assertIn("include_observed_endpoint=False", message)

    def test_layer_selection_and_normalization_leave_raw_metadata_unchanged(self):
        expected = self.study.step_candidate_loader("1h", layers="all", include_time=True).dataset.load_batch([0, 1])
        for layers in ("lite", ["lite"], "ndvi,dem,ndvi", ["dem", "landsat_ndvi"], ["all"]):
            with self.subTest(layers=layers):
                dataset = self.study.step_candidate_loader("1h", layers=layers, include_time=True).dataset
                self._assert_batch_equal(dataset.load_batch([0, 1]), expected)
        dataset = self.study.step_candidate_loader("1h", layers="ndvi").dataset
        self.assertEqual(dataset.band_ids, ["landsat_ndvi.NDVI"])
        self.assertEqual(dataset.load_batch([0])["env"].shape, (1, 1, 3))
        with self.assertRaisesRegex(ValueError, "Unknown layer"):
            self.study.step_candidate_loader("1h", layers="nonexistent")
        for env_norm in (False, True):
            for move_norm in (False, True):
                batch = self.study.step_candidate_loader(
                    "1h", layers="all", normalize_env=env_norm, normalize_movement=move_norm,
                    include_time=True,
                ).dataset.load_batch([0, 1])
                self._assert_batch_equal(
                    {key: value for key, value in batch.items() if key not in {"env", "move"}},
                    {key: value for key, value in expected.items() if key not in {"env", "move"}},
                )
                if not env_norm:
                    self.assertFalse(torch.equal(batch["env"], expected["env"]))
                if not move_norm:
                    self.assertFalse(torch.equal(batch["move"], expected["move"]))

    def test_empty_environment_skips_environment_reads_and_statistics(self):
        (self.stores["train"][0] / "train_stats.json").unlink()
        with (
            patch.object(step_candidates, "load_points_normalization_mean_std", side_effect=AssertionError("env stats")),
            patch.object(point_features.PointStoreReader, "_layer_arrays", side_effect=AssertionError("env arrays")),
        ):
            for selection in ({}, {"layers": None}, {"layers": []}):
                loader = self.study.step_candidate_loader(
                    "1h", split="test_temporal", normalize_movement=False, **selection,
                )
                batch = next(iter(loader))
                self.assertEqual(batch["env"].shape, (3, 0, 3))
                self.assertEqual(batch["valid"].shape, (3, 0, 3))
                self.assertEqual(batch["candidate_xy_m"].shape, (3, 3, 2))
                self.assertEqual(loader.dataset.band_ids, [])
                self.assertIsNone(batch["time"])
            shutil.rmtree(self.stores["train"][0])
            with self.assertRaises(FileNotFoundError):
                self.study.step_candidate_loader("1h", layers=[], split="test_temporal")

    def test_benchmark_uses_saved_steps_and_matches_study_batches(self):
        inputs = {
            "kind": "points", "study_dir": self.study.study_dir,
            "trajectories_path": self.study.trajectories_path, "plan": self.plan,
            "sampler": self.sampler, "prepared_timescale": "1h",
        }
        with patch("movebench.trajectories.load_trajectories_csv", side_effect=AssertionError("raw trajectories")):
            for split in ("train", "test_temporal"):
                for include_endpoint in (True, False):
                    options = dict(include_time=True, include_observed_endpoint=include_endpoint)
                    dataset = step_candidates.step_candidate_dataset(
                        DataSplit(split, {"band_ids": self.plan.band_ids_in_order()}, inputs), **options,
                    )
                    expected = self.study.step_candidate_loader("1h", layers="all", split=split, **options).dataset
                    self._assert_batch_equal(dataset.load_batch(range(len(dataset))), expected.load_batch(range(len(expected))))

    def test_explicit_advanced_configuration_selects_its_own_saved_interval(self):
        path = self.fixture.release_dir / "layers-12h.yaml"
        path.write_text(yaml.safe_dump({**self.layers, "raster_params": {"buffer": {"step_time": "12h"}}}))
        plan = self.study.layer_plan(path)
        rows = self.rows.copy()
        rows["point_id_end"] += 1000
        rows["timestamp_end"] += pd.Timedelta(hours=11)
        manifest = json.loads(self.study.manifest_path.read_text())
        manifest["preparation"]["12h"] = write_prepared_steps(
            self.study.study_dir, timescale="12h", steps=rows, support=self.fixture.fixture.support,
            step_spec=plan.step_spec, selected_splits=["train", "test_temporal"],
            sampler=asdict(self.sampler), sampler_hash=self.sampler_hash, rasters_hash=plan.rasters_hash,
        )
        self.study.manifest_path.write_text(json.dumps(manifest))
        for split in ("train", "test_temporal"):
            self._write_store(split, rows[rows["set"] == split].iloc[::-1], plan=plan)
        dataset = self.study.step_candidate_dataset(layers_config=path, split="test_temporal")
        batch = dataset.load_batch([0, 1, 2])
        self.assertEqual(dataset.step_time_s, 43200)
        self.assertEqual(batch["point_id_end"].tolist(), [1040, 1050, 1030])
        self.assertTrue(torch.all(batch["timestamp_end_ns"] - batch["timestamp_ns"] == 43200 * 10**9 + 1))

    def test_unversioned_public_and_benchmark_loaders_use_manifest_selection(self):
        directory = self.fixture.root / "studies/fixture"
        directory.mkdir(parents=True)
        shutil.copyfile(self.study.trajectories_path, directory / "trajectories.csv")
        study = Study("fixture", release=None, data_root=self.fixture.root)
        plan, sampler = study.layer_plan(), study._load_sampler(None)
        rows = self.rows[self.rows["set"] == "test_temporal"].iloc[::-1]
        self._write_store("test_temporal", rows, study_dir=directory, plan=plan, sampler=sampler)
        with patch("movebench.trajectories.read_prepared_steps", side_effect=AssertionError("released reader")):
            loader = study.step_candidate_loader("1h", layers=None, split="test_temporal", normalize_movement=False)
            self.assertEqual(next(iter(loader))["point_id_start"].tolist(), [50, 30, 60])
            self.assertEqual(next(iter(study.step_loader("1h", split="test_temporal")))["point_id_start"].tolist(), [30, 50])
        # The benchmark factory reads the same manifest context with its default normalization.
        self._write_store("train", self.rows[self.rows["set"] == "train"].iloc[::-1], study_dir=directory, plan=plan, sampler=sampler)
        dataset = step_candidates.step_candidate_dataset(DataSplit("test_temporal", {"band_ids": []}, {
            "kind": "points", "study_dir": directory, "trajectories_path": directory / "trajectories.csv",
            "plan": plan, "sampler": sampler,
        }))
        self.assertEqual(dataset.load_batch([0, 1, 2])["point_id_start"].tolist(), [50, 30, 60])

    def test_public_errors_precede_store_and_loader_access(self):
        manifest = json.loads(self.study.manifest_path.read_text())
        manifest["preparation"]["7d"] = {"status": "unsupported", "reason": "Too few observations."}
        self.study.manifest_path.write_text(json.dumps(manifest))
        with patch.object(Study, "step_candidate_dataset", side_effect=AssertionError("dataset")):
            with self.assertRaisesRegex(ValueError, "7d.*Too few observations"):
                self.study.step_candidate_loader("7d", layers="unknown")
            with self.assertRaisesRegex(ValueError, "No forecast steps.*test_individual"):
                self.study.step_candidate_loader("1h", layers="all", split="test-individual")
        self._write_store("train", self.rows.iloc[:0])
        dataset = self.study.step_candidate_dataset()
        self.assertEqual(dataset.load_batch([])["candidate_xy_m"].shape, (0, 3, 2))
        with patch.object(step_candidates, "step_candidate_loader", side_effect=AssertionError("loader")):
            for shuffle in (None, False, True):
                with self.assertRaisesRegex(ValueError, "No forecast steps.*train"):
                    self.study.step_candidate_loader("1h", layers="all", shuffle=shuffle)

    def test_training_and_discrete_prediction_with_complete_batches(self):
        train = self.study.step_candidate_loader("1h", layers="lite", batch_size=2, include_time=True)
        batch = next(iter(train))
        moved = ssf_grid._move_batch_to_device({**batch, "optional": None}, torch.device("meta"))
        self.assertIs(moved["individual_id"], batch["individual_id"])
        self.assertIsNone(moved["optional"])
        self.assertTrue(all(value.device.type == "meta" for value in moved.values() if isinstance(value, torch.Tensor)))
        model = ssf.LinearStepSelect(train.dataset.c_env, include_time=True)
        logits = model(batch)
        torch.testing.assert_close(
            ssf._loss_step_select(logits),
            torch.nn.functional.cross_entropy(logits, torch.full((len(logits),), logits.shape[1] - 1, dtype=torch.long)),
        )
        before = [value.detach().clone() for value in model.parameters()]
        runtime = ssf._ISSFRuntime(
            model=model, train_loader=train, eval_train_loader=train, eval_loader=train,
            early_stop_split_key="train", device=torch.device("cpu"), lr=.001, weight_decay=0.,
        )
        runtime.train_step(1)
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))
        ids, coords, probabilities = [], [], []
        model.eval()
        with torch.no_grad():
            for batch in self.study.step_candidate_loader(
                "1h", layers="lite", split="test_temporal", batch_size=2, shuffle=False, include_time=True,
                include_observed_endpoint=False,
            ):
                ids.append(batch["point_id_start"])
                coords.append(batch["candidate_xy_m"])
                probabilities.append(model(batch).softmax(dim=-1))
        predictions = {
            "prediction_kind": "discrete", "geometry": LOCAL_GEOMETRY,
            "point_id_start": torch.cat(ids), "coords_m": torch.cat(coords), "probs": torch.cat(probabilities),
        }
        self.assertEqual(predictions["point_id_start"].tolist(), [50, 30, 60])
        self.assertEqual(predictions["coords_m"].shape, (3, 2, 2))
        torch.testing.assert_close(predictions["probs"].sum(dim=1), torch.ones(3))
        shared = self.stores["test_temporal"][1]
        np.testing.assert_array_equal(
            predictions["coords_m"], np.stack([shared["candidate_x_m"], shared["candidate_y_m"]], axis=-1)[:, :-1],
        )
        per_step, summary = self.study.evaluate(predictions, timescale="1h", split="test_temporal")
        self.assertEqual([row["point_id_start"] for row in per_step], [50, 30, 60])
        self.assertEqual(summary["n_steps_scored"], 3)
        self.assertTrue(np.isfinite(summary["energy_score"]))


class PublicRasterLoaderTest(unittest.TestCase):
    def setUp(self):
        fixture = PublicCandidateLoaderTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture
        self.study = fixture.study
        self.rows = fixture.rows
        self.sampler = fixture.sampler
        release = fixture.fixture
        layers = {**fixture.layers, "layers": ["dem", "slope", "landsat_ndvi", "hii", "bioclim"]}
        (release.release_dir / "layers.yaml").write_text(yaml.safe_dump(layers))
        for name in ("slope", "hii", "bioclim"):
            release.definition["layer_definitions"][name] = asdict(REGISTRY.get(name))
        release.definition["shared_sources"] = {
            name: {"path": f"shared/{name}"} for name in ("hii", "bioclim")
        }
        release._write_definition()
        self.plan = self.study.layer_plan()
        self.raster_root = self.study.study_dir / "rasters" / self.plan.rasters_hash
        self.bounds = (-.05, -.05, .05, .05)
        yy, xx = np.mgrid[:101, :101]
        self.dem = (100. + xx * .4 + yy * .7).astype(np.float32)
        self.dem[45:49, 48:52] = -9999.
        self._write_tiff(self.raster_root / "tiles/dem/tile.tif", self.dem)
        (self.raster_root / "tiles/dem/index.json").write_text(json.dumps({"tiles": [{
            "file": "tile.tif", "bounds": dict(zip(
                ("min_lon", "min_lat", "max_lon", "max_lat"), self.bounds,
            )),
        }]}))
        for point_id in release.fixture.raw.point_id:
            values = np.stack([
                .1 * (index + 1) + xx * .0001 + yy * .0002 + int(point_id) * .00001
                for index in range(len(REGISTRY.get("landsat").bands))
            ]).astype(np.float32)
            values[:, 45:49, 48:52] = -9999.
            self._write_tiff(self.raster_root / f"chips/high_res/{point_id:05d}.tif", values)
        self._write_tiff(release.release_dir / "shared/hii/hii_2020-01-01.tif", 10. + xx * .02)
        for band in range(1, 20):
            self._write_tiff(release.release_dir / f"shared/bioclim/wc2.1_30s_bio_{band}.tif", band + yy * .03)
        self.stats_path = fixture.stores["train"][0] / "train_stats.json"
        stats = json.loads(self.stats_path.read_text())
        stats["band_stats"] = {band: {"mean": 2., "std": 3.} for band in self.plan.band_ids_in_order()}
        self.stats_path.write_text(json.dumps(stats))

    def _write_tiff(self, path, values, *, bounds=None):
        values = np.asarray(values, dtype=np.float32)
        if values.ndim == 2:
            values = values[None]
        count, height, width = values.shape
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            path, "w", driver="GTiff", count=count, height=height, width=width,
            dtype="float32", crs="EPSG:4326", nodata=-9999.,
            transform=from_bounds(*(self.bounds if bounds is None else bounds), width, height),
        ) as target:
            target.write(values)

    def test_released_batches_need_no_candidate_stores_or_raw_trajectories(self):
        indices, _ = subset_plan(self.plan, self.study._select_band_ids(self.plan, "lite"))
        reference = self.study.raster_dataset(split="test_temporal", mode="steps", output_hw=(5, 5))
        samples = [reference[idx] for idx in range(len(reference))]
        expected = steps.prepare_step_fields(reference.step_starts_df)
        expected.update(
            env=torch.stack([sample[0][indices] for sample in samples]),
            valid=torch.stack([sample[1][indices] for sample in samples]),
            target_hw=torch.stack([sample[2] for sample in samples]),
        )
        stats = self.stats_path.read_bytes()
        shutil.rmtree(self.study.study_dir / "points")
        self.stats_path.parent.mkdir(parents=True)
        self.stats_path.write_bytes(stats)
        self.study.trajectories_path.unlink()
        for target in (
            "movebench.trajectories.load_trajectories_csv",
            "movebench.trajectories.fit_train_step_support",
            "movebench.trajectories.select_step_starts_with_support",
            "movebench.datasets.rasters.load_trajectories_csv",
            "movebench.datasets.rasters.RasterDataset._select_reference_layer",
            "movebench.features.normalization.PointStoreReader",
            "movebench.features.normalization.load_point_store_manifest",
        ):
            self.enterContext(patch(target, side_effect=AssertionError(target)))
        for workers in (0, 1):
            with self.subTest(workers=workers):
                loader = self.study.step_raster_loader(
                    "1h", layers="lite", split="test-temporal", batch_size=2, num_workers=workers,
                )
                dataset = loader.dataset
                self.assertFalse(hasattr(dataset.rasters, "_ref_layer"))
                self.assertEqual(dataset.step_time_s, 3600)
                self.assertEqual(dataset.band_ids, [self.plan.band_ids_in_order()[idx] for idx in indices])
                self.assertEqual(dataset.output_hw, (5, 5))
                self.assertEqual(dataset.pixel_size_m, reference.pixel_size_m)
                self.assertEqual(dataset.geometry, LOCAL_GEOMETRY)
                batches = list(loader)
                self.assertEqual([len(batch["point_id_start"]) for batch in batches], [2, 1])
                actual = {
                    key: sum([batch[key] for batch in batches], []) if isinstance(value, list)
                    else torch.cat([batch[key] for batch in batches])
                    for key, value in expected.items()
                }
                self.fixture._assert_batch_equal(actual, expected)
                self.assertEqual(actual["point_id_start"].tolist(), [60, 30, 50])

    def test_shuffle_defaults_and_overrides_preserve_complete_raster_steps(self):
        for split in ("train", "test-temporal"):
            reference = self.study.step_raster_loader("1h", layers="hii", split=split, shuffle=False).dataset
            expected = {int(reference.collate([idx])["point_id_start"][0]): reference.collate([idx])
                        for idx in range(len(reference))}
            for options in ({}, {"shuffle": None}, {"shuffle": False}, {"shuffle": True}):
                with self.subTest(split=split, **options):
                    loader = self.study.step_raster_loader("1h", layers="hii", split=split, batch_size=2, **options)
                    shuffle = split == "train" if options.get("shuffle") is None else options["shuffle"]
                    self.assertIsInstance(loader.sampler, RandomSampler if shuffle else SequentialSampler)
                    point_ids = []
                    for batch in loader:
                        for index, point_id in enumerate(batch["point_id_start"].tolist()):
                            point_ids.append(point_id)
                            self.fixture._assert_batch_equal(
                                {key: value[index:index + 1] for key, value in batch.items()}, expected[point_id],
                            )
                    self.assertCountEqual(point_ids, expected)
                    if not shuffle:
                        self.assertEqual(point_ids, list(expected))

    def test_selected_sources_preserve_values_geometry_and_dependencies(self):
        for normalize in (False, True):
            full = self.study.raster_dataset(mode="steps", output_hw=(5, 5), normalize=normalize)
            env, valid, target, transform, crs = full[0]
            for selection in ("hii", "bioclim", "hii,bioclim", "dem,hii,bioclim", "slope", "ndvi", "lite", ["all"]):
                with self.subTest(selection=selection, normalize=normalize):
                    loader = self.study.step_raster_loader(
                        "1h", layers=selection, shuffle=False, normalize_env=normalize,
                    )
                    dataset = loader.dataset
                    indices, plan = subset_plan(self.plan, self.study._select_band_ids(self.plan, selection))
                    self.assertEqual(dataset.rasters.plan, plan)
                    self.assertEqual(plan.rasters_hash, self.plan.rasters_hash)
                    actual = dataset.rasters[0]
                    torch.testing.assert_close(actual[0], env[indices], rtol=0, atol=0)
                    torch.testing.assert_close(actual[1], valid[indices], rtol=0, atol=0)
                    torch.testing.assert_close(actual[2], target, rtol=0, atol=0)
                    self.assertEqual(actual[3:], (transform, crs))

    def test_local_tiff_only_selections_need_no_chips_or_tiles(self):
        expected = self.study.step_raster_loader("1h", layers="hii,bioclim", shuffle=False).dataset.collate([0])
        shutil.rmtree(self.raster_root)
        with patch.object(rasters.RasterDataset, "_select_reference_layer", side_effect=AssertionError("reference")):
            for selection, bands in (("hii", [0]), ("bioclim", list(range(1, 20))), ("hii,bioclim", list(range(20)))):
                with self.subTest(selection=selection):
                    batch = self.study.step_raster_loader("1h", layers=selection, shuffle=False).dataset.collate([0])
                    self.fixture._assert_batch_equal(batch, {
                        **expected, "env": expected["env"][:, bands], "valid": expected["valid"][:, bands],
                    })

    def test_public_errors_precede_raster_and_loader_access(self):
        manifest = json.loads(self.study.manifest_path.read_text())
        manifest["preparation"]["7d"] = {"status": "unsupported", "reason": "Too few observations."}
        self.study.manifest_path.write_text(json.dumps(manifest))
        with patch.object(rasters, "RasterDataset", side_effect=AssertionError("reader")):
            with self.assertRaisesRegex(ValueError, "7d.*Too few observations"):
                self.study.step_raster_loader("7d", layers="unknown")
            with self.assertRaisesRegex(ValueError, "No forecast steps.*test_individual"):
                self.study.step_raster_loader("1h", layers="all", split="test-individual")
            for layers in (None, []):
                with self.assertRaisesRegex(ValueError, "at least one environmental layer"):
                    self.study.step_raster_loader("1h", layers=layers)
            with self.assertRaisesRegex(ValueError, "Unknown layer"):
                self.study.step_raster_loader("1h", layers="unknown")
        _, empty = subset_plan(self.plan, [])
        with self.assertRaisesRegex(ValueError, "at least one environmental channel"):
            rasters.RasterDataset(
                study_dir=self.study.study_dir, trajectories_path=self.study.trajectories_path,
                split="train", plan=empty, mode="steps", normalize=False,
            )

    def test_unversioned_raster_steps_match_requested_split_selection(self):
        root = self.fixture.fixture.root
        directory = root / "studies/fixture"
        shutil.copytree(self.study.study_dir, directory)
        study = Study("fixture", release=None, data_root=root)
        with patch("movebench.trajectories.read_prepared_steps", side_effect=AssertionError("released steps")):
            for split, ids in (("train", [20]), ("test-temporal", [30, 50])):
                loader = study.step_raster_loader("1h", layers="dem", split=split, shuffle=False, normalize_env=False)
                batch = next(iter(loader))
                self.assertEqual(batch["point_id_start"].tolist(), ids)
                metadata = next(iter(study.step_loader("1h", split=split, shuffle=False)))
                self.fixture._assert_batch_equal({key: batch[key] for key in metadata}, metadata)
            with patch.object(rasters, "make_grid_loader", side_effect=AssertionError("loader")):
                with self.assertRaisesRegex(ValueError, "No valid step starts.*test_individual"):
                    study.step_raster_loader("1h", layers="dem", split="test-individual", normalize_env=False)

    def test_multipart_bounds_and_outside_grid_targets(self):
        rows = self.rows.copy()
        rows["start_lon"], rows["start_lat"] = 179.999, 0.
        rows["end_lon"], rows["end_lat"] = lonlat_from_local_xy_m(179.999, 0., 250., 100.)
        outside = rows["point_id_start"] == 30
        rows.loc[outside, ["end_lon", "end_lat"]] = lonlat_from_local_xy_m(179.999, 0., 10_000., 0.)
        rows.to_csv(self.study.study_dir / "steps-1h.csv", index=False)
        tiles = []
        for name, bounds, value in (("east", (179.95, -.05, 180., .05), 10.), ("west", (-180., -.05, -179.95, .05), 20.)):
            self._write_tiff(self.raster_root / f"tiles/dem/{name}.tif", np.full((101, 51), value), bounds=bounds)
            tiles.append({"file": f"{name}.tif", "bounds": dict(zip(("min_lon", "min_lat", "max_lon", "max_lat"), bounds))})
        (self.raster_root / "tiles/dem/index.json").write_text(json.dumps({"tiles": tiles}))
        dataset = self.study.step_raster_loader(
            "1h", layers="dem", split="test_temporal", normalize_env=False,
        ).dataset
        with patch.object(dataset.rasters.io, "load_layer", wraps=dataset.rasters.io.load_layer) as read:
            batch = dataset.collate([0])
        buffer = dataset.rasters.step_buffer_m + dataset.pixel_size_m / 2
        self.assertEqual(
            [call.kwargs["bounds_latlon"] for call in read.call_args_list],
            list(local_bounds_to_wgs84_parts(179.999, 0., (-buffer, -buffer, buffer, buffer))),
        )
        self.assertEqual(read.call_count, 2)
        self.assertTrue(batch["valid"].all())
        self.assertTrue(torch.any(batch["env"] == 10.))
        self.assertTrue(torch.any(batch["env"] == 20.))
        self.assertEqual(batch["target_hw"].sum(), 1.)
        torch.testing.assert_close(batch["truth_xy_m"], torch.tensor([[250., 100.]], dtype=torch.float64))
        self.assertEqual(dataset.collate([1])["target_hw"].sum(), 0.)

    def test_grid_helper_accepts_step_and_raster_loaders(self):
        state = {"gamma_used": True, "gamma_params": (2.3, 0., 170.),
                 "vonmises_used": True, "vonmises_params": (1.2, .3, 1.)}
        for split in ("train", "test_temporal"):
            with self.subTest(split=split):
                options = dict(split=split, batch_size=2, shuffle=False)
                step_loader = self.study.step_loader("1h", **options)
                raster_loader = self.study.step_raster_loader("1h", layers="hii", **options)
                predictions = [ssf_grid.build_ssf_grid_artifact(
                    loader=loader, sampler_state=state, device=torch.device("cpu"), model=None, feature_adapter=None,
                ) for loader in (step_loader, raster_loader)]
                self.fixture._assert_batch_equal(*predictions)
        empty = steps.StepDataset(
            study_dir=self.study.study_dir, trajectories_path=self.study.trajectories_path,
            split="test_individual", step_spec=self.plan.step_spec, prepared_timescale="1h", output_hw=(5, 5),
        )
        prediction = ssf_grid.build_ssf_grid_artifact(
            loader=steps.step_loader(empty, batch_size=2, shuffle=False, num_workers=0),
            sampler_state={}, device=torch.device("cpu"), model=None, feature_adapter=None,
        )
        self.assertEqual(prediction["scores"].shape, (0, 5, 5))
        self.assertEqual(prediction["point_id_start"].dtype, torch.int64)

    def test_issf_prediction_reuses_training_features_without_test_candidates(self):
        band_ids = self.study._select_band_ids(self.plan, "lite")
        inputs = {
            "study_dir": self.study.study_dir, "trajectories_path": self.study.trajectories_path,
            "plan": self.plan, "sampler": self.sampler, "prepared_timescale": "1h",
            "point_stores": {"test_temporal": {"manifest": SimpleNamespace(extraction={})}},
        }
        metadata = {"band_ids": band_ids, "output_hw": (5, 5)}
        train, test = (DataSplit(split, metadata, inputs) for split in ("train", "test_temporal"))
        shutil.rmtree(self.fixture.stores["test_temporal"][0])
        for include_time in (False, True):
            with self.subTest(include_time=include_time):
                features = step_candidates.step_candidate_dataset(train, include_time=include_time)
                method = ssf.linear_method(model_config={"include_time": include_time},
                                           hparams={"batch_size": 32, "prediction_num_workers": 0}, seed=0)
                method.train_, method.datasets_, method.device_ = train, {"train": features}, torch.device("cpu")
                method.sampler_state_ = {"num_candidates": 2, "gamma_used": True, "gamma_params": (2.3, 0., 170.),
                                         "vonmises_used": True, "vonmises_params": (1.2, .3, 1.)}
                method.model_ = ssf.LinearStepSelect(features.c_env, include_time=include_time)
                grid = rasters.grid_dataset(test, plan=features.plan, include_env=True)
                batch = grid.collate(range(len(grid)))
                lengths, angles = ssf_grid.movement_features_flat(
                    start_bearing_rad=batch["start_bearing_rad"].float(),
                    output_hw=grid.output_hw, pixel_size_m=grid.pixel_size_m,
                )
                expected = features.make_model_batch(
                    env=batch["env"].flatten(2), valid=batch["valid"].flatten(2),
                    step_length_m=lengths, turn_angle_rad=angles, timestamp_ns=batch["timestamp_ns"],
                )
                model_batches = []
                method.model_.register_forward_pre_hook(lambda _model, args: model_batches.append(args[0]))
                with (
                    patch.object(ssf, "step_candidate_dataset", side_effect=AssertionError("new candidate dataset")),
                    patch.object(features, "load_batch", side_effect=AssertionError("training candidates")),
                ):
                    prediction = method.predict(test)
                self.assertEqual(prediction["point_id_start"].tolist(), [60, 30, 50])
                self.assertEqual(prediction["scores"].shape, (3, 5, 5))
                self.assertEqual(len(model_batches), 1)
                self.fixture._assert_batch_equal(model_batches[0], expected)


if __name__ == "__main__":
    unittest.main()
