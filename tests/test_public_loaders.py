import json
import shutil
import unittest
from dataclasses import asdict
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import RandomSampler, SequentialSampler

from movebench import Study
from movebench.bench.evaluation.runner import _truth_xy_m_for_step
from movebench.datasets import steps
from movebench.datasets.points import _step_context
from movebench.datasets.types import DataSplit, StepInputs
from movebench.geometry import DEFAULT_OUTPUT_HW, LOCAL_GEOMETRY, grid_pixel_size_m
from movebench.layers import REGISTRY
from movebench.trajectories import (
    INDIVIDUAL_COL,
    arrival_bearing_rad,
    bearing_rad,
    geodesic_distance_m,
    load_step_rows,
    load_trajectories_csv,
)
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
                np.testing.assert_allclose(batch["prev_step_length_m"], 111.31949079327357, rtol=0, atol=1e-9)
                np.testing.assert_allclose(batch["prev_step_dt_s"], 3600.000000001, rtol=0, atol=0)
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

    def test_invalid_outlier_timestamp_does_not_add_baseline_validation(self):
        rows = self.fixture.steps
        shared = {
            "point_id_start": torch.tensor(rows.point_id_start.to_numpy()),
            "candidate_lon": torch.tensor(rows.end_lon.to_numpy(), dtype=torch.float32)[:, None],
            "candidate_lat": torch.tensor(rows.end_lat.to_numpy(), dtype=torch.float32)[:, None],
            "turn_angle_rad": torch.tensor(rows.turn_angle_rad.to_numpy(), dtype=torch.float32)[:, None],
        }
        path = self.study.trajectories_path
        expected = _step_context(shared, path)
        expected_fields = steps.prepare_step_fields(rows, path)
        raw = pd.read_csv(path)
        raw["manually-marked-outlier"] = False
        for timestamp, is_predecessor in (
            ("not-a-timestamp", False),
            ("2020-01-01 00:59:invalid", True),
        ):
            with self.subTest(timestamp=timestamp):
                outlier = {
                    **raw.iloc[0].to_dict(), "point_id": 999, "timestamp": timestamp,
                    "location-long": 0.0005, "manually-marked-outlier": True,
                }
                pd.concat([raw, pd.DataFrame([outlier])], ignore_index=True).to_csv(path, index=False)
                self.assertNotIn(999, load_trajectories_csv(path).point_id.tolist())
                context = _step_context(shared, path)
                lengths = expected["prev_step_length_m"].clone()
                if is_predecessor:
                    # The legacy predecessor rule includes outlier coordinates, but
                    # baselines do not need to parse their timestamp to use them.
                    lengths[0] = float(geodesic_distance_m(0., 0.0005, 0., 0.001))
                torch.testing.assert_close(context["prev_step_length_m"], lengths, rtol=0, atol=0)
                for field in ("point_id_start", "start_bearing_rad"):
                    torch.testing.assert_close(context[field], expected[field], rtol=0, atol=0)
                if not is_predecessor:
                    fields = steps.prepare_step_fields(rows, path)
                    for field, value in fields.items():
                        if isinstance(value, list):
                            self.assertEqual(value, expected_fields[field])
                        else:
                            torch.testing.assert_close(value, expected_fields[field], rtol=0, atol=0)

    def test_incoming_context_keeps_precision_and_crosses_gaps_splits_and_outliers(self):
        ids = np.array([11, 22, 33, 44], dtype=np.int64) + 2**53
        times = pd.Timestamp("2020-01-01T00:00:00.123456789Z") + pd.to_timedelta([0, 1, 12, 13], unit="h")
        raw = pd.DataFrame({
            "point_id": ids, "timestamp": times, INDIVIDUAL_COL: "007",
            "location-long": [-70., -69.999, -69.997, -69.996],
            "location-lat": [75., 75.0002, 75.0004, 75.0006],
            "set": ["train", "train", "test_temporal", "test_temporal"],
            "manually-marked-outlier": [False, True, False, False],
        })
        raw.iloc[[3, 1, 0, 2]].to_csv(self.fixture.raw_path, index=False)
        bearing = float(arrival_bearing_rad(75.0002, -69.999, 75.0004, -69.997))
        rows = pd.DataFrame({
            "point_id_start": ids[[2, 0]], "point_id_end": ids[[3, 1]],
            "timestamp": times[[2, 0]], "timestamp_end": times[[3, 1]],
            "start_lon": [-69.997, -70.], "start_lat": [75.0004, 75.],
            "end_lon": [-69.996, -69.999], "end_lat": [75.0006, 75.0002],
            "start_bearing": [bearing, float("nan")], INDIVIDUAL_COL: "007",
        })
        fields = steps.prepare_step_fields(rows, self.fixture.raw_path)
        self.assertEqual(fields["point_id_start"].tolist(), ids[[2, 0]].tolist())
        self.assertEqual(fields["timestamp_ns"].tolist(), times[[2, 0]].asi8.tolist())
        self.assertEqual(fields["individual_id"], ["007", "007"])
        self.assertEqual(fields["prev_step_dt_s"][0], 11 * 3600)
        self.assertTrue(torch.isnan(fields["prev_step_dt_s"][1]))
        self.assertEqual(fields["prev_step_length_m"][0], float(geodesic_distance_m(75.0002, -69.999, 75.0004, -69.997)))
        self.assertEqual(fields["start_bearing_rad"][0], bearing)
        headings = bearing_rad(rows.start_lat, rows.start_lon, rows.end_lat, rows.end_lon)
        turns = (headings - rows.start_bearing.to_numpy() + np.pi) % (2 * np.pi) - np.pi
        shared = {
            "point_id_start": fields["point_id_start"],
            "candidate_lon": fields["end_lonlat"][:, :1].float(),
            "candidate_lat": fields["end_lonlat"][:, 1:].float(),
            "turn_angle_rad": torch.tensor(turns, dtype=torch.float32)[:, None],
        }
        context = _step_context(shared, self.fixture.raw_path)
        torch.testing.assert_close(fields["prev_step_length_m"].float(), context["prev_step_length_m"], rtol=0, atol=0, equal_nan=True)
        # The new batch uses the saved bearing; the old baseline still reconstructs it
        # from rounded point-store coordinates and turns.
        self.assertGreater(abs(float(context["start_bearing_rad"][0]) - bearing), 1e-4)


if __name__ == "__main__":
    unittest.main()
