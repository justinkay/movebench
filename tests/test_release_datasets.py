import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

from movebench.bench import artifacts, config
from movebench import evaluation as scoring, trajectories
from movebench.bench.evaluation import runner as evaluation
from movebench.datasets import deepssf_gpu, points
from movebench.datasets.rasters import StepRasterDataset
from movebench.datasets.types import DataSplit
from movebench.features.points import restore_sampler_state
from movebench.models import deepssf, moveformer
from movebench.models.baselines import RandomWalk
from movebench.study import Study
from movebench.trajectories import read_prepared_steps
from stage_release import stage_release


class ReleaseDatasetsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data_root = self.root / "data"
        source = self.data_root / "studies" / "fixture"
        source.mkdir(parents=True)
        tracks = []
        for animal, frequency, offset in (("hourly", "h", 0), ("slow", "12h", 100)):
            tracks.append(pd.DataFrame({
                "point_id": [point + offset for point in (80, 20, 70, 10, 60, 30, 50, 40, 90)],
                "timestamp": pd.date_range("2020-01-01", periods=9, freq=frequency),
                "individual-local-identifier": animal,
                "location-long": [0, .001, .003, .006, .007, .008, .009, .010, .011],
                "location-lat": 0.,
                "set": ["train"] * 4 + ["test_temporal"] * 4 + ["test_individual"],
            }))
        pd.concat(tracks, ignore_index=True).to_csv(source / "trajectories.csv", index=False)
        (source / "manifest.json").write_text(json.dumps({"study_id": "fixture"}))
        recipe = {
            "studies": ["fixture"], "timescales": {},
            "sampler_config": "sampler.yaml",
            "splits": ["train", "test_temporal"],
            "raster_revision": 1, "point_revision": 1,
        }
        for interval in ("1h", "12h"):
            filename = f"layers-{interval}.yaml"
            (self.root / filename).write_text(yaml.safe_dump({
                "layers": ["dem"], "raster_params": {"buffer": {"step_time": interval}},
            }))
            recipe["timescales"][interval] = {
                "layers_config": filename, "marine_layers_config": filename,
            }
        (self.root / "sampler.yaml").write_text(yaml.safe_dump({
            "version": 1, "type": "empirical", "num_candidates": 7, "random_seed": 3,
        }))
        recipe_path = self.root / "recipe.yaml"
        recipe_path.write_text(yaml.safe_dump(recipe))
        release_dir = stage_release(
            release="1.0.0", recipe=recipe_path, input_dir=source.parent,
            data_root=self.data_root,
        )
        definition = yaml.safe_load((release_dir / "release.yaml").read_text())
        definition["status"] = "final"
        (release_dir / "release.yaml").write_text(yaml.safe_dump(definition))
        self.study = Study("fixture", release="1.0.0", data_root=self.data_root)
        self.plan = self.study.layer_plan()
        self.steps, self.support, self.record = read_prepared_steps(
            self.study.study_dir, timescale="1h"
        )
        self.catalog = deepssf_gpu.AlphaEarthCatalog((
            deepssf_gpu.AlphaEarthGroup(0, "fixture", None, ()),
        ))
        self.metadata = {"study_id": "fixture", "timescale": "1h", "output_hw": (5, 5)}
        manifest = SimpleNamespace(
            sampler=self.record["sampler"],
            extraction={"selected_splits": recipe["splits"]},
        )
        self.inputs = {
            "kind": "points", "study_dir": self.study.study_dir,
            "trajectories_path": self.study.trajectories_path,
            "plan": self.plan, "sampler": self.study._load_sampler(None),
            "prepared_timescale": "1h",
            "point_stores": {split: {"manifest": manifest} for split in recipe["splits"]},
        }
        self.train = DataSplit("train", self.metadata, self.inputs)

    def forbid_preparation(self):
        for target in (
            "movebench.trajectories.fit_train_step_support",
            "movebench.trajectories.select_step_starts_with_support",
            "movebench.datasets.deepssf_gpu.fit_interval_step_support",
            "movebench.datasets.deepssf_gpu.select_step_starts_with_support",
            "movebench.datasets.points.training_steps",
            "movebench.features.points.build_train_sampler",
        ):
            self.enterContext(patch(target, side_effect=AssertionError(target)))

    def test_released_cpu_and_gpu_readers_use_saved_rows_and_limits(self):
        self.forbid_preparation()
        self.assertEqual(self.steps["point_id_start"].tolist(), [20, 10, 60, 30, 50])
        for split in ("train", "test_temporal"):
            with self.subTest(split=split):
                expected = self.steps[self.steps["set"] == split].reset_index(drop=True)
                cpu = self.study.deepssf_dataset(
                    split=split, normalize=False, output_hw=(5, 5), selected_splits=[split]
                )
                gpu = deepssf_gpu.build_deepssf_gpu_datasets(
                    study_id="fixture", trajectories_path=self.study.trajectories_path,
                    plan=self.plan, splits=[split], catalog=self.catalog,
                    output_hw=(5, 5), prepared_timescale="1h",
                )[split]
                pd.testing.assert_frame_equal(cpu.rasters.step_starts_df, expected, check_exact=True)
                grid = StepRasterDataset(cpu.rasters, include_env=False)
                self.assertEqual(
                    list(moveformer._grid_step_rows_by_point_id(grid)),
                    expected["point_id_start"].tolist(),
                )
                self.assertEqual(cpu.rasters.step_buffer_m, self.support.max_step_length_m)
                self.assertEqual(gpu.step_buffer_m, self.support.max_step_length_m)
                self.assertEqual(gpu.pixel_size_m, cpu.rasters.pixel_size_m)
                self.assertEqual(gpu.point_ids.tolist(), expected["point_id_start"].tolist())
                np.testing.assert_array_equal(
                    gpu.endpoints, expected[["end_lon", "end_lat"]].to_numpy()
                )
                torch.testing.assert_close(gpu.scalars, cpu._time)
                torch.testing.assert_close(gpu.bearing[:, 0], cpu._bearing)
        expected, support, _ = read_prepared_steps(self.study.study_dir, timescale="12h", splits=["train"])
        explicit = self.study.raster_dataset(
            layers_config=self.root / "layers-12h.yaml", mode="steps", normalize=False
        )
        pd.testing.assert_frame_equal(
            explicit.step_starts_df, expected.reset_index(drop=True), check_exact=True
        )
        self.assertEqual(explicit.step_buffer_m, support.max_step_length_m)
        self.assertNotEqual(explicit.step_starts_df["point_id_start"].tolist(), [20, 10])

    def test_random_walk_restores_training_sampler_and_predicts_saved_rows(self):
        self.forbid_preparation()
        self.assertEqual(self.record["sampler"]["n_valid_lengths_train"], 1)
        self.assertEqual(self.record["split_counts"]["train"], 2)
        expected = restore_sampler_state(self.record["sampler"])
        method = RandomWalk(model_config={}, hparams={"batch_size": 2}, seed=0)
        method.fit(self.train, None, work_dir=self.root)
        np.testing.assert_array_equal(method.sampler_state_["valid_lengths"], expected["valid_lengths"])
        np.testing.assert_array_equal(method.sampler_state_["valid_turns"], expected["valid_turns"])
        prediction = method.predict(DataSplit("test_temporal", self.metadata, self.inputs))
        self.assertEqual(prediction["point_id_start"].tolist(), [60, 30, 50])
        self.assertEqual(tuple(prediction["scores"].shape), (3, 5, 5))

    def test_gpu_training_setup_passes_the_saved_interval_to_the_reader(self):
        self.forbid_preparation()
        inputs = {
            **self.inputs, "kind": "gpu", "catalog": self.catalog,
            "channel_indices": [0], "selected_splits": ("train", "test_temporal"),
        }
        with (
            patch.object(deepssf, "AlphaEarthGPUCache"),
            patch.object(deepssf, "make_deepssf_gpu_loader", return_value=[]),
        ):
            prepared = deepssf.PreparedRasters(
                DataSplit("train", self.metadata, inputs),
                batch_size=2, seed=0, device=torch.device("cpu"),
            )
        self.assertEqual(prepared.datasets["train"].point_ids.tolist(), [20, 10])
        self.assertEqual(prepared.datasets["test_temporal"].point_ids.tolist(), [60, 30, 50])

    def test_missing_release_records_never_trigger_new_preparation(self):
        self.forbid_preparation()
        manifest_path = self.study.manifest_path
        original = manifest_path.read_text()
        manifest = json.loads(original)
        del manifest["preparation"]["1h"]
        manifest_path.write_text(json.dumps(manifest))
        readers = (
            lambda: self.study.deepssf_dataset(normalize=False),
            lambda: points.training_sampler(self.train),
            lambda: deepssf_gpu.build_deepssf_gpu_datasets(
                study_id="fixture", trajectories_path=self.study.trajectories_path,
                plan=self.plan, splits=["train"], catalog=self.catalog,
                output_hw=(5, 5), prepared_timescale="1h",
            ),
        )
        for reader in readers:
            with self.assertRaises(KeyError):
                reader()
        manifest_path.write_text(original)
        (self.study.study_dir / "steps-1h.csv").unlink()
        for reader in readers:
            with self.assertRaises(FileNotFoundError):
                reader()

    def test_unversioned_preparation_and_raw_point_mode_keep_their_existing_rows(self):
        unversioned = Study("fixture", release=None, data_root=self.data_root)
        dataset = unversioned.raster_dataset(
            layers_config=self.root / "layers-1h.yaml", mode="steps", normalize=False
        )
        self.assertEqual(dataset.step_starts_df["point_id_start"].tolist(), [20])
        inputs = {key: value for key, value in self.inputs.items() if key != "prepared_timescale"}
        inputs["study_dir"] = unversioned.study_dir
        inputs["trajectories_path"] = unversioned.trajectories_path
        state = points.training_sampler(DataSplit("train", self.metadata, inputs))
        expected = restore_sampler_state(self.record["sampler"])
        np.testing.assert_array_equal(state["valid_lengths"], expected["valid_lengths"])
        np.testing.assert_array_equal(state["valid_turns"], expected["valid_turns"])
        self.forbid_preparation()
        self.study.manifest_path.unlink()
        raw = self.study.raster_dataset(mode="points", normalize=False)
        self.assertEqual([row.point_id for row in raw._rows], [80, 20, 70, 10, 180, 120, 170, 110])

    def test_benchmark_counts_and_answers_use_each_releases_saved_steps(self):
        self.addCleanup(config.resolve_timescale.cache_clear)
        self.addCleanup(artifacts._train_step_count.cache_clear)
        for target in ("fit_interval_step_support", "select_step_starts_with_support"):
            self.enterContext(patch.object(artifacts, target, side_effect=AssertionError(target)))
            self.enterContext(patch.object(trajectories, target, side_effect=AssertionError(target)))
        source = self.study.study_dir.parent.parent
        selections = [
            (self.data_root, "1.0.0", self.steps),
            (self.data_root, "1.1.0", self.steps.iloc[1:4].copy()),
            (self.root / "other-data", "1.0.0", self.steps.iloc[2:].copy()),
        ]
        for root, version, expected in selections:
            directory = root / "releases" / version
            if directory != source:
                shutil.copytree(source, directory)
                definition = yaml.safe_load((directory / "release.yaml").read_text())
                definition["release"] = version
                (directory / "release.yaml").write_text(yaml.safe_dump(definition))
                study_dir = directory / "studies/fixture"
                expected["end_lat"] = .0001
                expected.to_csv(study_dir / "steps-1h.csv", index=False)
                manifest = json.loads((study_dir / "manifest.json").read_text())
                manifest["preparation"]["1h"]["split_counts"] = expected["set"].value_counts().to_dict()
                (study_dir / "manifest.json").write_text(json.dumps(manifest))
            selection = {"release": version, "data_root": str(root)}
            with self.subTest(**selection):
                self.assertEqual(artifacts._train_step_count("fixture", "1h", **selection),
                                 int((expected["set"] == "train").sum()))
                payload = {"study_id": "fixture", "timescale": "1h", "geometry": scoring.LOCAL_GEOMETRY, **selection}
                inputs = evaluation._evaluation_inputs(run_payload=payload, split_key="test_temporal")
                rows = scoring._support_rows(
                    inputs["steps"], output_hw=inputs["output_hw"], buffer_m=inputs["support_buffer_m"]
                )
                answers = expected[expected["set"] == "test_temporal"]
                self.assertEqual([row["point_id_start"] for row in rows], answers["point_id_start"].tolist())
                self.assertEqual(inputs["support_buffer_m"], self.support.max_step_length_m)
                for row, answer in zip(rows, answers.itertuples(index=False)):
                    torch.testing.assert_close(row["truth_xy_m"], scoring._truth_xy_m_for_step(
                        answer.start_lon, answer.start_lat, answer.end_lon, answer.end_lat
                    ))
                (directory / "studies/fixture/steps-1h.csv").unlink()
                with self.assertRaises(FileNotFoundError):
                    evaluation._evaluation_inputs(run_payload=payload, split_key="test_temporal")


if __name__ == "__main__":
    unittest.main()
