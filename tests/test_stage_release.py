import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

from movebench.layers import REGISTRY
from movebench.layers.config import load_layers_config
from movebench.release import load_release
from movebench.study import Study
from movebench.trajectories import read_prepared_steps
from scripts.stage_release import main, stage_release


class StageReleaseTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.input_dir = self.root / "source-studies"
        self.data_root = self.root / "data"
        self.config_dir = self.root / "configs"
        self.config_dir.mkdir()
        self.recipe_path = self.config_dir / "recipe.yaml"
        self.recipe = {
            "studies": ["land", "sea"],
            "named_sets": {"mini": ["land"], "marine": ["sea"]},
            "timescales": {},
            "sampler_config": "source-sampler.yaml",
            "splits": ["train", "test_temporal", "test_individual"],
            "unsupported": {
                study: {"7d": "Training tracks are too short."} for study in ("land", "sea")
            },
            "shared_sources": {"hii": {"path": "../shared/hii", "revision": 1}},
            "raster_revision": 1,
            "point_revision": 1,
        }
        for interval in ("1h", "12h", "7d"):
            settings = self.recipe["timescales"][interval] = {}
            for prefix, layers in (("", ["slope", "hii"]), ("marine_", ["bathymetry"])):
                filename = f"source-{prefix}{interval}.yaml"
                settings[f"{prefix}layers_config"] = filename
                (self.config_dir / filename).write_text(yaml.safe_dump({
                    "raster_params": {"buffer": {"step_time": interval}},
                    "layers": layers,
                }))
        (self.config_dir / "source-sampler.yaml").write_text(yaml.safe_dump({
            "version": 1, "type": "empirical", "num_candidates": 7, "random_seed": 3,
        }))
        self.recipe_path.write_text(yaml.safe_dump(self.recipe))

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
        for study in self.recipe["studies"]:
            directory = self.input_dir / study
            directory.mkdir(parents=True)
            pd.concat(tracks, ignore_index=True).to_csv(directory / "trajectories.csv", index=False)
            (directory / "manifest.json").write_text(json.dumps({
                "study_id": study, "created_at": "original",
                "trajectories": {"file": "trajectories.csv"},
                "preparation": {"old-interval": {"status": "unsupported"}},
            }))
            for folder in ("rasters", "points"):
                (directory / folder).mkdir()
                (directory / folder / "sentinel").write_bytes(b"existing data")
        self.source_bytes = {
            path: path.read_bytes() for path in self.input_dir.rglob("*") if path.is_file()
        }

    def test_staging_saves_two_intervals_and_unavailable_reason_without_touching_arrays(self):
        output = self.data_root / "releases" / "draft" / "studies" / "land"
        for folder in ("rasters", "points"):
            (output / folder).mkdir(parents=True)
            (output / folder / "sentinel").write_bytes(b"draft data")
        with (
            patch.object(Path, "rglob", side_effect=AssertionError("Must not walk data trees")),
            patch("movebench.layers.io.LayerIO", side_effect=AssertionError("Must not read rasters")),
            patch("movebench.features.points.extract_point_feature_stores", side_effect=AssertionError),
        ):
            staged = stage_release(
                release="draft", recipe=self.recipe_path, input_dir=self.input_dir,
                data_root=self.data_root, studies=["land"],
            )
        _, definition = load_release("draft", data_root=self.data_root)
        self.assertEqual(definition["status"], "draft")
        self.assertEqual(definition["studies"], ["land"])
        self.assertEqual(definition["named_sets"], {"mini": ["land"], "marine": []})
        self.assertEqual(set(definition["layer_definitions"]), {"slope", "dem", "hii"})
        self.assertEqual((staged / "sampler.yaml").read_bytes(),
                         (self.config_dir / "source-sampler.yaml").read_bytes())
        for interval in ("1h", "12h"):
            steps, _, record = read_prepared_steps(output, timescale=interval)
            self.assertGreater(len(steps), 0)
            self.assertEqual(len(record["input_hash"]), 64)
            self.assertEqual(record["selected_splits"], self.recipe["splits"])
            self.assertEqual((staged / f"layers-{interval}.yaml").read_bytes(),
                             (self.config_dir / f"source-{interval}.yaml").read_bytes())
        steps, _, record = read_prepared_steps(output, timescale="1h")
        self.assertEqual(steps["point_id_start"].tolist(), [20, 10, 60, 30, 50, 40])
        self.assertEqual(record["sampler"]["n_valid_lengths_train"], 1)
        self.assertEqual(record["split_counts"]["train"], 2)
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(set(manifest["preparation"]), {"1h", "12h", "7d"})
        self.assertEqual(manifest["preparation"]["7d"], {
            "status": "unsupported", "reason": "Training tracks are too short.",
        })
        self.assertFalse((output / "steps-7d.csv").exists())
        self.assertEqual(Study("land", release="draft", data_root=self.data_root).study_dir, output)
        for path, content in self.source_bytes.items():
            self.assertEqual(path.read_bytes(), content)
        for folder in ("rasters", "points"):
            self.assertEqual((output / folder / "sentinel").read_bytes(), b"draft data")

    def test_draft_can_be_staged_again_from_its_own_edited_files(self):
        staged = stage_release(
            release="draft", recipe=self.recipe_path, input_dir=self.input_dir,
            data_root=self.data_root, studies=["land"],
        )
        output = staged / "studies" / "land"
        _, _, before = read_prepared_steps(output, timescale="1h")
        sampler_path = staged / "sampler.yaml"
        sampler = yaml.safe_load(sampler_path.read_text())
        sampler["num_candidates"] = 13
        sampler_path.write_text(yaml.safe_dump(sampler))
        stage_release(
            release="draft", recipe=staged / "release.yaml", input_dir=staged / "studies",
            data_root=self.data_root, timescales=["1h"],
        )
        _, _, after = read_prepared_steps(output, timescale="1h")
        self.assertEqual(after["sampler"]["num_candidates"], 13)
        self.assertNotEqual(after["input_hash"], before["input_hash"])
        self.assertEqual(after["examples_sha256"], before["examples_sha256"])
        self.assertEqual(set(json.loads((output / "manifest.json").read_text())["preparation"]), {"1h"})
        self.assertEqual(set(load_release("draft", data_root=self.data_root)[1]["timescales"]), {"1h"})
        for path, content in self.source_bytes.items():
            self.assertEqual(path.read_bytes(), content)

    def test_fingerprint_tracks_inputs_but_ignores_release_name_and_locations(self):
        hashes = []
        for index in range(5):
            if index == 1:
                self.recipe["shared_sources"]["hii"]["path"] = "../other-location"
            if index == 2:
                self.recipe["shared_sources"]["hii"]["revision"] += 1
            if index == 3:
                self.recipe["point_revision"] += 1
            self.recipe_path.write_text(yaml.safe_dump(self.recipe))
            dem = REGISTRY.get("dem")
            if index == 4:
                dem = replace(dem, gee_collection="changed-source-collection")
            with patch.dict(REGISTRY._layers, {"dem": dem}):
                staged = stage_release(
                    release=f"draft-{index}", recipe=self.recipe_path, input_dir=self.input_dir,
                    data_root=self.root / f"root-{index}", studies=["land"], timescales=["1h"],
                )
            _, _, record = read_prepared_steps(staged / "studies" / "land", timescale="1h")
            hashes.append(record["input_hash"])
        self.assertEqual(hashes[0], hashes[1])
        self.assertEqual(len(set(hashes)), 4)

    def test_command_selects_marine_study_and_intervals(self):
        paths_config = self.root / "paths.yaml"
        paths_config.write_text(yaml.safe_dump({"data_root": str(self.data_root)}))
        with patch.dict("os.environ", clear=True), redirect_stdout(io.StringIO()):
            self.assertEqual(main([
                "--release", "draft", "--recipe", str(self.recipe_path),
                "--input-dir", str(self.input_dir), "--paths-config", str(paths_config),
                "--studies", "sea", "--timescales", "1h,12h",
            ]), 0)
        directory, definition = load_release("draft", data_root=self.data_root)
        self.assertEqual(definition["studies"], ["sea"])
        self.assertEqual(set(definition["layer_definitions"]), {"bathymetry"})
        for interval in ("1h", "12h"):
            _, _, record = read_prepared_steps(directory / "studies" / "sea", timescale=interval)
            cfg = load_layers_config(self.config_dir / f"source-marine_{interval}.yaml")
            self.assertEqual(record["rasters_hash"], REGISTRY.resolve(cfg).rasters_hash)
        self.assertFalse((directory / "studies" / "land").exists())

    def test_unknown_selection_final_release_and_unexpected_preparation_failure_raise(self):
        options = dict(
            release="draft", recipe=self.recipe_path, input_dir=self.input_dir,
            data_root=self.data_root,
        )
        for selection in ({"studies": ["missing"]}, {"timescales": ["missing"]}):
            with self.subTest(selection=selection), self.assertRaisesRegex(ValueError, "Unknown"):
                stage_release(**options, **selection)
        self.assertFalse(self.data_root.exists())
        staged = stage_release(**options, studies=["land"], timescales=["1h"])
        definition_path = staged / "release.yaml"
        definition = yaml.safe_load(definition_path.read_text())
        definition["status"] = "final"
        definition_path.write_text(yaml.safe_dump(definition))
        before = {path: path.read_bytes() for path in staged.rglob("*") if path.is_file()}
        with self.assertRaisesRegex(ValueError, "final release"):
            stage_release(**options)
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)
        observations_path = self.input_dir / "land" / "trajectories.csv"
        observations = pd.read_csv(observations_path)
        observations["set"] = "test_temporal"
        observations.to_csv(observations_path, index=False)
        options["release"] = "other-draft"
        with self.assertRaisesRegex(ValueError, "no train split"):
            stage_release(**options, studies=["land"], timescales=["1h"])

    def test_v1_recipe_has_the_accepted_inventory_and_existing_configurations(self):
        recipe_path = Path(__file__).resolve().parents[1] / "configs/releases/1.0.0.yaml"
        recipe = yaml.safe_load(recipe_path.read_text())
        self.assertEqual(len(set(recipe["studies"])), 147)
        self.assertEqual(sum(len(items) for items in recipe["unsupported"].values()), 21)
        for interval, count in (("1h", 129), ("12h", 146), ("1d", 147), ("7d", 145)):
            available = sum(interval not in recipe["unsupported"].get(study, {})
                            for study in recipe["studies"])
            self.assertEqual(available, count)
            for filename in recipe["timescales"][interval].values():
                REGISTRY.resolve(load_layers_config(recipe_path.parent / filename))


if __name__ == "__main__":
    unittest.main()
