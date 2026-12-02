import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import yaml

from movebench import extract, paths, release
from movebench.datasets import deepssf, moveformer, rasters, step_candidates
from movebench.features.config import SamplerConfig
from movebench.layers import REGISTRY
from movebench.study import (
    MARINE_STUDIES,
    MINI_STUDIES,
    Study,
    is_named_study_set,
    resolve_study_selection,
)


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.data_root = self.directory / "data"
        self.repo = self.directory / "repo"
        self.repo.mkdir()
        for context in (
            patch.dict(os.environ),
            patch.object(paths, "repo_root", return_value=self.repo),
        ):
            context.start()
            self.addCleanup(context.stop)
        os.environ.pop("MOVEBENCH_DATA_ROOT", None)
        os.environ.pop("MOVEBENCH_PATHS_CONFIG", None)
        self.first = self.data_root / "releases" / "1.0.0"
        self.second = self.data_root / "releases" / "1.1.0"
        self._write_release(self.first, "1.0.0", marine="sea", candidates=7)
        self._write_release(self.second, "1.1.0", marine="land", candidates=11)

    def _write_release(self, directory, version, *, marine, candidates):
        directory.mkdir(parents=True, exist_ok=True)
        definition = {
            "release": version,
            "status": "draft",
            "studies": ["land", "sea", "not-installed"],
            "named_sets": {"mini": [marine], "marine": [marine]},
            "timescales": {},
            "sampler_config": "sampler.yaml",
        }
        for interval in ("1h", "12h"):
            definition["timescales"][interval] = {
                "layers_config": f"layers-{interval}.yaml",
                "marine_layers_config": f"marine-layers-{interval}.yaml",
            }
            for prefix, layer in (("", "dem"), ("marine-", "hii")):
                (directory / f"{prefix}layers-{interval}.yaml").write_text(
                    yaml.safe_dump({
                        "raster_params": {"buffer": {"step_time": interval}},
                        "layers": [layer],
                    })
                )
        (directory / "release.yaml").write_text(yaml.safe_dump(definition))
        (directory / "sampler.yaml").write_text(yaml.safe_dump({
            "version": 1,
            "type": "empirical",
            "num_candidates": candidates,
            "random_seed": 3,
        }))

    def _install_study(self, directory, name="land"):
        study_dir = directory / "studies" / name
        study_dir.mkdir(parents=True, exist_ok=True)
        (study_dir / "trajectories.csv").touch()
        return study_dir

    def test_data_root_priority_and_optional_shared_paths(self):
        config = self.repo / "configs" / "paths.yaml"
        config.parent.mkdir()
        config.write_text("data_root: configured\nhii: shared-hii\n")
        self.assertEqual(paths.data_root(), Path("configured"))
        self.assertEqual(paths.get_path("hii"), Path("shared-hii"))
        with self.assertRaises(KeyError):
            paths.get_path("bioclim")
        os.environ["MOVEBENCH_DATA_ROOT"] = "environment"
        self.assertEqual(paths.data_root(), Path("environment"))
        self.assertEqual(paths.data_root("explicit"), Path("explicit"))
        os.environ.pop("MOVEBENCH_DATA_ROOT")
        custom = self.directory / "paths.yaml"
        custom.write_text("data_root: custom\n")
        os.environ["MOVEBENCH_PATHS_CONFIG"] = str(custom)
        self.assertEqual(paths.data_root(), Path("custom"))

    def test_missing_default_paths_config_uses_data_but_explicit_missing_file_fails(self):
        self.assertEqual(paths.data_root(), Path("data"))
        os.environ["MOVEBENCH_PATHS_CONFIG"] = str(self.directory / "missing.yaml")
        with self.assertRaises(FileNotFoundError):
            paths.data_root()

    def test_study_selection_uses_local_settings_before_study_data_is_downloaded(self):
        self.assertFalse((self.first / "studies").exists())
        for version, marine in (("1.0.0", "sea"), ("1.1.0", "land")):
            with self.subTest(version=version):
                options = {"release": version, "data_root": self.data_root}
                self.assertEqual(
                    Study.list_available(**options), ["land", "sea", "not-installed"]
                )
                self.assertEqual(resolve_study_selection("mini", **options), [marine])
                self.assertEqual(resolve_study_selection("marine", **options), [marine])
                self.assertEqual(
                    resolve_study_selection(["land,sea", "all", "land"], **options),
                    ["land", "sea", "not-installed"],
                )
                self.assertEqual(
                    resolve_study_selection(None, **options), Study.list_available(**options)
                )
                self.assertTrue(is_named_study_set("MARINE", **options))
                self.assertFalse(is_named_study_set("unknown", **options))
                with self.assertRaisesRegex(ValueError, "not in release"):
                    resolve_study_selection("unknown", **options)

    def test_study_paths_follow_release_and_data_root_selection(self):
        for directory in (self.data_root, self.first, self.second):
            self._install_study(directory)
        os.environ["MOVEBENCH_DATA_ROOT"] = str(self.data_root)
        default = Study("land")
        unversioned = Study("land", release=None)
        first = Study("land", release="1.0.0")
        second = Study("land", release="1.1.0")
        self.assertEqual(release.LATEST_RELEASE, "1.0.0")
        self.assertEqual(default, first)
        for study, directory in (
            (default, self.first), (unversioned, self.data_root), (second, self.second)
        ):
            self.assertEqual(study.study_dir, directory / "studies" / "land")
            self.assertEqual(study.trajectories_path, study.study_dir / "trajectories.csv")
        self.assertNotEqual(first, second)
        other_root = self.directory / "other-data"
        self._install_study(other_root)
        self.assertEqual(
            Study("land", release=None, data_root=other_root).study_dir,
            other_root / "studies" / "land",
        )

    def test_unversioned_selection_keeps_installed_studies_and_existing_groups(self):
        self._install_study(self.data_root, MINI_STUDIES[0])
        self._install_study(self.data_root, "custom")
        options = {"release": None, "data_root": self.data_root}
        self.assertEqual(resolve_study_selection("mini", **options), [MINI_STUDIES[0]])
        self.assertEqual(
            Study.list_available(**options), sorted([MINI_STUDIES[0], "custom"])
        )
        self.assertEqual(resolve_study_selection("custom", **options), ["custom"])

    def test_saved_layer_settings_follow_interval_and_release_marine_group(self):
        for directory, version, marine in (
            (self.first, "1.0.0", "sea"), (self.second, "1.1.0", "land")
        ):
            for name in ("land", "sea"):
                with self.subTest(version=version, study=name):
                    self._install_study(directory, name)
                    study = Study(name, release=version, data_root=self.data_root)
                    for interval, seconds in (("1h", 3600), ("12h", 43200)):
                        plan = study.layer_plan(timescale=interval)
                        self.assertEqual(plan.step_spec.step_time_s, seconds)
                        self.assertEqual(
                            plan.layers_in_order, ["hii" if name == marine else "dem"]
                        )
                    io = study.layer_io(timescale="12h")
                    self.assertEqual(io.study_dir, study.study_dir)
                    self.assertEqual(io.plan.step_spec.step_time_s, 43200)
                    with self.assertRaises(KeyError):
                        study.layer_plan(timescale="7d")

    def test_draft_and_unversioned_readers_use_current_layer_definitions(self):
        for directory in (self.data_root, self.first):
            self._install_study(directory)
        changed_dem = replace(REGISTRY.get("dem"), bands=["new_elevation"])
        with patch.dict(REGISTRY._layers, {"dem": changed_dem}):
            for version in (None, "1.0.0"):
                study = Study("land", release=version, data_root=self.data_root)
                reader = study.layer_io(self.first / "layers-1h.yaml")
                self.assertEqual(reader.plan.band_ids_in_order(), ["dem.new_elevation"])
                self.assertEqual(reader.registry.get("dem"), changed_dem)

    def test_dataset_methods_receive_release_directory_layers_and_sampler(self):
        self._install_study(self.first, "sea")
        study = Study("sea", release="1.0.0", data_root=self.data_root)
        cases = (
            ("raster_dataset", rasters, "RasterDataset"),
            ("step_candidate_dataset", step_candidates, "StepCandidateDataset"),
            ("moveformer_dataset", moveformer, "MoveFormerPointStoreDataset"),
        )
        for method, module, constructor_name in cases:
            with self.subTest(method=method), patch.object(module, constructor_name) as ctor:
                result = getattr(study, method)(timescale="12h")
                self.assertIs(result, ctor.return_value)
                arguments = ctor.call_args.kwargs
                self.assertEqual(arguments["study_dir"], study.study_dir)
                self.assertEqual(arguments["trajectories_path"], study.trajectories_path)
                self.assertEqual(arguments["plan"].step_spec.step_time_s, 43200)
                self.assertEqual(arguments["plan"].layers_in_order, ["hii"])
                self.assertEqual(arguments["sampler_config"], SamplerConfig("empirical", 7, 3))
        with (
            patch.object(rasters, "RasterDataset") as chip_type,
            patch.object(deepssf, "DeepSSFDataset") as dataset_type,
        ):
            self.assertIs(study.deepssf_dataset(timescale="12h"), dataset_type.return_value)
            dataset_type.assert_called_once_with(chip_type.return_value)
            arguments = chip_type.call_args.kwargs
            self.assertEqual(arguments["plan"].step_spec.step_time_s, 43200)
            self.assertEqual(arguments["sampler_config"], SamplerConfig("empirical", 7, 3))

    def test_explicit_settings_supply_their_own_interval(self):
        self._install_study(self.data_root)
        self._install_study(self.first)
        custom = self.directory / "layers.yaml"
        custom.write_text(yaml.safe_dump({
            "raster_params": {"buffer": {"step_time": "1d"}}, "layers": ["dem"]
        }))
        sampler = SamplerConfig("empirical", 17, 99)
        for version in (None, "1.0.0"):
            with self.subTest(release=version), patch.object(step_candidates, "StepCandidateDataset") as ctor:
                study = Study("land", release=version, data_root=self.data_root)
                study.step_candidate_dataset(
                    timescale="12h", layers_config=custom, sampler_config=sampler
                )
                self.assertEqual(ctor.call_args.kwargs["plan"].step_spec.step_time_s, 86400)
                self.assertIs(ctor.call_args.kwargs["sampler_config"], sampler)
                self.assertEqual(ctor.call_args.kwargs["prepared_timescale"], "1d" if version else None)

    def test_unversioned_dataset_defaults_are_preserved(self):
        self._install_study(self.data_root)
        study = Study("land", release=None, data_root=self.data_root)
        self.assertEqual(study.layer_plan().step_spec.step_time_s, 3600)
        self.assertNotIn("alphaearth_embeddings", study.layer_plan().layers_in_order)
        with patch.object(step_candidates, "StepCandidateDataset") as ctor:
            study.step_candidate_dataset()
            self.assertEqual(
                ctor.call_args.kwargs["sampler_config"], SamplerConfig("parametric", 100, 0)
            )
        with patch.object(rasters, "RasterDataset") as ctor:
            study.raster_dataset(normalize=False)
            self.assertIsNone(ctor.call_args.kwargs["sampler_config"])

    def test_unversioned_datasets_select_interval_and_marine_settings(self):
        for name in ("land", MARINE_STUDIES[0]):
            self._install_study(self.data_root, name)
            study = Study(name, release=None, data_root=self.data_root)
            for interval, seconds in (("12h", 43200), ("1d", 86400), ("7d", 604800)):
                with (
                    self.subTest(study=name, interval=interval),
                    patch.object(step_candidates, "StepCandidateDataset") as ctor,
                ):
                    study.step_candidate_dataset(timescale=interval)
                    plan = ctor.call_args.kwargs["plan"]
                    self.assertEqual(plan.step_spec.step_time_s, seconds)
                    self.assertIn("alphaearth_embeddings", plan.layers_in_order)
                    self.assertEqual("bathymetry" in plan.layers_in_order, name != "land")
                    self.assertEqual(ctor.call_args.kwargs["study_dir"], study.study_dir)

    def test_missing_saved_layer_settings_raise(self):
        self._install_study(self.first, "sea")
        study = Study("sea", release="1.0.0", data_root=self.data_root)
        (self.first / "marine-layers-1h.yaml").unlink()
        with self.assertRaises(FileNotFoundError):
            study.layer_plan()

    def test_missing_or_mismatched_release_never_uses_other_data(self):
        self._install_study(self.data_root)
        with self.assertRaises(FileNotFoundError):
            Study("land", release="missing", data_root=self.data_root)
        with self.assertRaises(FileNotFoundError):
            resolve_study_selection("all", release="missing", data_root=self.data_root)
        (self.first / "release.yaml").write_text("release: 'wrong'\n")
        with self.assertRaisesRegex(ValueError, "describes 'wrong'"):
            Study("land", release="1.0.0", data_root=self.data_root)
        with self.assertRaisesRegex(ValueError, "not in release"):
            Study("unknown", release="1.1.0", data_root=self.data_root)

    def test_draft_and_unversioned_studies_can_extract_point_features(self):
        for directory, version in ((self.data_root, None), (self.first, "1.0.0")):
            self._install_study(directory)
            study = Study("land", release=version, data_root=self.data_root)
            with (
                self.subTest(release=version),
                patch("movebench.features.points.extract_point_feature_stores") as extract,
            ):
                result = study.extract_point_features(
                    layers_config=self.first / "layers-1h.yaml",
                    sampler_config=self.first / "sampler.yaml",
                    splits=["train"],
                )
                self.assertIs(result, extract.return_value)
                self.assertEqual(extract.call_args.kwargs["study_dir"], study.study_dir)

    def test_final_release_cannot_generate_or_overwrite_official_data(self):
        self._install_study(self.first)
        definition_path = self.first / "release.yaml"
        definition = yaml.safe_load(definition_path.read_text())
        definition["status"] = "final"
        definition_path.write_text(yaml.safe_dump(definition))
        study = Study("land", release="1.0.0", data_root=self.data_root)
        for method in (
            study.download_rasters, study.extract_point_features, study.compute_normalization_vals
        ):
            with self.subTest(method=method.__name__):
                with self.assertRaisesRegex(ValueError, "draft release"):
                    method()

    def test_extract_job_accepts_drafts_and_rejects_final_releases_before_writes(self):
        self._install_study(self.first)
        [job] = extract.build_extraction_runs(
            layers_configs=[[str(self.first / "layers-1h.yaml")]],
            sampler_configs=[[str(self.first / "sampler.yaml")]],
        )
        definition_path = self.first / "release.yaml"
        definition = yaml.safe_load(definition_path.read_text())
        for status, expected in (("draft", 0), ("final", 2)):
            definition["status"] = status
            definition_path.write_text(yaml.safe_dump(definition))
            with (
                self.subTest(status=status),
                patch.object(extract, "check_extraction_inputs", return_value=(True, "sampler", None)) as check,
                patch.object(Study, "compute_normalization_vals") as normalize,
            ):
                self.assertEqual(extract.run_extract_job(
                    study_id="land", run=job, n_workers=1, splits=["train"],
                    release="1.0.0", data_root=self.data_root,
                ), expected)
                self.assertEqual(check.call_count, int(status == "draft"))
                self.assertEqual(normalize.call_count, int(status == "draft"))


if __name__ == "__main__":
    unittest.main()
