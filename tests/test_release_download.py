import csv
import gzip
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests
import torch
import yaml
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds

from finalize_release import finalize_release
from movebench.datasets.deepssf_gpu import ALPHAEARTH_LAYER, AlphaEarthCatalog
from movebench.features.config import SamplerConfig
from movebench.features.manifest import PointFeatureManifest, read_manifest, write_manifest
from movebench.features.points import (
    PointStoreReader,
    _empty_shared_array,
    _layer_store_meta,
    point_store_dir,
    resolve_sampler_hash,
)
from movebench.geometry import LOCAL_GEOMETRY
from movebench.layers import REGISTRY
from movebench.layers import download_zip
from movebench.layers.config import parse_layers_config
from movebench.layers.download_zip import _install_files, download_release
from movebench.layers.io import LayerIO
from movebench.study import Study
from movebench.trajectories import IntervalGapCutoffs, IntervalStepSupport, write_prepared_steps


def zip_bytes(members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def tiff_bytes(bands=1, value=1.):
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff", width=8, height=8, count=bands, dtype="float32",
            crs="EPSG:4326", transform=from_bounds(-1, -1, 1, 1, 8, 8),
        ) as dataset:
            dataset.write(np.full((bands, 8, 8), value, dtype=np.float32))
        return memory.read()


class HostedFiles:
    def __init__(self, files):
        self.files = files
        self.headers = {}
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def head(self, url, **kwargs):
        self.calls.append(("HEAD", url, None))
        response = requests.Response()
        response.url = url
        response.status_code = 200 if url in self.files else 404
        response.headers["Content-Length"] = str(len(self.files.get(url, b"")))
        return response

    def get(self, url, headers=None, **kwargs):
        self.calls.append(("GET", url, headers))
        response = self.head(url)
        content = self.files.get(url, b"")
        if headers and "Range" in headers:
            start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
            content = content[start:end + 1]
            if response.status_code == 200:
                response.status_code = 206
        response._content = content
        return response


class ReleaseDownloadTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.destination = self.root / "installed"
        self.source = self.root / "source"
        self.draft = self.source / "releases" / "draft"
        self.study_dir = self.draft / "studies" / "land"
        self.study_dir.mkdir(parents=True)
        self.base = "https://example.invalid/data/"
        self.old_url = "https://example.invalid/original/land.zip"
        self.sampler = SamplerConfig("parametric", 1, 0)
        self.sampler_hash = resolve_sampler_hash(self.sampler)
        definition = {
            "release": "draft", "status": "draft", "studies": ["land", "raw-only"],
            "named_sets": {"mini": ["land"], "marine": []}, "timescales": {},
            "splits": ["train", "test_temporal", "test_individual"],
            "sampler_config": "sampler.yaml", "publication_url": self.base,
            "shared_sources": {}, "layer_definitions": {},
        }
        (self.draft / "sampler.yaml").write_text(yaml.safe_dump({"version": 1, **asdict(self.sampler)}))
        pd.DataFrame({
            "point_id": [1, 2, 3], "timestamp": ["2019-01-01", "2021-01-01", "2023-01-01"],
            "individual-local-identifier": ["a"] * 3,
            "location-long": [0., 0., 30.], "location-lat": [0.] * 3,
            "set": definition["splits"],
        }).to_csv(self.study_dir / "trajectories.csv", index=False)
        manifest = {"study_id": "land", "preparation": {}}
        raw = self.draft / "studies" / "raw-only"
        raw.mkdir()
        (raw / "trajectories.csv").write_bytes((self.study_dir / "trajectories.csv").read_bytes())
        self.plans = {}
        raster_members = {"land/trajectories.csv": "obsolete", "land/manifest.json": "obsolete"}
        for interval in ("1h", "12h", "7d"):
            config = {
                "layers": ["dem", "slope", "landsat_ndvi", "modis_lc", "hii", "bioclim", ALPHAEARTH_LAYER],
                "raster_params": {"buffer": {"step_time": interval}},
                "chip_groups": {"high_res": {"layers": ["landsat"], "target_scale_m": 30.}},
            }
            filename = f"layers-{interval}.yaml"
            (self.draft / filename).write_text(yaml.safe_dump(config))
            definition["timescales"][interval] = {"layers_config": filename, "marine_layers_config": filename}
            plan = self.plans[interval] = REGISTRY.resolve(parse_layers_config(config))
            if interval == "7d":
                continue
            steps = pd.DataFrame({
                "point_id_start": [1, 2, 3], "point_id_end": [4, 5, 6],
                "timestamp": pd.to_datetime(["2019-01-01", "2021-01-01", "2023-01-01"]),
                "timestamp_end": pd.to_datetime(["2019-01-01", "2021-01-01", "2023-01-01"]) + pd.Timedelta(seconds=plan.step_spec.step_time_s),
                "start_lon": [0., 0., 30.], "start_lat": 0., "start_bearing": 0.,
                "end_lon": [0., 0., 30.], "end_lat": .001, "step_length_m": 100.,
                "turn_angle_rad": 0., "actual_step_time_s": plan.step_spec.step_time_s,
                "step_time_error_s": 0., "burst_id": 0, "set": definition["splits"],
                "individual-local-identifier": "a",
            })
            sampler = {**asdict(self.sampler), "empirical_lengths_m": [100.], "empirical_turns_rad": [0.]}
            manifest["preparation"][interval] = write_prepared_steps(
                self.study_dir, timescale=interval, steps=steps, step_spec=plan.step_spec,
                support=IntervalStepSupport(IntervalGapCutoffs({}, None), 500.),
                selected_splits=definition["splits"], sampler=sampler,
                sampler_hash=self.sampler_hash, rasters_hash=plan.rasters_hash,
            )
            for split in definition["splits"]:
                store = point_store_dir(study_dir=self.study_dir, split=split,
                                        rasters_hash=plan.rasters_hash, sampler_hash=self.sampler_hash)
                (store / "shared").mkdir(parents=True)
                shared, meta = _empty_shared_array([SimpleNamespace(individual_id="a")], points_per_step=2)
                shared["point_id_start"] = definition["splits"].index(split) + 1
                shared["step_length_m"] = 100.
                np.save(store / "shared/shared.npy", shared)
                env = torch.full((1, plan.num_channels(), 2), 3.)
                layers, bands = _layer_store_meta(plan=plan, env=env, valid=torch.ones_like(env, dtype=torch.bool),
                                                out_dir=store, n_rows=1, points_per_step=2)
                write_manifest(store / "manifest.json", PointFeatureManifest(
                    "6", "land", split, "", plan.rasters_hash, self.sampler_hash, sampler,
                    {"step_selector": "interval", "step_time_s": plan.step_spec.step_time_s,
                     "gap_q": .999, "points_per_step": 2, "choice_policy": "last_is_true",
                     "geometry": LOCAL_GEOMETRY, "selected_splits": definition["splits"]},
                    meta, layers, bands,
                ))
                if split == "train":
                    (store / "train_stats.json").write_text(json.dumps({
                        "schema_version": "4", "geometry": LOCAL_GEOMETRY,
                        "rasters_hash": plan.rasters_hash, "sampler_hash": self.sampler_hash,
                        "band_stats": {band: {"mean": 0., "std": 1.} for band in bands},
                    }))
            prefix = f"land/rasters/{plan.rasters_hash}"
            raster_members[f"{prefix}/chips_meta.json"] = "{}"
            for point in (1, 2, 3):
                raster_members[f"{prefix}/chips/high_res/{point:05d}.tif"] = tiff_bytes(len(REGISTRY.get("landsat").bands))
            for layer, years in (("dem", [None]), ("modis_lc", [2020, 2022]),
                                 (ALPHAEARTH_LAYER, [2020, 2022])):
                for year in years:
                    suffix = "" if year is None else f"_{year}"
                    tiles = []
                    for number, longitude in ((0, 0.), (1, 30.)):
                        name = f"tile_{number:03d}{suffix}.tif"
                        tiles.append({"file": name, "bounds": {"min_lon": longitude - 1,
                            "max_lon": longitude + 1, "min_lat": -1, "max_lat": 1}})
                        raster_members[f"{prefix}/tiles/{layer}/{name}"] = tiff_bytes(len(REGISTRY.get(layer).bands))
                    raster_members[f"{prefix}/tiles/{layer}/index{suffix}.json"] = json.dumps({"tiles": tiles})
        manifest["preparation"]["7d"] = {"status": "unsupported", "reason": "Too few observations."}
        for interval in ("1h", "12h"):
            manifest["preparation"][interval]["input_hash"] = f"saved-{interval}"
        (self.study_dir / "manifest.json").write_text(json.dumps(manifest))
        (raw / "manifest.json").write_text(json.dumps({"preparation": {
            interval: {"status": "unsupported", "reason": "Too few observations."}
            for interval in definition["timescales"]
        }}))
        for layer in (*config["layers"], "landsat"):
            definition["layer_definitions"][layer] = asdict(REGISTRY.get(layer))
        for layer in ("hii", "bioclim"):
            directory = self.root / "shared-sources" / layer
            directory.mkdir(parents=True)
            definition["shared_sources"][layer] = {"path": str(directory), "revision": 1}
            names = ([f"hii_{year}-01-01.tif" for year in range(2015, 2021)] if layer == "hii"
                     else [f"wc2.1_30s_bio_{band}.tif" for band in range(1, 20)])
            for name in names:
                (directory / name).write_bytes(tiff_bytes())
        (self.draft / "release.yaml").write_text(yaml.safe_dump(definition))
        old_zip = self.root / "land.zip"
        old_zip.write_bytes(zip_bytes(raster_members))
        inventory = self.root / "archives.csv"
        with inventory.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["study_id", "file_name", "content_url"])
            writer.writeheader()
            writer.writerow({"study_id": "land", "file_name": old_zip.name, "content_url": self.old_url})
        output = finalize_release(draft_version="draft", final_version="1.0.0", data_root=self.source,
                                  artifacts_dir=self.draft / "studies", raster_archives_manifest=inventory,
                                  output_dir=self.root / "published")
        self.host = HostedFiles({self.old_url: old_zip.read_bytes(), **{
            self.base + "1.0.0/" + path.relative_to(output).as_posix(): path.read_bytes()
            for path in output.rglob("*") if path.is_file()
        }})
        self.output = io.StringIO()
        self.enterContext(redirect_stdout(self.output))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(patch("movebench.layers.download_zip.PUBLIC_RELEASES_URL", self.base))
        self.enterContext(patch("movebench.layers.download_zip.requests.Session", return_value=self.host))
        self.installed = self.destination / "releases/1.0.0/studies/land"
        self.options = {"release": "1.0.0", "studies": "mini", "data_root": self.destination}

    def test_point_subsets_load_and_preserve_previously_installed_layers(self):
        options = {**self.options, "kind": "points", "timescales": "1h", "splits": "test-temporal"}
        for selected in ("dem", "ndvi"):
            self.assertEqual(download_release(**options, layers=selected), 0, self.output.getvalue())
            study = Study("land", release="1.0.0", data_root=self.destination)
            dataset = study.issf_dataset(split="test_temporal", subset_env_layers=["dem"])
            env, valid = dataset.reader.load_env_valid_rows(band_ids=["dem.elevation"], row_idxs=[0])
            torch.testing.assert_close(env, torch.full((1, 1, 2), 3.))
            self.assertTrue(valid.all())
        store = point_store_dir(study_dir=self.installed, split="test_temporal",
                                rasters_hash=self.plans["1h"].rasters_hash, sampler_hash=self.sampler_hash)
        self.assertEqual(set(read_manifest(store / "manifest.json").layers), {"dem", "landsat_ndvi"})
        published = json.loads((store / "published-manifest.json").read_text())
        self.assertEqual(set(published["layers"]), set(self.plans["1h"].layers_in_order))
        self.assertEqual(published["input_hash"], "saved-1h")
        self.assertEqual(len(list((self.installed / "points/train").rglob("*.*"))), 1)
        self.assertFalse((self.installed / "points/test_individual").exists())
        self.assertFalse(any(self.plans["12h"].rasters_hash in str(path) for path in (self.installed / "points").rglob("*")))
        self.assertEqual((self.installed / "trajectories.csv").read_bytes(), (self.study_dir / "trajectories.csv").read_bytes())
        state = json.loads((self.installed / ".movebench_zip_download/state.json").read_text())["files"]
        self.assertIn("trajectories.csv", state)
        self.assertTrue(any(name.endswith("dem.env.npy") for name in state))
        self.assertTrue(any(name.endswith("landsat_ndvi.env.npy") for name in state))
        self.assertTrue(all("archive" in item and "member" in item and "crc32" in item for item in state.values()))

    def test_saved_movement_statistics_match_existing_values_and_allow_override(self):
        options = {"split": "test_temporal", "subset_env_layers": ["dem"]}
        original = Study("land", release="draft", data_root=self.source).issf_dataset(**options)
        expected = original.load_batch([0])["move"]
        self.assertEqual(download_release(**self.options, kind="points", timescales="1h",
                         splits="test_temporal", layers="dem"), 0, self.output.getvalue())
        study = Study("land", release="1.0.0", data_root=self.destination)
        with patch("movebench.features.normalization.movement_stats_from_reader", side_effect=AssertionError("Training arrays read")):
            dataset = study.issf_dataset(**options)
            torch.testing.assert_close(dataset.load_batch([0])["move"], expected, rtol=0, atol=0)
            override = {**original._movement_stats, "sl_mean": 0.}
            overridden = study.issf_dataset(**options, movement_stats=override)
            self.assertEqual(overridden.load_batch([0])["move"][0, 0, -1].item(), 100.)
        self.assertFalse(list((self.installed / "points/train").rglob("*.npy")))

    def test_moveformer_loads_test_only_download_with_saved_movement_statistics(self):
        options = {
            "split": "test_temporal", "subset_band_ids": ["dem.elevation"], "min_len": 1,
        }
        original = Study("land", release="draft", data_root=self.source).moveformer_dataset(**options)
        expected = original[0]
        self.assertEqual(download_release(**self.options, kind="points", timescales="1h",
                         splits="test_temporal", layers="dem"), 0, self.output.getvalue())
        study = Study("land", release="1.0.0", data_root=self.destination)
        with patch("movebench.features.normalization.movement_stats_from_reader", side_effect=AssertionError("Training arrays read")):
            dataset = study.moveformer_dataset(**options)
            self.assertEqual(dataset._mov_vec_scale, original._mov_vec_scale)
            actual = dataset[0]
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key])
        self.assertFalse(list((self.installed / "points/train").rglob("*.npy")))

    def test_raster_selection_includes_dependencies_groups_years_and_shared_sources(self):
        self.assertEqual(download_release(**self.options, kind="rasters", timescales="1h",
                         splits="test_temporal", layers="slope,ndvi,modis_lc,hii,bioclim"), 0,
                         self.output.getvalue())
        root = self.installed / "rasters" / self.plans["1h"].rasters_hash
        self.assertEqual({path.relative_to(root).as_posix() for path in root.rglob("*.tif")}, {
            "chips/high_res/00002.tif", "tiles/dem/tile_000.tif", "tiles/dem/tile_001.tif",
            *{f"tiles/modis_lc/tile_{number:03d}_{year}.tif"
              for year in (2020, 2022) for number in (0, 1)},
        })
        with MemoryFile((root / "chips/high_res/00002.tif").read_bytes()) as memory:
            with memory.open() as raster:
                self.assertEqual(raster.count, len(REGISTRY.get("landsat").bands))
        study = Study("land", release="1.0.0", data_root=self.destination)
        plan = study.layer_plan()
        with (
            patch("movebench.layers.io.paths.paths_config", side_effect=AssertionError("Global paths used")),
            patch("movebench.layers.io.yaml.safe_load", wraps=yaml.safe_load) as read_settings,
        ):
            reader = LayerIO(study_dir=study.study_dir, plan=plan)
            for _ in range(2):
                for layer, count in (("hii", 1), ("bioclim", 19)):
                    loaded = reader.load_layer(layer, bounds_latlon=(-.1, -.1, .1, .1), timestamp=pd.Timestamp("2021-01-01"))
                    self.assertEqual(loaded.array.shape[0], count)
                    np.testing.assert_array_equal(loaded.array, np.ones_like(loaded.array))
            self.assertEqual(read_settings.call_count, 1)
        shared = self.installed.parent.parent / "shared"
        self.assertEqual([path.name for path in (shared / "hii").glob("*.tif")], ["hii_2020-01-01.tif"])
        self.assertEqual(len(list((shared / "bioclim").glob("*.tif"))), 19)
        self.assertTrue((self.installed.parent.parent / "files/land.csv.gz").exists())
        self.assertTrue((self.installed.parent.parent / "files/shared.csv.gz").exists())

    def test_final_release_readers_keep_saved_layer_definitions_after_code_changes(self):
        changed_layers = {
            "dem": replace(REGISTRY.get("dem"), bands=["renamed_elevation"]),
            "hii": replace(REGISTRY.get("hii"), year_bounds=(2015, 2024)),
        }
        with patch.dict(REGISTRY._layers, changed_layers):
            for kind, layer in (("points", "dem"), ("rasters", "hii,dem")):
                self.assertEqual(download_release(**self.options, kind=kind, timescales="1h",
                                 splits="test_temporal", layers=layer), 0, self.output.getvalue())
            study = Study("land", release="1.0.0", data_root=self.destination)
            dataset = study.issf_dataset(split="test_temporal", subset_env_layers=["dem"])
            env, _ = dataset.reader.load_env_valid_rows(band_ids=["dem.elevation"], row_idxs=[0])
            torch.testing.assert_close(env, torch.full((1, 1, 2), 3.))
            raster = study.layer_io().load_layer(
                "hii", bounds_latlon=(-.1, -.1, .1, .1), timestamp=pd.Timestamp("2021-01-01")
            )
            np.testing.assert_array_equal(raster.array, np.ones_like(raster.array))
            layers_config = self.root / "hii-dem.yaml"
            layers_config.write_text("layers: [hii, dem]\nraster_params:\n  buffer:\n    step_time: 1h\n")
            chips = study.chip_dataset(layers_config=layers_config, mode="steps",
                                      split="test_temporal", output_hw=(5, 5), normalize=False)
            self.assertEqual(chips.registry.get("hii").year_bounds, [2015, 2020])
            self.assertIs(chips.registry, chips.io.registry)

    def test_unversioned_shared_paths_are_loaded_once_when_first_needed(self):
        shared_paths = {
            layer: str(self.root / "shared-sources" / layer) for layer in ("hii", "bioclim")
        }
        with patch("movebench.layers.io.paths.paths_config", return_value=shared_paths) as read_settings:
            reader = LayerIO(study_dir=self.root / "studies/land", plan=self.plans["1h"])
            read_settings.assert_not_called()
            for layer in ("hii", "bioclim", "hii"):
                loaded = reader.load_layer(layer, bounds_latlon=(-.1, -.1, .1, .1), timestamp=pd.Timestamp("2021-01-01"))
                np.testing.assert_array_equal(loaded.array, np.ones_like(loaded.array))
            read_settings.assert_called_once_with()

    def test_alphaearth_download_keeps_all_tiles_and_years_for_the_gpu_reader(self):
        self.assertEqual(download_release(**self.options, kind="rasters", timescales="1h",
                         splits="test_temporal", layers=ALPHAEARTH_LAYER), 0, self.output.getvalue())
        root = self.installed / "rasters" / self.plans["1h"].rasters_hash
        catalog = AlphaEarthCatalog.from_tile_directories([
            ("land", root / "tiles" / ALPHAEARTH_LAYER)
        ])
        self.assertEqual(catalog.tile_count, 4)
        self.assertEqual({group.year for group in catalog.groups}, {2020, 2022})
        self.assertEqual(len(list(root.rglob("*.tif"))), 4)

    def test_trajectories_defaults_and_unavailable_intervals(self):
        self.assertEqual(download_release(**{**self.options, "studies": None}, kind="trajectories"), 0)
        self.assertTrue((self.installed.parent / "raw-only/trajectories.csv").exists())
        self.assertTrue((self.installed / "steps-12h.csv").exists())
        self.assertFalse((self.installed / "points").exists())
        self.assertEqual(download_release(**self.options, kind="points", timescales="7d"), 0)
        self.assertIn("Too few observations", self.output.getvalue())
        for filters in ({"timescales": "unknown"}, {"layers": "unknown"},
                        {"splits": "unknown"}, {"splits": "unused"}):
            with self.assertRaisesRegex(ValueError, "Unknown"):
                download_release(**self.options, kind="points", **filters)
        with self.assertRaisesRegex(ValueError, "not in release"):
            download_release(**{**self.options, "studies": "unknown"}, kind="trajectories")
        self.assertTrue(all(headers and "Range" in headers for method, url, headers in self.host.calls
                            if method == "GET" and url.endswith(".zip")))

    def test_later_release_combines_original_archive_files_with_a_changed_file(self):
        options = {**self.options, "kind": "points", "timescales": "1h",
                   "splits": "test_temporal", "layers": "dem"}
        self.assertEqual(download_release(**options), 0)
        with zipfile.ZipFile(io.BytesIO(self.host.files[self.base + "1.0.0/trajectories.zip"])) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        definition = yaml.safe_load(members["release.yaml"])
        definition["release"] = "1.1.0"
        members["release.yaml"] = yaml.safe_dump(definition)
        self.host.files[self.base + "1.1.0/trajectories.zip"] = zip_bytes(members)
        buffer = io.BytesIO()
        np.save(buffer, np.full((1, 1, 2), 7., dtype=np.float32))
        self.host.files[self.base + "1.1.0/changed.zip"] = zip_bytes({"replacement.npy": buffer.getvalue()})
        rows = list(csv.DictReader(io.StringIO(gzip.decompress(
            self.host.files[self.base + "1.0.0/files/land.csv.gz"]
        ).decode())))
        for row in rows:
            if row["archive"] == "1.0.0/trajectories.zip":
                row["archive"] = "1.1.0/trajectories.zip"
            elif row["path"].endswith("/dem.env.npy") and "/test_temporal/" in row["path"]:
                row.update(archive="1.1.0/changed.zip", member="replacement.npy")
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=["path", "archive", "member"])
        writer.writeheader()
        writer.writerows(rows)
        self.host.files[self.base + "1.1.0/files/land.csv.gz"] = gzip.compress(text.getvalue().encode())
        self.assertEqual(download_release(**{**options, "release": "1.1.0"}), 0, self.output.getvalue())
        for version, expected in (("1.0.0", 3.), ("1.1.0", 7.)):
            study = Study("land", release=version, data_root=self.destination)
            dataset = study.issf_dataset(split="test_temporal", subset_env_layers=["dem"], normalize_movement=False)
            values, _ = dataset.reader.load_env_valid_rows(band_ids=["dem.elevation"], row_idxs=[0])
            torch.testing.assert_close(values, torch.full((1, 1, 2), expected))
        self.assertEqual(download_release(**{**options, "release": "1.1.0", "kind": "rasters", "layers": "ndvi"}), 0)
        study = Study("land", release="1.1.0", data_root=self.destination)
        state = json.loads((study.study_dir / ".movebench_zip_download/state.json").read_text())["files"]
        by_suffix = {Path(name).name: item for name, item in state.items()}
        self.assertEqual(by_suffix["dem.env.npy"]["archive"], self.base + "1.1.0/changed.zip")
        self.assertEqual(by_suffix["dem.valid.npy"]["archive"], self.base + "1.0.0/land-points.zip")
        self.assertEqual(by_suffix["00002.tif"]["archive"], self.old_url)


class ReleaseTransferTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.host = HostedFiles({})
        self.enterContext(redirect_stderr(io.StringIO()))

    def test_changing_one_archive_keeps_files_and_records_from_other_archives(self):
        first, second = "https://example.invalid/first.zip", "https://example.invalid/second.zip"
        self.host.files.update({first: zip_bytes({"old/prefix": b"one"}), second: zip_bytes({"another/name": b"keep"})})
        selection = {"a.bin": {"archive": first, "member": "old/prefix"},
                     "b.bin": {"archive": second, "member": "another/name"}}
        _install_files(self.root, self.host, selection)
        before = json.loads((self.root / ".movebench_zip_download/state.json").read_text())["files"]["b.bin"]
        self.host.files[first] = zip_bytes({"old/prefix": b"two"})
        _install_files(self.root, self.host, {"a.bin": selection["a.bin"]})
        self.assertEqual((self.root / "a.bin").read_bytes(), b"two")
        self.assertEqual((self.root / "b.bin").read_bytes(), b"keep")
        after = json.loads((self.root / ".movebench_zip_download/state.json").read_text())["files"]
        self.assertEqual(after["b.bin"], before)
        with patch.object(download_zip, "_extract_entries", wraps=download_zip._extract_entries) as extract:
            _install_files(self.root, self.host, selection)
        self.assertTrue(all(call.args[3] == [] for call in extract.call_args_list))

    def test_interrupted_file_is_retried_without_downloading_completed_files_again(self):
        url = "https://example.invalid/data.zip"
        self.host.files[url] = zip_bytes({"a": b"first", "b": b"second"})
        files = {name: {"archive": url, "member": name} for name in ("a", "b")}
        original_read = zipfile.ZipExtFile.read
        reads = 0

        def interrupted_read(stream, *args):
            nonlocal reads
            if stream.name == "b":
                reads += 1
                if reads == 2:
                    raise requests.ConnectionError("Connection interrupted")
            return original_read(stream, *args)

        with patch.object(zipfile.ZipExtFile, "read", interrupted_read):
            with self.assertRaisesRegex(RuntimeError, "Connection interrupted"):
                _install_files(self.root, self.host, files)
        self.assertEqual((self.root / "a").read_bytes(), b"first")
        self.assertFalse((self.root / "b").exists())
        self.assertFalse((self.root / "b.part").exists())
        with patch.object(download_zip, "_extract_entries", wraps=download_zip._extract_entries) as extract:
            _install_files(self.root, self.host, files)
        self.assertEqual([entry["relative_path"] for entry in extract.call_args.args[3]], ["b"])
        self.assertEqual((self.root / "b").read_bytes(), b"second")

    def test_ctrl_c_saves_completed_files_with_one_state_write(self):
        url = "https://example.invalid/data.zip"
        self.host.files[url] = zip_bytes({"a": b"first", "b": b"second"})
        files = {name: {"archive": url, "member": name} for name in ("a", "b")}
        original_read = zipfile.ZipExtFile.read

        def interrupted_read(stream, *args):
            if stream.name == "b":
                raise KeyboardInterrupt()
            return original_read(stream, *args)

        with (
            patch.object(zipfile.ZipExtFile, "read", interrupted_read),
            patch.object(download_zip, "_write_json_atomic", wraps=download_zip._write_json_atomic) as write_state,
        ):
            with self.assertRaises(KeyboardInterrupt):
                _install_files(self.root, self.host, files)
            self.assertEqual(write_state.call_count, 1)
        self.assertEqual((self.root / "a").read_bytes(), b"first")
        self.assertFalse((self.root / "b").exists())
        state = json.loads((self.root / ".movebench_zip_download/state.json").read_text())
        self.assertEqual(set(state["files"]), {"a"})
        with (
            patch.object(download_zip, "_extract_entries", wraps=download_zip._extract_entries) as extract,
            patch.object(download_zip, "_write_json_atomic", wraps=download_zip._write_json_atomic) as write_state,
        ):
            _install_files(self.root, self.host, files)
            self.assertEqual(write_state.call_count, 1)
        self.assertEqual([entry["relative_path"] for entry in extract.call_args.args[3]], ["b"])
        self.assertEqual((self.root / "b").read_bytes(), b"second")
        self.assertFalse((self.root / "b.part").exists())

    def test_crc_failure_keeps_the_existing_file_and_allows_a_retry(self):
        url = "https://example.invalid/data.zip"
        original = zip_bytes({"file": b"correct contents"})
        self.host.files[url] = original
        files = {"file": {"archive": url, "member": "file"}}
        _install_files(self.root, self.host, files)
        updated = zip_bytes({"file": b"updated contents"})
        corrupted = bytearray(updated)
        with zipfile.ZipFile(io.BytesIO(updated)) as archive:
            info = archive.getinfo("file")
            corrupted[info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)] ^= 1
        self.host.files[url] = bytes(corrupted)
        with self.assertRaisesRegex(RuntimeError, "CRC"):
            _install_files(self.root, self.host, files)
        self.assertEqual((self.root / "file").read_bytes(), b"correct contents")
        self.assertFalse((self.root / "file.part").exists())
        self.host.files[url] = updated
        _install_files(self.root, self.host, files)
        self.assertEqual((self.root / "file").read_bytes(), b"updated contents")

    def test_download_paths_cannot_leave_the_selected_directory(self):
        for name in ("../outside", "/absolute"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Unsafe"):
                _install_files(self.root, self.host, {name: {"archive": "unused", "member": "file"}})


if __name__ == "__main__":
    unittest.main()
