import csv
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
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

from movebench import pack
from movebench.bench import artifacts, config, planning, report, results, summary
from movebench.cli.main import main
from movebench.cli.slurm import bench as slurm_bench
from movebench.datasets.deepssf_gpu import ALPHAEARTH_LAYER, AlphaEarthCatalog
from movebench.datasets.step_candidates import StepCandidateDataset
from movebench.features.config import SamplerConfig
from movebench.features.manifest import PointFeatureManifest, read_manifest, write_manifest
from movebench.features.points import (
    PointStoreReader,
    _empty_shared_array,
    _layer_store_meta,
    point_store_dir,
    point_store_train_stats_path,
    resolve_sampler_hash,
)
from movebench.geometry import LOCAL_GEOMETRY
from movebench.layers import REGISTRY
from movebench.layers import download_zip
from movebench.layers.config import parse_layers_config
from movebench.layers.download_zip import _install_files, download_release
from movebench.layers.io import LayerIO
from movebench.study import Study
from movebench.trajectories import IntervalGapCutoffs, IntervalStepSupport, read_prepared_steps, write_prepared_steps
from scripts.finalize_release import finalize_release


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


class ReleaseDownloadFixture(unittest.TestCase):
    marine = False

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
            "named_sets": {"mini": ["land"], "marine": ["land"] if self.marine else []}, "timescales": {},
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
                "layers": ["dem", "slope", "landsat_ndvi", "landsat_ndsi", "landsat_ndwi",
                           "landsat_evi", "landsat_bai", "landsat_lst", "modis_lc", "hii",
                           "bioclim", ALPHAEARTH_LAYER],
                "raster_params": {"buffer": {"step_time": interval}},
                "chip_groups": {"high_res": {"layers": ["landsat"], "target_scale_m": 30.}},
            }
            if self.marine:
                config["layers"].extend(["bathymetry", "chlorophyll_30d"])
                config["chip_groups"]["marine"] = {"layers": ["chlorophyll_30d"], "target_scale_m": 4000.}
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
            prefix = f"old-land/rasters/{plan.rasters_hash}"
            raster_members[f"{prefix}/chips_meta.json"] = "{}"
            for group, settings in plan.chip_groups.items():
                count = sum(len(REGISTRY.get(layer).bands) for layer in settings["layers"])
                for point in (1, 2, 3):
                    raster_members[f"{prefix}/chips/{group}/{point:05d}.tif"] = tiff_bytes(count)
            tile_layers = [("dem", [None]), ("modis_lc", [2020, 2022]), (ALPHAEARTH_LAYER, [2020, 2022])]
            if self.marine:
                tile_layers.append(("bathymetry", [None]))
            for layer, years in tile_layers:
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
        self.host.files[self.base + "1.0.0/baseline_scores.csv"] = pd.DataFrame([{
            "release": "1.0.0", "study_id": "land", "timescale": "1h",
            "split_key": "test_temporal", "method": "baseline_nomove",
            "method_variant": "", "covariate_set": "all", "seed": 0,
            "geometry": LOCAL_GEOMETRY, "run_key": "fixture", "energy_score": 1.25,
            "accuracy": 2., "calibration": .5, "n_steps_scored": 1,
            "n_steps_excluded_out_of_support": 0, "n_individuals": 1,
            "study_species": "Animal", "high_level_group": "Terrestrial mammals",
            "median_max_displacement_km": 10., "distance_bin": "short", "panel": "mammal_short",
        }], columns=results.BASELINE_SCORE_COLUMNS).to_csv(index=False).encode()
        self.output = io.StringIO()
        self.enterContext(redirect_stdout(self.output))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(patch("movebench.layers.download_zip.PUBLIC_RELEASES_URL", self.base))
        self.enterContext(patch("movebench.layers.download_zip.requests.Session", return_value=self.host))
        self.installed = self.destination / "releases/1.0.0/studies/land"
        self.options = {"release": "1.0.0", "studies": "mini", "data_root": self.destination}


class ReleaseDownloadTest(ReleaseDownloadFixture):
    def test_aliases_and_presets_download_the_same_canonical_files(self):
        cases = [
            (self.plans["1h"].layers_in_order, ({}, {"layers": "all"}, {"layers": ["all"]})),
            (["dem", "landsat_ndvi"], ({"layers": "lite"}, {"layers": ["lite"]},
                                      {"layers": "ndvi,dem,landsat_ndvi"},
                                      {"layers": ["ndvi,dem", "lite"]})),
            *[([f"landsat_{alias}"], ({"layers": alias},))
              for alias in ("ndvi", "ndsi", "ndwi", "evi", "bai", "lst")],
        ]
        for kind in ("points", "rasters"):
            for number, (canonical, variants) in enumerate(cases):
                expected = None
                for variant, selection in enumerate(({"layers": canonical}, *variants)):
                    with self.subTest(kind=kind, selection=selection):
                        destination = self.root / f"{kind}-{number}-{variant}"
                        self.assertEqual(download_release(
                            **{**self.options, "data_root": destination}, kind=kind,
                            timescales="1h", splits="test_temporal", **selection,
                        ), 0, self.output.getvalue())
                        installed = destination / "releases/1.0.0/studies/land"
                        actual = {path.relative_to(installed).as_posix(): path.read_bytes()
                                  for path in installed.rglob("*") if path.is_file()
                                  and ".movebench_zip_download" not in path.parts}
                        if expected is None:
                            expected = actual
                        else:
                            self.assertEqual(actual, expected)

    def test_cli_omitted_layers_and_list_presets(self):
        self.enterContext(patch.dict(os.environ))
        for kind in ("points", "rasters"):
            for number, layers in enumerate(([], ["--layers", "all"], ["--layers", "lite"])):
                with self.subTest(kind=kind, layers=layers):
                    destination = self.root / f"cli-{kind}-{number}"
                    self.assertEqual(main([
                        "download", kind, "--release", "1.0.0", "--studies", "land",
                        "--data-root", str(destination), "--timescales", "1h",
                        "--splits", "test_temporal", *layers,
                    ]), 0, self.output.getvalue())
                    installed = destination / "releases/1.0.0/studies/land"
                    if kind == "points":
                        store = point_store_dir(study_dir=installed, split="test_temporal",
                                                rasters_hash=self.plans["1h"].rasters_hash,
                                                sampler_hash=self.sampler_hash)
                        expected = {"dem", "landsat_ndvi"} if number == 2 else set(self.plans["1h"].layers_in_order)
                        self.assertEqual(set(read_manifest(store / "manifest.json").layers), expected)
                    else:
                        tiles = installed / "rasters" / self.plans["1h"].rasters_hash / "tiles"
                        expected = {"dem"} if number == 2 else {"dem", "modis_lc", ALPHAEARTH_LAYER}
                        self.assertEqual({path.name for path in tiles.iterdir()}, expected)

    def test_empty_environmental_selection_is_rejected_and_trajectories_are_unchanged(self):
        for layers in (None, [], "", [" , "]):
            for kind in ("points", "rasters"):
                for timescales in ("1h", "7d"):
                    with self.subTest(layers=layers, kind=kind, timescales=timescales), self.assertRaisesRegex(ValueError, "nonempty"):
                        download_release(**self.options, kind=kind, layers=layers, timescales=timescales)
            self.assertEqual(download_release(**self.options, kind="trajectories", layers=layers), 0)
        self.assertFalse((self.installed / "points").exists())
        self.assertFalse((self.installed / "rasters").exists())

    def test_configured_missing_layers_do_not_fall_back_to_installed_layers(self):
        self.assertEqual(download_release(**self.options, kind="points", timescales="1h", layers="dem"), 0)
        url = self.base + "1.0.0/files/land.csv.gz"
        rows = gzip.decompress(self.host.files[url]).decode().splitlines(keepends=True)
        self.host.files[url] = gzip.compress("".join(row for row in rows if "landsat_ndvi.env.npy" not in row).encode())
        self.assertEqual(download_release(**self.options, kind="points", timescales="1h", layers="all"), 2)
        self.assertIn("landsat_ndvi.env.npy", self.output.getvalue())

    def test_raster_download_requires_indexes_but_allows_empty_coverage(self):
        url = self.base + "1.0.0/files/land.csv.gz"
        rows = gzip.decompress(self.host.files[url]).decode().splitlines(keepends=True)
        prefix = f"rasters/{self.plans['1h'].rasters_hash}/tiles/dem/"
        with zipfile.ZipFile(io.BytesIO(self.host.files[self.old_url])) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        members[f"old-land/{prefix}index.json"] = json.dumps({"tiles": []})
        self.host.files[self.old_url] = zip_bytes(members)
        for number, (layers, removed, status) in enumerate((
            ("lite", "", 2), ("slope", "", 2),
            ("lite", "index.json", 2), ("lite", "tile_", 0),
        )):
            with self.subTest(layers=layers, removed=removed):
                self.host.files[url] = gzip.compress("".join(
                    row for row in rows if prefix + removed not in row
                ).encode())
                self.output.seek(0)
                self.output.truncate()
                self.assertEqual(download_release(
                    **{**self.options, "data_root": self.root / f"missing-{number}"},
                    kind="rasters", timescales="1h", layers=layers,
                ), status, self.output.getvalue())
                if status:
                    self.assertIn(prefix + "index.json", self.output.getvalue())
                    self.assertNotIn("rasters installed", self.output.getvalue())

    def test_dataset_selection_preserves_defaults_and_explicit_empty_channels(self):
        self.assertEqual(download_release(**self.options, kind="points", timescales="1h"), 0)
        study = Study("land", release="1.0.0", data_root=self.destination)
        self.assertEqual(study.step_candidate_dataset().plan.band_ids_in_order(), self.plans["1h"].band_ids_in_order())
        self.assertEqual(study.moveformer_dataset(min_len=1).plan.band_ids_in_order(),
                         self.plans["1h"].band_ids_in_order())
        for selection in ({"subset_env_layers": ["ndvi", "dem", "ndvi"]},
                          {"subset_env_layers": ["lite"]},
                          {"subset_band_ids": ["landsat_ndvi.NDVI", "dem.elevation"]}):
            dataset = study.step_candidate_dataset(**selection)
            self.assertEqual(dataset.plan.band_ids_in_order(), ["dem.elevation", "landsat_ndvi.NDVI"])
            torch.testing.assert_close(dataset.load_batch([0])["env"], torch.full((1, 2, 2), 3.))
        for selection in ({"subset_env_layers": []}, {"subset_band_ids": []}):
            dataset = study.step_candidate_dataset(**selection)
            self.assertEqual(dataset.plan.num_channels(), 0)
            self.assertEqual(dataset.load_batch([0])["env"].shape, (1, 0, 2))
        self.assertEqual(study.moveformer_dataset(min_len=1, subset_band_ids=[]).plan.num_channels(), 0)
        with self.assertRaisesRegex(ValueError, "at most one"):
            study.step_candidate_dataset(subset_env_layers=[], subset_band_ids=[])
        options = dict(study_dir=study.study_dir, trajectories_path=study.trajectories_path,
                       plan=self.plans["1h"], sampler_config=self.sampler, split="train",
                       prepared_timescale="1h")
        direct = StepCandidateDataset(**options, subset_env_layers=["dem", "landsat_ndvi"])
        self.assertEqual(direct.plan.band_ids_in_order(), ["dem.elevation", "landsat_ndvi.NDVI"])
        with self.assertRaisesRegex(ValueError, "canonical layer names"):
            StepCandidateDataset(**options, subset_env_layers=["lite"])

    def test_benchmark_normalization_checks_only_selected_bands(self):
        self.addCleanup(config.resolve_timescale.cache_clear)
        self.assertEqual(download_release(**self.options, kind="points", timescales="1h", layers="lite"), 0)
        path = point_store_train_stats_path(study_dir=self.installed,
                                           rasters_hash=self.plans["1h"].rasters_hash,
                                           sampler_hash=self.sampler_hash)
        stats = json.loads(path.read_text())
        stats["band_stats"] = {band: stats["band_stats"][band] for band in ("dem.elevation", "landsat_ndvi.NDVI")}
        path.write_text(json.dumps(stats))
        [run] = planning.expand_experiment({
            "name": "fixture", "studies": "mini", "timescales": ["1h"],
            "covariate_sets": ["lite"], "methods": ["issf_linear"],
            "release": "1.0.0", "data_root": str(self.destination),
        })
        resolved = artifacts._resolve_artifacts_for_run(run)
        self.assertEqual(resolved["status"], "resolved", resolved)
        self.assertEqual(run["band_ids"], ["dem.elevation", "landsat_ndvi.NDVI"])
        del stats["band_stats"]["dem.elevation"]
        path.write_text(json.dumps(stats))
        resolved = artifacts._resolve_artifacts_for_run(run)
        self.assertEqual(resolved["status"], "blocked", resolved)
        self.assertIn("dem.elevation", resolved["reason"])

    def test_download_installs_baseline_scores_once_with_each_download_kind(self):
        url = self.base + "1.0.0/baseline_scores.csv"
        for kind in ("trajectories", "points", "rasters"):
            destination = self.root / kind
            options = {**self.options, "data_root": destination, "kind": kind}
            self.host.calls.clear()
            self.assertEqual(download_release(**options), 0)
            path = destination / "releases/1.0.0/baseline_scores.csv"
            self.assertEqual(path.read_bytes(), self.host.files[url])
            loaded = results.load_release_results(release="1.0.0", data_root=destination)
            self.assertEqual(loaded["energy_score"].tolist(), [1.25])
            self.assertEqual(loaded["n_individuals"].tolist(), [1])
            self.assertEqual(loaded["panel"].tolist(), ["mammal_short"])
            self.assertEqual(loaded["median_max_displacement_km"].tolist(), [10.])
            self.assertEqual(download_release(**options), 0)
            self.assertEqual(sum(method == "GET" and address == url
                                 for method, address, _ in self.host.calls), 1)

    def test_missing_baseline_scores_reports_the_download_error(self):
        del self.host.files[self.base + "1.0.0/baseline_scores.csv"]
        with self.assertRaises(requests.HTTPError):
            download_release(**self.options, kind="trajectories")
        self.assertFalse((self.destination / "releases/1.0.0/baseline_scores.csv").exists())

    def test_wheel_reads_release_outside_checkout_without_network(self):
        for kind in ("points", "rasters"):
            self.assertEqual(download_release(
                **self.options, kind=kind, timescales="1h",
                layers="ndvi,dem,hii",
            ), 0, self.output.getvalue())

        checkout = Path(__file__).resolve().parents[1]
        source = self.root / "wheel-source"
        source.mkdir()
        for name in ("pyproject.toml", "README.md"):
            shutil.copyfile(checkout / name, source / name)
        shutil.copytree(checkout / "movebench", source / "movebench",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        wheels = self.root / "wheels"
        package = self.root / "package"
        pip = [sys.executable, "-B", "-m", "pip", "--isolated", "--disable-pip-version-check"]
        build = subprocess.run(
            [*pip, "wheel", "--no-deps", "--no-build-isolation", "--no-index",
             "--wheel-dir", str(wheels), str(source)],
            cwd=self.root, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
        install = subprocess.run(
            [*pip, "install", "--no-deps", "--no-index", "--no-compile",
             "--target", str(package), str(next(wheels.glob("*.whl")))],
            cwd=self.root, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(install.returncode, 0, install.stdout + install.stderr)
        self.assertFalse((package / "configs").exists())
        self.assertFalse((self.root / "configs").exists())
        experiment = self.root / "experiment.py"
        experiment.write_text("EXPERIMENT = " + repr({
            "name": "installed", "studies": "mini", "timescales": ["1h"],
            "covariate_sets": ["lite"], "methods": ["baseline_nomove", "issf_linear"],
            "release": "1.0.0", "data_root": str(self.destination),
        }))
        code = textwrap.dedent("""
            import os
            import runpy
            import sys
            from pathlib import Path

            package, data, checkout, source = map(Path, sys.argv[1:])
            sys.path.insert(0, str(package))

            def check_access(event, args):
                if event in {"socket.connect", "socket.getaddrinfo"}:
                    raise AssertionError("Network access is forbidden")
                if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
                    path = Path(os.fsdecode(args[0])).absolute()
                    if path.is_relative_to(checkout) or path.is_relative_to(source):
                        raise AssertionError(f"Read outside the installed package: {path}")

            sys.addaudithook(check_access)
            sys.modules["ee"] = None

            import movebench
            import numpy as np
            import pandas as pd
            import torch
            from movebench import Study
            from movebench.bench import planning
            from movebench.bench.moveformer_taxa import moveformer_taxon_for_study
            from movebench.trajectories import read_prepared_steps

            assert Path(movebench.__file__).is_relative_to(package)
            study = Study("land", release="1.0.0", data_root=data)
            steps, _, _ = read_prepared_steps(study.study_dir, timescale="1h")
            assert steps["point_id_start"].tolist() == [1, 2, 3]
            dataset = study.step_candidate_dataset(split="test_temporal", subset_env_layers=["dem"])
            env, valid = dataset.reader.load_env_valid_rows(band_ids=["dem.elevation"], row_idxs=[0])
            torch.testing.assert_close(env, torch.full((1, 1, 2), 3.))
            assert valid.all()
            for layer in ("dem", "hii"):
                raster = study.layer_io().load_layer(
                    layer, bounds_latlon=(-.1, -.1, .1, .1), timestamp=pd.Timestamp("2021-01-01"),
                )
                np.testing.assert_array_equal(raster.array, np.ones_like(raster.array))
            vector, _ = moveformer_taxon_for_study("acacio_967b7813")
            assert vector.size > 0
            runs = planning.expand_experiment(planning.load_experiment("experiment.py"))
            assert len(runs) == 2, runs
            assert all(run["release"] == "1.0.0" for run in runs)

            sys.argv = ["movebench", "download", "points", "--help"]
            try:
                runpy.run_path(str(package / "bin/movebench"), run_name="__main__")
            except SystemExit as exc:
                assert exc.code == 0
        """)
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith("MOVEBENCH_") and key != "SLURM_JOB_ID"}
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", code, str(package), str(self.destination),
             str(checkout), str(source)],
            cwd=self.root, env=environment, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--timescales", result.stdout)

    def test_point_subsets_load_and_preserve_previously_installed_layers(self):
        options = {**self.options, "kind": "points", "timescales": "1h", "splits": "test-temporal"}
        for selected in ("dem", "ndvi"):
            self.assertEqual(download_release(**options, layers=selected), 0, self.output.getvalue())
            study = Study("land", release="1.0.0", data_root=self.destination)
            dataset = study.step_candidate_dataset(split="test_temporal", subset_env_layers=["dem"])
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
        original = Study("land", release="draft", data_root=self.source).step_candidate_dataset(**options)
        expected = original.load_batch([0])["move"]
        self.assertEqual(download_release(**self.options, kind="points", timescales="1h",
                         splits="test_temporal", layers="dem"), 0, self.output.getvalue())
        study = Study("land", release="1.0.0", data_root=self.destination)
        with patch("movebench.features.normalization.movement_stats_from_reader", side_effect=AssertionError("Training arrays read")):
            dataset = study.step_candidate_dataset(**options)
            torch.testing.assert_close(dataset.load_batch([0])["move"], expected, rtol=0, atol=0)
            override = {**original._movement_stats, "sl_mean": 0.}
            overridden = study.step_candidate_dataset(**options, movement_stats=override)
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
            dataset = study.step_candidate_dataset(split="test_temporal", subset_env_layers=["dem"])
            env, _ = dataset.reader.load_env_valid_rows(band_ids=["dem.elevation"], row_idxs=[0])
            torch.testing.assert_close(env, torch.full((1, 1, 2), 3.))
            raster = study.layer_io().load_layer(
                "hii", bounds_latlon=(-.1, -.1, .1, .1), timestamp=pd.Timestamp("2021-01-01")
            )
            np.testing.assert_array_equal(raster.array, np.ones_like(raster.array))
            layers_config = self.root / "hii-dem.yaml"
            layers_config.write_text("layers: [hii, dem]\nraster_params:\n  buffer:\n    step_time: 1h\n")
            chips = study.raster_dataset(layers_config=layers_config, mode="steps",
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

    def test_benchmark_jobs_keep_release_paths_and_saved_preparation(self):
        self.addCleanup(config.resolve_timescale.cache_clear)
        self.assertEqual(download_release(**self.options, kind="points", timescales="1h"), 0)
        self.assertEqual(download_release(**self.options, kind="rasters", timescales="1h",
                                         layers=ALPHAEARTH_LAYER), 0)
        source = self.installed.parent.parent
        second = source.with_name("1.1.0")
        shutil.copytree(source, second)
        definition = yaml.safe_load((second / "release.yaml").read_text())
        definition["release"] = "1.1.0"
        (second / "release.yaml").write_text(yaml.safe_dump(definition))
        readiness = {}
        runs = []
        for version in ("1.0.0", "1.1.0"):
            experiment = {
                "name": "fixture", "studies": "mini", "timescales": ["1h"],
                "covariate_sets": ["all"], "methods": ["baseline_nomove"],
                "release": version, "data_root": str(self.destination),
            }
            planned = planning.expand_experiment(experiment, readiness_map=readiness)
            self.assertEqual(len(planned), 1, experiment["blocked"])
            runs.extend(planned)
        self.assertEqual(len(readiness), 2)
        self.assertNotEqual(runs[0]["run_key"], runs[1]["run_key"])
        self.assertNotEqual(planning._shared_group_signature(runs[0]), planning._shared_group_signature(runs[1]))
        moved = {**runs[0], "data_root": str(self.root / "another-location")}
        self.assertNotEqual(planning._run_key(moved), runs[0]["run_key"])
        with patch.object(config.releases, "LATEST_RELEASE", "future-release"):
            for saved in json.loads(json.dumps(runs)):
                resolved = artifacts._resolve_artifacts_for_run(saved)
                self.assertEqual(resolved["status"], "resolved", resolved)
                inputs = resolved["splits"]["train"].inputs
                self.assertEqual(inputs["prepared_timescale"], "1h")
                self.assertEqual(inputs["study_dir"], self.destination / "releases" / saved["release"] / "studies/land")
                self.assertEqual(saved["input_hash"], "saved-1h")
                gpu_experiment = {
                    **experiment, "release": saved["release"], "methods": ["deepssf"],
                    "deepssf_data": "gpu", "covariate_sets": ["alphaearth_only"],
                }
                [gpu_run] = planning.expand_experiment(gpu_experiment)
                gpu = artifacts._resolve_artifacts_for_run(gpu_run)
                self.assertEqual(gpu["status"], "resolved", gpu)
                self.assertEqual(gpu["splits"]["train"].inputs["prepared_timescale"], "1h")
                plan = gpu["splits"]["train"].inputs["plan"]
                self.assertEqual(plan.layers_in_order, [ALPHAEARTH_LAYER])
                self.assertEqual(plan.chip_groups, {})
                self.assertEqual(plan.derived_dependencies, {})
                self.assertEqual(plan.rasters_hash, self.plans["1h"].rasters_hash)

    def test_status_and_summary_use_the_requested_release(self):
        self.addCleanup(config.resolve_timescale.cache_clear)
        self.addCleanup(artifacts._train_step_count.cache_clear)
        self.assertEqual(download_release(**self.options, kind="points", timescales="1h"), 0)
        manifest_path = self.study_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["trajectories"] = {"split_keys": ["train", "test_temporal"]}
        manifest_path.write_text(json.dumps(manifest))
        module = self.root / "experiment.py"
        module.write_text("EXPERIMENT = " + repr({
            "name": "fixture", "studies": "mini", "timescales": ["1h"],
            "covariate_sets": ["all"], "methods": ["baseline_nomove"],
            "release": "1.0.0", "data_root": str(self.destination),
        }))
        with (
            patch.object(planning, "checked_in_experiment_module_paths", return_value=[str(module)]),
            patch.object(config.releases, "LATEST_RELEASE", "future-release"),
            patch.object(artifacts, "fit_interval_step_support", side_effect=AssertionError("Recomputed steps")),
            patch.object(report, "_report_root", return_value=self.root / "report"),
        ):
            for overrides, version, root in (
                (None, "1.0.0", self.destination),
                ({"release": "1.0.0"}, "1.0.0", self.destination),
                ({"data_root": str(self.destination)}, "1.0.0", self.destination),
                ({"release": "draft", "data_root": str(self.source)}, "draft", self.source),
            ):
                with self.subTest(overrides=overrides):
                    selection = {"studies_override": ["mini"], "data_selection": overrides}
                    snapshot = planning.status_snapshot(**selection)
                    self.assertEqual(snapshot["studies"][0]["release"], version)
                    self.assertEqual(snapshot["studies"][0]["data_root"], str(root))
                    self.assertEqual(snapshot["counts"]["planned_runs"], 1)
                    self.assertEqual(snapshot["counts"]["study_timescale_pairs"], 3)
                    result = summary.build_current_summary_payload(**selection)
                    self.assertEqual(result["overall"]["planned_runs"], 1)
                    written = report.write_report(status_snapshot=snapshot, allow_metric_repair=False)
                    saved_report = json.loads(Path(written["status_report_path"]).read_text())
                    self.assertEqual(saved_report["data_selection"], {"release": version, "data_root": str(root)})
                    html = Path(written["index_path"]).read_text()
                    self.assertIn(f"Data release: {version}", html)
                    self.assertIn(f"Data directory: {root}", html)
                    self.assertEqual([run["run_key"] for run in saved_report["planned_runs"]], snapshot["planned_run_keys"])
                    plot_status = {plot["split_key"]: plot["status"] for plot in saved_report["plots"]["main_results"]}
                    self.assertEqual(plot_status["test_temporal"], "no_data")
                    self.assertEqual(plot_status["test_individual"], "not_applicable" if version == "draft" else "no_data")
            unversioned = planning.load_experiment(str(module), data_selection={"release": None})
            self.assertIsNone(unversioned["release"])
            self.assertEqual(unversioned["data_root"], str(self.destination))

    def test_result_loading_preserves_experiment_settings_and_accepts_overrides(self):
        self.addCleanup(config.resolve_timescale.cache_clear)
        self.addCleanup(artifacts._train_step_count.cache_clear)
        self.assertEqual(download_release(**self.options, kind="points", timescales="1h"), 0)
        shutil.copytree(self.draft, self.destination / "releases/draft")
        shutil.copytree(self.destination / "releases/1.0.0", self.source / "releases/1.0.0")
        module = self.root / "experiment.py"
        module.write_text("EXPERIMENT = " + repr({
            "name": "main_results", "studies": "mini", "timescales": ["1h"],
            "covariate_sets": ["all"], "methods": ["baseline_nomove", "baseline_randomwalk"],
            "release": "1.0.0", "data_root": str(self.destination),
        }))
        selections = [
            {"release": "1.0.0", "data_root": str(self.destination)},
            {"release": "draft", "data_root": str(self.destination)},
            {"release": "1.0.0", "data_root": str(self.source)},
            {"release": "draft", "data_root": str(self.source)},
        ]
        latest = {}
        for selection, scores in zip(selections, [(10., 5.), (20., 15.), (8., 2.), (12., 12.)]):
            runs = planning.expand_experiment(planning.load_experiment(str(module), data_selection=selection))
            self.assertEqual(len(runs), 2)
            for run, score in zip(runs, scores):
                latest[run["run_key"]] = {
                    "status": "completed",
                    "metrics": {split: {"energy_score": score} for split in run["evaluation_split_keys"]},
                }
        with (
            patch.object(planning, "checked_in_experiment_module_paths", return_value=[str(module)]),
            patch.object(config.releases, "LATEST_RELEASE", "future-release"),
        ):
            for module_path in (None, module):
                for overrides, selection, ratio in (
                    (None, selections[0], .5),
                    ({"release": "draft"}, selections[1], .75),
                    ({"data_root": str(self.source)}, selections[2], .25),
                    (selections[3], selections[3], 1.),
                ):
                    with self.subTest(module_path=module_path, overrides=overrides):
                        loaded = results.load_results(
                            "main_results", experiment_module_path=module_path,
                            data_selection=overrides, latest_run_records=latest,
                        )
                        self.assertEqual(len(loaded), 4)
                        self.assertEqual(loaded[["release", "data_root"]].drop_duplicates().to_dict("records"), [selection])
                        normalized = results.normalize_results(
                            loaded, baseline_method="baseline_nomove", by=["study_id", "timescale", "split_key"],
                        )
                        averaged = results.aggregate_results(normalized, by=["method", "timescale", "split_key"])
                        self.assertEqual(averaged["normalized_energy_score_mean"].tolist(), [ratio, ratio])

    def test_partial_installation_reports_missing_studies(self):
        self.addCleanup(config.resolve_timescale.cache_clear)
        self.addCleanup(artifacts._train_step_count.cache_clear)
        self.assertEqual(download_release(**self.options, kind="points", timescales="1h"), 0)
        experiment = {
            "name": "main_results", "studies": "all", "timescales": ["1h"],
            "covariate_sets": ["all"], "methods": ["baseline_nomove"],
            "release": "1.0.0", "data_root": str(self.destination),
        }
        module = self.root / "experiment.py"
        module.write_text("EXPERIMENT = " + repr(experiment))
        with (
            patch.object(planning, "checked_in_experiment_module_paths", return_value=[str(module)]),
            patch.object(report, "_report_root", return_value=self.root / "report"),
        ):
            snapshot = planning.status_snapshot()
            self.assertEqual(snapshot["counts"]["studies"], 2)
            self.assertEqual(snapshot["counts"]["planned_runs"], 1)
            missing = next(study for study in snapshot["studies"] if study["study_id"] == "raw-only")
            for readiness in missing["timescales"]:
                self.assertFalse(readiness["fully_runnable"])
                self.assertIn("Study directory not found", readiness["blocked_reasons"][0])
            result = summary.build_current_summary_payload()
            self.assertEqual(result["overall"]["planned_runs"], 2)
            self.assertEqual(result["overall"]["blocked_runs"], 1)
            self.assertIn("raw-only", summary.render_summary_text(result))
            written = report.write_report(status_snapshot=snapshot, allow_metric_repair=False)
            saved = json.loads(Path(written["status_report_path"]).read_text())
            self.assertEqual(saved["counts"]["blocked_runs"], 1)
            self.assertEqual(saved["blocked_runs"][0]["study_id"], "raw-only")

        experiment["methods"] = ["moveformer_full_trainonly"]
        self.assertEqual(planning.expand_experiment(experiment), [])
        self.assertTrue(any(
            "Missing training studies: raw-only" in entry["reason"]
            for entry in experiment["blocked"]
        ))

    def test_final_release_summary_reports_missing_caches_without_download_diagnosis(self):
        self.addCleanup(config.resolve_timescale.cache_clear)
        self.addCleanup(artifacts._train_step_count.cache_clear)
        for kind in ("points", "rasters"):
            self.assertEqual(download_release(**self.options, kind=kind, timescales="1h"), 0)
        module = self.root / "experiment.py"
        module.write_text("EXPERIMENT = " + repr({
            "name": "main_results", "studies": "mini", "timescales": ["1h"],
            "covariate_sets": ["all"], "methods": ["deepssf"],
            "release": "1.0.0", "data_root": str(self.destination),
        }))
        with (
            patch.object(planning, "checked_in_experiment_module_paths", return_value=[str(module)]),
            patch.object(summary, "load_chip_request_status_for_extract") as request_status,
        ):
            result = summary.build_current_summary_payload(studies_override=["mini"])
            self.assertEqual(result["overall"]["blocked_runs"], 1)
            self.assertEqual(result["download_status"]["pairs_considered"], 0)
            rendered = summary.render_summary_text(result)
            self.assertIn("missing deepSSF cache", rendered)
            self.assertNotIn("incomplete downloads likely block", rendered)
            request_status.assert_not_called()

    def test_benchmark_overrides_reach_local_and_slurm_jobs(self):
        self.addCleanup(config.resolve_timescale.cache_clear)
        self.addCleanup(artifacts._train_step_count.cache_clear)
        self.assertEqual(download_release(**self.options, kind="points", timescales="1h"), 0)
        module = self.root / "experiment.py"
        module.write_text("EXPERIMENT = " + repr({
            "name": "fixture", "studies": "mini", "timescales": ["1h"],
            "covariate_sets": ["all"], "methods": ["baseline_nomove"],
            "release": "not-installed", "data_root": "/not-installed",
        }))
        flags = [str(module), "--release", "1.0.0", "--data-root", str(self.destination)]
        self.assertEqual(main(["bench", "plan", *flags]), 0)
        self.assertIn("Runnable runs: 1", self.output.getvalue())
        self.assertEqual(main(["bench", "run", *flags, "--max-runs", "0"]), 0)
        with patch.object(slurm_bench, "run_sbatch_queue", return_value=0) as queue:
            self.assertEqual(main(["slurm", "bench", "run", *flags]), 0)
            [request] = queue.call_args.kwargs["requests"]
            [task] = request.tasks
            self.assertEqual(task["run_payload"]["release"], "1.0.0")
            self.assertEqual(task["run_payload"]["data_root"], str(self.destination))

    def test_draft_summary_includes_failed_raster_downloads(self):
        self.addCleanup(config.resolve_timescale.cache_clear)
        self.addCleanup(artifacts._train_step_count.cache_clear)
        self.assertEqual(download_release(**self.options, kind="points", timescales="1h"), 0)
        (self.study_dir / "rasters" / self.plans["1h"].rasters_hash).mkdir(parents=True)
        module = self.root / "experiment.py"
        experiment = {
            "name": "main_results", "studies": "mini", "timescales": ["1h"],
            "covariate_sets": ["all"], "methods": ["baseline_nomove", "deepssf"],
            "release": "draft", "data_root": str(self.source),
        }
        module.write_text("EXPERIMENT = " + repr(experiment))
        other = self.root / "other_experiment.py"
        other.write_text("EXPERIMENT = " + repr({
            **experiment, "name": "baselines", "release": "not-installed", "data_root": "/not-installed",
        }))
        with (
            patch.object(planning, "checked_in_experiment_module_paths", return_value=[str(module), str(other)]),
            patch.object(summary, "load_chip_request_status_for_extract", return_value={
                "status": "failed", "report": {"chip_groups": {"high_res": {"failed": 2}}},
            }) as request_status,
        ):
            result = summary.build_current_summary_payload(
                studies_override=["mini"], experiments_override=["main_results"]
            )
            self.assertEqual(result["download_status"]["failed_pairs"], 1)
            self.assertEqual(result["overall"]["studies"], 1)
            request_status.assert_called_once()
            self.assertEqual(request_status.call_args.kwargs["study"].study_dir, self.study_dir)

    def test_pack_builds_a_cache_inside_the_selected_release(self):
        self.addCleanup(config.resolve_timescale.cache_clear)
        self.assertEqual(download_release(**self.options, kind="rasters", timescales="12h",
                                         splits="test_temporal", layers="dem"), 0)
        layers = self.root / "dem-12h.yaml"
        layers.write_text("layers: [dem]\nraster_params:\n  buffer:\n    step_time: 12h\n")
        for target in ("fit_train_step_support", "select_step_starts_with_support"):
            self.enterContext(patch(f"movebench.trajectories.{target}", side_effect=AssertionError(target)))
        options = {
            "studies": ["mini"], "timescales": ["12h"], "splits": ["train", "test_temporal"],
            "release": "1.0.0", "data_root": self.destination,
            "layers_config": str(layers), "build_workers": 0,
        }
        jobs = pack.resolve_pack_jobs(**options)
        self.assertEqual(len(jobs), 1)
        self.assertTrue(str(jobs[0].timescale["sampler_config"]).startswith(str(self.installed.parent.parent)))
        for point_id, (cache_dir, manifest) in enumerate(pack.execute_pack_job(jobs[0]), 1):
            self.assertTrue(cache_dir.is_relative_to(self.installed / "cache"))
            self.assertEqual(manifest["band_ids"], ["dem.elevation"])
            self.assertEqual(manifest["num_samples"], 1)
            with tarfile.open(next((cache_dir / "shards").glob("*.tar"))) as archive:
                member = next(member for member in archive.getmembers() if member.name.endswith(".pth"))
                sample = torch.load(io.BytesIO(archive.extractfile(member).read()), weights_only=False)
                self.assertEqual(sample[-1], point_id)
        resolved = artifacts._resolve_artifacts_for_run({
            "study_id": "land", "release": "1.0.0", "data_root": str(self.destination),
            "timescale": "12h", "method": "deepssf", "band_ids": ["dem.elevation"],
            "evaluation_split_keys": ["test_temporal"],
            "rasters_hash": self.plans["12h"].rasters_hash,
        })
        self.assertEqual(resolved["status"], "resolved", resolved)
        self.assertEqual(resolved["splits"]["train"].inputs["study_dir"], self.installed)
        self.assertEqual(pack.resolve_pack_jobs(**options), [])
        self.assertEqual(pack.resolve_pack_jobs(**{**options, "timescales": ["7d"], "layers_config": None}), [])
        self.assertIn("Too few observations", self.output.getvalue())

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

    def test_unsupported_intervals_skip_layer_selection(self):
        url = self.base + "1.0.0/trajectories.zip"
        with zipfile.ZipFile(io.BytesIO(self.host.files[url])) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        settings = yaml.safe_load(members["layers-7d.yaml"])
        settings["layers"] = ["dem"]
        members["layers-7d.yaml"] = yaml.safe_dump(settings)
        self.host.files[url] = zip_bytes(members)

        for kind in ("points", "rasters"):
            for layers in ("ndvi", "lite"):
                for timescales in ("1h,7d", "7d,1h"):
                    with self.subTest(kind=kind, layers=layers, timescales=timescales):
                        destination = self.root / f"{kind}-{layers}-{timescales}"
                        offset = self.output.tell()
                        self.assertEqual(download_release(
                            **{**self.options, "data_root": destination}, kind=kind,
                            timescales=timescales, splits="test_temporal", layers=layers,
                        ), 0, self.output.getvalue()[offset:])
                        output = self.output.getvalue()[offset:]
                        self.assertIn("SKIP land 7d: Too few observations.", output)
                        self.assertIn(f"OK land 1h: {kind} installed", output)
                        installed = destination / "releases/1.0.0/studies/land"
                        if kind == "points":
                            store = point_store_dir(study_dir=installed, split="test_temporal",
                                                    rasters_hash=self.plans["1h"].rasters_hash,
                                                    sampler_hash=self.sampler_hash)
                            expected = {"landsat_ndvi"} if layers == "ndvi" else {"landsat_ndvi", "dem"}
                            self.assertEqual(set(read_manifest(store / "manifest.json").layers), expected)
                        else:
                            chip = installed / "rasters" / self.plans["1h"].rasters_hash / "chips/high_res/00002.tif"
                            self.assertTrue(chip.is_file())

    def test_trajectories_defaults_and_unavailable_intervals(self):
        self.assertEqual(download_release(**{**self.options, "studies": None}, kind="trajectories"), 0)
        self.assertTrue((self.installed.parent / "raw-only/trajectories.csv").exists())
        self.assertTrue((self.installed / "steps-12h.csv").exists())
        self.assertFalse((self.installed / "points").exists())
        self.assertEqual(download_release(**self.options, kind="points", timescales="7d"), 0)
        self.assertIn("Too few observations", self.output.getvalue())
        for filters in ({"timescales": "unknown"}, {"splits": "unknown"}, {"splits": "unused"}):
            with self.assertRaisesRegex(ValueError, "Unknown"):
                download_release(**self.options, kind="points", **filters)
        for layers in ("unknown", "landsat"):
            for kind in ("points", "rasters"):
                with self.subTest(layers=layers, kind=kind):
                    offset = self.output.tell()
                    self.assertEqual(download_release(
                        **self.options, kind=kind, timescales="1h", layers=layers,
                    ), 2)
                    self.assertIn(f"ERROR land: Unknown layer {layers!r}", self.output.getvalue()[offset:])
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
        self.host.files[self.base + "1.1.0/baseline_scores.csv"] = self.host.files[
            self.base + "1.0.0/baseline_scores.csv"
        ].replace(b"1.0.0", b"1.1.0")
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
            dataset = study.step_candidate_dataset(split="test_temporal", subset_env_layers=["dem"], normalize_movement=False)
            values, _ = dataset.reader.load_env_valid_rows(band_ids=["dem.elevation"], row_idxs=[0])
            torch.testing.assert_close(values, torch.full((1, 1, 2), expected))
        self.assertEqual(download_release(**{**options, "release": "1.1.0", "kind": "rasters", "layers": "ndvi"}), 0)
        study = Study("land", release="1.1.0", data_root=self.destination)
        state = json.loads((study.study_dir / ".movebench_zip_download/state.json").read_text())["files"]
        by_suffix = {Path(name).name: item for name, item in state.items()}
        self.assertEqual(by_suffix["dem.env.npy"]["archive"], self.base + "1.1.0/changed.zip")
        self.assertEqual(by_suffix["dem.valid.npy"]["archive"], self.base + "1.0.0/points/land.zip")
        self.assertEqual(by_suffix["00002.tif"]["archive"], self.old_url)


class MarineReleaseDownloadTest(ReleaseDownloadFixture):
    marine = True

    def test_candidate_lite_uses_study_membership_with_all_layers_installed(self):
        self.assertEqual(download_release(**self.options, kind="points", timescales="1h"), 0)
        directory = self.destination / "releases/1.0.0"
        definition = yaml.safe_load((directory / "release.yaml").read_text())
        rows, support, _ = read_prepared_steps(directory / "studies/land", timescale="1h", splits=["train"])
        for marine, expected in (
            (False, ["dem.elevation", "landsat_ndvi.NDVI"]),
            (True, ["bathymetry.deptho", "chlorophyll_30d.chlor_a_mean"]),
        ):
            definition["named_sets"]["marine"] = ["land"] if marine else []
            (directory / "release.yaml").write_text(yaml.safe_dump(definition))
            for release in ("1.0.0", None):
                global_marine = marine if release is None else not marine
                with self.subTest(marine=marine, release=release), patch(
                    "movebench.study.MARINE_STUDIES", ("land",) if global_marine else ()
                ), patch(
                    "movebench.datasets.step_candidates.load_step_rows", return_value=(rows, support)
                ):
                    study = Study("land", release=release,
                                  data_root=self.destination if release else directory)
                    dataset = study.step_candidate_dataset(
                        subset_env_layers=["lite"], layers_config=directory / "layers-1h.yaml",
                        sampler_config=self.sampler,
                    )
                    self.assertEqual(dataset.plan.band_ids_in_order(), expected)
                    self.assertEqual(dataset.load_batch([0])["env"].shape, (1, 2, 2))
                    if release is not None:
                        loader = study.step_candidate_loader("1h", layers="lite")
                        self.assertEqual(loader.dataset.band_ids, expected)

    def test_lite_downloads_marine_layers_from_release_membership(self):
        for kind in ("points", "rasters"):
            expected = None
            for number, layers in enumerate((["bathymetry", "chlorophyll_30d"], "lite", ["lite"])):
                with self.subTest(kind=kind, layers=layers):
                    destination = self.root / f"marine-{kind}-{number}"
                    self.assertEqual(download_release(
                        **{**self.options, "data_root": destination}, kind=kind,
                        timescales="1h", splits="test_temporal", layers=layers,
                    ), 0, self.output.getvalue())
                    installed = destination / "releases/1.0.0/studies/land"
                    actual = {path.relative_to(installed).as_posix(): path.read_bytes()
                              for path in installed.rglob("*") if path.is_file()
                              and ".movebench_zip_download" not in path.parts}
                    if expected is None:
                        expected = actual
                    else:
                        self.assertEqual(actual, expected)
                    if kind == "points":
                        store = point_store_dir(study_dir=installed, split="test_temporal",
                                                rasters_hash=self.plans["1h"].rasters_hash,
                                                sampler_hash=self.sampler_hash)
                        self.assertEqual(list(read_manifest(store / "manifest.json").bands),
                                         ["bathymetry.deptho", "chlorophyll_30d.chlor_a_mean"])
                        dataset = Study("land", release="1.0.0", data_root=destination).step_candidate_dataset(
                            split="test_temporal", subset_env_layers=["lite"]
                        )
                        self.assertEqual(dataset.plan.band_ids_in_order(),
                                         ["bathymetry.deptho", "chlorophyll_30d.chlor_a_mean"])
                        self.assertEqual(dataset.load_batch([0])["env"].shape, (1, 2, 2))
                    else:
                        root = installed / "rasters" / self.plans["1h"].rasters_hash
                        self.assertEqual({path.relative_to(root).as_posix() for path in root.rglob("*.tif")},
                                         {"chips/marine/00002.tif", "tiles/bathymetry/tile_000.tif",
                                          "tiles/bathymetry/tile_001.tif"})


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
