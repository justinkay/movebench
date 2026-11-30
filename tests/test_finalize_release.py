import csv
import gzip
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from finalize_release import finalize_release, main
from movebench.layers import REGISTRY


class FinalizeReleaseTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data_root = self.root / "data"
        self.draft = self.data_root / "releases" / "1.0.0-dev1"
        self.draft.mkdir(parents=True)
        self.artifacts = self.root / "artifacts"
        self.archives = self.root / "archives"
        self.archives.mkdir()
        self.output = self.root / "output"
        self.archive_url = "https://example.invalid/original/land.zip"
        self.raster_zip = self.archives / "original-land.zip"
        self.archive_csv = self.archives / "archives.csv"
        self.definition = {
            "release": "1.0.0-dev1", "status": "draft",
            "studies": ["land", "raw-only"],
            "named_sets": {"mini": ["land"], "marine": []},
            "timescales": {}, "sampler_config": "sampler.yaml",
            "splits": ["train", "test_temporal", "test_individual"],
            "shared_sources": {}, "layer_definitions": {},
            "publication_url": "https://example.invalid/releases",
        }
        for name in ("hii", "bioclim"):
            spec = asdict(REGISTRY.get(name))
            if name == "hii":
                spec["year_bounds"] = [2019, 2020]
                filenames = [f"hii_{year}-01-01.tif" for year in (2019, 2020)]
            else:
                spec["bands"] = ["bio_1", "bio_2"]
                filenames = [f"wc2.1_30s_bio_{band}.tif" for band in (1, 2)]
            source = self.root / "shared-sources" / name
            source.mkdir(parents=True)
            for filename in filenames:
                (source / filename).write_bytes(f"original {filename}".encode())
            (source / "unlisted.tif").write_bytes(b"do not package")
            self.definition["shared_sources"][name] = {"path": str(source), "revision": 1}
            self.definition["layer_definitions"][name] = spec
        (self.draft / "sampler.yaml").write_text("type: empirical\n")
        self.preparation = {}
        for interval in ("1h", "12h", "7d"):
            self.definition["timescales"][interval] = {
                "layers_config": f"layers-{interval}.yaml",
                "marine_layers_config": f"marine-layers-{interval}.yaml",
            }
            for filename in self.definition["timescales"][interval].values():
                (self.draft / filename).write_text("layers: [dem, hii, bioclim]\n")
            if interval == "7d":
                self.preparation[interval] = {"status": "unsupported", "reason": "Too few observations."}
                continue
            record = {
                "status": "available", "examples": f"steps-{interval}.csv",
                "rasters_hash": f"rasters-{interval}", "sampler_hash": "sampler",
                "input_hash": hashlib.sha256(interval.encode()).hexdigest(),
                "selected_splits": self.definition["splits"],
                "split_counts": {"train": 1, "test_temporal": 1},
            }
            self.preparation[interval] = record
            for split in ("train", "test_temporal"):
                store = self.artifacts / "land" / "points" / split / f"rasters-{interval}" / "sampler"
                (store / "shared").mkdir(parents=True)
                (store / "layers").mkdir()
                np.save(store / "shared/shared.npy", np.array([1, 2], dtype=np.int64))
                np.save(store / "layers/dem.env.npy", np.array([[[1., 2.]]], dtype=np.float32))
                np.save(store / "layers/dem.valid.npy", np.array([[[True, False]]]))
                metadata = {
                    "schema_version": "6", "study_id": "land", "split": split,
                    "created_at": "original", "rasters_hash": record["rasters_hash"],
                    "sampler_hash": "sampler",
                    "shared": {"path": "shared/shared.npy"},
                    "layers": {"dem": {"env_path": "layers/dem.env.npy", "valid_path": "layers/dem.valid.npy"}},
                    "bands": {"dem.elevation": {"layer": "dem", "channel_idx": 0}},
                }
                (store / "manifest.json").write_text(json.dumps(metadata))
                (store / "scratch.npy").write_bytes(b"do not package")
                if split == "train":
                    (store / "train_stats.json").write_text(json.dumps({
                        "schema_version": "4", "band_stats": {"dem.elevation": {"mean": 1.5, "std": .5}},
                    }))
        for study in self.definition["studies"]:
            directory = self.draft / "studies" / study
            directory.mkdir(parents=True)
            (directory / "trajectories.csv").write_text("point_id,timestamp\n1,2020-01-01\n")
            records = self.preparation if study == "land" else {
                interval: {"status": "unsupported", "reason": "Too few observations."}
                for interval in self.definition["timescales"]
            }
            (directory / "manifest.json").write_text(json.dumps({
                "study_id": study, "created_at": "from staging", "preparation": records,
            }))
            for record in records.values():
                if record["status"] == "available":
                    (directory / record["examples"]).write_text("point_id_start,point_id_end\n1,2\n")
            (directory / "steps-unused.csv").write_text("do not package")
        (self.draft / "release.yaml").write_text(yaml.safe_dump(self.definition))

        self.raster_members = {}
        with zipfile.ZipFile(self.raster_zip, "w", zipfile.ZIP_STORED) as archive:
            for interval in ("1h", "12h"):
                for filename in (
                    "chips_meta.json", "chips/high_res/00001.tif",
                    "tiles/dem/index.json", "tiles/dem/tile_000.tif",
                    "tiles/annual/index_2020.json", "tiles/annual/tile_000_2020.tif",
                ):
                    member = f"land/rasters/rasters-{interval}/{filename}"
                    content = b"original raster data" if filename.endswith(".tif") else b"{}"
                    archive.writestr(member, content)
                    self.raster_members[member.removeprefix("land/")] = member
                archive.writestr(f"land/rasters/rasters-{interval}/download_reports/old.json", "old")
                archive.writestr(f"land/rasters/rasters-{interval}/cache/scratch.tif", "old")
            for member in (
                "land/trajectories.csv", "land/manifest.json", "land/steps-1h.csv",
                "land/rasters/unused/chips/high_res/00001.tif",
                "land/features/points/old.npy", "land/cache/model.pt",
            ):
                archive.writestr(member, "old contents")
        with self.archive_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["study_id", "file_name", "content_url", "content_size_bytes"])
            writer.writeheader()
            writer.writerow({
                "study_id": "land", "file_name": self.raster_zip.name,
                "content_url": self.archive_url, "content_size_bytes": self.raster_zip.stat().st_size,
            })
        self.options = dict(
            draft_version="1.0.0-dev1", final_version="1.0.0", data_root=self.data_root,
            artifacts_dir=self.artifacts, raster_archives_manifest=self.archive_csv,
            output_dir=self.output,
        )
        self.originals = {
            path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()
        }

    def test_packages_only_listed_files_and_preserves_all_sources(self):
        original_open = zipfile.ZipFile.open

        def open_member(archive, *args, **kwargs):
            if Path(archive.filename) == self.raster_zip:
                raise AssertionError("Must not read raster ZIP contents")
            return original_open(archive, *args, **kwargs)

        with (
            patch.object(zipfile.ZipFile, "open", open_member),
            patch.object(Path, "rglob", side_effect=AssertionError("Must not walk data trees")),
            patch.object(np, "load", side_effect=AssertionError("Must not inspect arrays")),
            patch("movebench.trajectories.fit_train_step_support", side_effect=AssertionError),
            patch("movebench.trajectories.select_step_starts_with_support", side_effect=AssertionError),
            patch("movebench.features.points.build_train_sampler", side_effect=AssertionError),
            patch("movebench.features.points.extract_point_feature_stores", side_effect=AssertionError),
        ):
            self.assertEqual(finalize_release(**self.options), self.output)
        for path, content in self.originals.items():
            self.assertEqual(path.read_bytes(), content, str(path))
        final = yaml.safe_load((self.output / "release.yaml").read_text())
        self.assertEqual((final["release"], final["status"]), ("1.0.0", "final"))
        self.assertEqual(final["shared_sources"]["hii"], {"path": "shared/hii", "revision": 1})
        self.assertEqual(final["shared_sources"]["bioclim"]["path"], "shared/bioclim")
        self.assertNotIn(str(self.root), (self.output / "release.yaml").read_text())
        with zipfile.ZipFile(self.output / "trajectories.zip") as archive:
            self.assertEqual(archive.read("release.yaml"), (self.output / "release.yaml").read_bytes())
            for filename in ("sampler.yaml", "layers-1h.yaml", "marine-layers-12h.yaml"):
                self.assertEqual(archive.read(filename), (self.draft / filename).read_bytes())
            self.assertNotIn("studies/land/steps-7d.csv", archive.namelist())
            self.assertNotIn("studies/land/steps-unused.csv", archive.namelist())
            for study in self.definition["studies"]:
                self.assertEqual(archive.read(f"studies/{study}/trajectories.csv"),
                                 (self.draft / "studies" / study / "trajectories.csv").read_bytes())
                packaged = json.loads(archive.read(f"studies/{study}/manifest.json"))
                self.assertEqual(packaged["created_at"], "from staging")
        with zipfile.ZipFile(self.output / "land-points.zip") as archive:
            expected = {
                f"land/points/{split}/rasters-{interval}/sampler/{filename}"
                for split in ("train", "test_temporal")
                for interval in ("1h", "12h")
                for filename in (
                    "manifest.json", "shared/shared.npy",
                    "layers/dem.env.npy", "layers/dem.valid.npy",
                )
            }
            expected.update(
                f"land/points/train/rasters-{interval}/sampler/train_stats.json"
                for interval in ("1h", "12h")
            )
            self.assertEqual(set(archive.namelist()), expected)
            self.assertEqual(len(archive.namelist()), len(expected))
            for member in archive.namelist():
                self.assertNotIn("scratch", member)
                source = self.artifacts / member
                if member.endswith(".json"):
                    original = json.loads(source.read_text())
                    packaged = json.loads(archive.read(member))
                    interval = "12h" if "rasters-12h" in member else "1h"
                    self.assertEqual(packaged.pop("input_hash"), self.preparation[interval]["input_hash"])
                    self.assertEqual(packaged, original)
                else:
                    self.assertEqual(archive.read(member), source.read_bytes())
        with zipfile.ZipFile(self.output / "raw-only-points.zip") as archive:
            self.assertEqual(archive.namelist(), [])
        with zipfile.ZipFile(self.output / "shared.zip") as archive:
            self.assertEqual(set(archive.namelist()), {
                "hii/hii_2019-01-01.tif", "hii/hii_2020-01-01.tif",
                "bioclim/wc2.1_30s_bio_1.tif", "bioclim/wc2.1_30s_bio_2.tif",
            })
            for member in archive.namelist():
                self.assertEqual(archive.read(member), (self.root / "shared-sources" / member).read_bytes())
        for path in self.output.glob("*.zip"):
            with zipfile.ZipFile(path) as archive:
                self.assertTrue(all(info.compress_type == zipfile.ZIP_STORED for info in archive.infolist()))
                self.assertIsNone(archive.testzip())

    def test_file_lists_choose_new_observations_and_keep_original_raster_locations(self):
        finalize_release(**self.options)
        all_rows = {}
        for label in ("land", "raw-only", "shared"):
            with gzip.open(self.output / "files" / f"{label}.csv.gz", "rt", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, ["path", "archive", "member"])
                rows = list(reader)
            self.assertEqual(len(rows), len({row["path"] for row in rows}))
            all_rows[label] = {row["path"]: row for row in rows}
            for row in rows:
                if row["archive"] == self.archive_url:
                    archive_path = self.raster_zip
                    self.assertEqual(row["member"], self.raster_members[row["path"]])
                else:
                    self.assertTrue(row["archive"].startswith("1.0.0/"))
                    archive_path = self.output / row["archive"].removeprefix("1.0.0/")
                with zipfile.ZipFile(archive_path) as archive:
                    archive.getinfo(row["member"])
        for name in ("trajectories.csv", "manifest.json", "steps-1h.csv", "steps-12h.csv"):
            self.assertEqual(all_rows["land"][name]["archive"], "1.0.0/trajectories.zip")
            self.assertEqual(all_rows["land"][name]["member"], f"studies/land/{name}")
        self.assertEqual({path for path in all_rows["land"] if path.startswith("rasters/")}, set(self.raster_members))
        self.assertEqual(set(all_rows["raw-only"]), {"trajectories.csv", "manifest.json"})
        with zipfile.ZipFile(self.output / "land-points.zip") as archive:
            self.assertEqual(
                {row["member"] for row in all_rows["land"].values()
                 if row["archive"] == "1.0.0/land-points.zip"},
                set(archive.namelist()),
            )
        self.assertEqual(len(all_rows["shared"]), 4)
        for path, row in all_rows["shared"].items():
            self.assertEqual(row, {"path": path, "archive": "1.0.0/shared.zip", "member": path})

    def test_selected_interval_and_test_group_still_include_training_statistics(self):
        self.definition["timescales"] = {"1h": self.definition["timescales"]["1h"]}
        self.definition["splits"] = ["test_temporal"]
        (self.draft / "release.yaml").write_text(yaml.safe_dump(self.definition))
        finalize_release(**self.options)
        with zipfile.ZipFile(self.output / "land-points.zip") as archive:
            names = archive.namelist()
            self.assertTrue(any("points/test_temporal/" in name for name in names))
            self.assertEqual([name for name in names if "/train/" in name],
                             ["land/points/train/rasters-1h/sampler/train_stats.json"])
            self.assertFalse(any("rasters-12h" in name or "test_individual" in name for name in names))
        with zipfile.ZipFile(self.output / "trajectories.zip") as archive:
            self.assertNotIn("studies/land/steps-12h.csv", archive.namelist())
            self.assertNotIn("layers-12h.yaml", archive.namelist())
            manifest = json.loads(archive.read("studies/land/manifest.json"))
            self.assertEqual(set(manifest["preparation"]), {"1h"})

    def test_command_and_existing_output_protection(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main([
                "--draft-version", "1.0.0-dev1", "--final-version", "1.0.0",
                "--data-root", str(self.data_root), "--artifacts-dir", str(self.artifacts),
                "--raster-archives-manifest", str(self.archive_csv), "--output-dir", str(self.output),
            ]), 0)
        before = {path: path.read_bytes() for path in self.output.rglob("*") if path.is_file()}
        with self.assertRaises(FileExistsError):
            finalize_release(**self.options)
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)
        self.definition["status"] = "final"
        (self.draft / "release.yaml").write_text(yaml.safe_dump(self.definition))
        with self.assertRaisesRegex(ValueError, "draft release"):
            finalize_release(**{**self.options, "output_dir": self.root / "other-output"})

    def test_missing_required_files_fail_instead_of_being_skipped(self):
        store = self.artifacts / "land/points/train/rasters-1h/sampler"
        for index, path in enumerate((
            store / "layers/dem.env.npy", store / "train_stats.json", self.raster_zip,
            self.root / "shared-sources/hii/hii_2019-01-01.tif",
        )):
            content = path.read_bytes()
            path.unlink()
            with self.subTest(path=path), self.assertRaises(FileNotFoundError):
                finalize_release(**{**self.options, "output_dir": self.root / f"missing-{index}"})
            path.write_bytes(content)


if __name__ == "__main__":
    unittest.main()
