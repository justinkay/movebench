import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from movebench.features.manifest import (
    PointFeatureManifest,
    read_manifest,
    write_manifest,
)
from movebench.features.points import (
    PointStoreReader,
    _empty_shared_array,
    _layer_store_meta,
    point_store_dir,
)
from movebench.geometry import LOCAL_GEOMETRY
from movebench.layers.config import parse_layers_config
from movebench.layers.download_zip import _extract_entries, _load_entries
from movebench.layers.registry import REGISTRY


class PointLayoutTest(unittest.TestCase):
    def test_file_list_maps_legacy_archive_members_to_points(self):
        buffer = io.BytesIO()
        member = "fixture/features/points/train/r/s/shared/shared.npy"
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr(member, b"payload")
        data = buffer.getvalue()
        record = dict(
            study_id="fixture", content_url="unused", content_length=len(data)
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "movebench.layers.download_zip._RangeReader",
                side_effect=lambda **kw: io.BytesIO(data),
            ),
        ):
            entries = _load_entries(
                None, record, {"points/train/r/s/shared/shared.npy": member}
            )
            self.assertEqual(entries[0]["archive_path"], member)
            self.assertEqual(
                entries[0]["relative_path"], "points/train/r/s/shared/shared.npy"
            )
            completed = []
            self.assertEqual(_extract_entries(Path(directory), None, record, entries, completed), [])
            self.assertEqual(completed, [entries[0]["relative_path"]])
            self.assertFalse((Path(directory) / "features").exists())
            self.assertEqual(
                (Path(directory) / entries[0]["relative_path"]).read_bytes(), b"payload"
            )

    def test_migrated_store_reader_preserves_payload(self):
        # A small schema-6 fixture uses the same manifest validation as real stores.
        plan = REGISTRY.resolve(
            parse_layers_config(
                {"layers": ["dem"], "raster_params": {"buffer": {"step_time": "1h"}}}
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            study = Path(directory)
            old = study / "features/points/train/r/s"
            (old / "shared").mkdir(parents=True)
            shared, meta = _empty_shared_array([], points_per_step=2)
            np.save(old / "shared/shared.npy", shared)
            layers, bands = _layer_store_meta(
                plan=plan,
                env=torch.zeros((0, 1, 2)),
                valid=torch.zeros((0, 1, 2), dtype=torch.bool),
                out_dir=old,
                n_rows=0,
                points_per_step=2,
            )
            write_manifest(
                old / "manifest.json",
                PointFeatureManifest(
                    schema_version="6",
                    study_id="fixture",
                    split="train",
                    created_at="",
                    rasters_hash="r",
                    sampler_hash="s",
                    sampler=dict(type="parametric", num_candidates=1, random_seed=0),
                    extraction=dict(
                        step_selector="interval",
                        step_time_s=3600,
                        gap_q=0.999,
                        points_per_step=2,
                        choice_policy="last_is_true",
                        geometry=LOCAL_GEOMETRY,
                    ),
                    shared=meta,
                    layers=layers,
                    bands=bands,
                ),
            )
            before = (old / "shared/shared.npy").read_bytes()
            (study / "features/points").rename(study / "points")
            new = point_store_dir(
                study_dir=study, split="train", rasters_hash="r", sampler_hash="s"
            )
            reader = PointStoreReader(
                store_dir=new, manifest=read_manifest(new / "manifest.json")
            )
            self.assertEqual(reader.manifest.n_rows, 0)
            self.assertEqual((new / "shared/shared.npy").read_bytes(), before)
            (study / "features").rmdir()


if __name__ == "__main__":
    unittest.main()
