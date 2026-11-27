import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.transform import from_bounds

from movebench.features.points import (
    _StepRequest,
    _empty_shared_array,
    _extract_env_block,
)
from movebench.geometry import lonlat_from_local_xy_m
from movebench.layers.config import parse_layers_config
from movebench.layers.constants import GEE_NODATA_SENTINEL
from movebench.layers.registry import REGISTRY


class ExtractionWorkersTest(unittest.TestCase):
    def test_spawn_matches_serial_with_derived_layers_masks_and_shared_rows(self):
        plan = REGISTRY.resolve(parse_layers_config({
            "layers": ["landsat_ndvi", "landsat_ndwi"],
            "chip_groups": {
                "spectral": {"layers": ["landsat"], "target_scale_m": 30.0},
            },
            "raster_params": {"buffer": {"step_time": "1h"}},
        }))
        point_ids = [70, 10, 110, 20, 90, 30, 80, 40, 100, 50, 120, 60]
        end_lon, end_lat = lonlat_from_local_xy_m(0.0, 0.0, 200.0, 100.0)
        requests = [
            _StepRequest(
                point_id_start=point_id,
                point_id_end=point_id + 1000,
                timestamp=pd.Timestamp("2020-01-01") + pd.Timedelta(hours=index),
                timestamp_end=pd.Timestamp("2020-01-01") + pd.Timedelta(hours=index + 1),
                start_lon=0.0, start_lat=0.0, start_bearing=0.0,
                end_lon=float(end_lon), end_lat=float(end_lat),
                actual_step_time_s=3600.0, step_time_error_s=0.0,
                individual_id=f"animal-{index}", burst_id=index + 1,
            )
            for index, point_id in enumerate(point_ids)
        ]
        state = {
            "num_candidates": 4, "random_seed": 7,
            "valid_lengths": np.array([300.0, 500.0]),
            "valid_turns": np.array([0.0, np.pi]),
        }
        outputs = []
        with tempfile.TemporaryDirectory() as directory:
            study_dir = Path(directory)
            chips = study_dir / "rasters" / plan.rasters_hash / "chips" / "spectral"
            chips.mkdir(parents=True)
            for index, point_id in enumerate(point_ids):
                data = np.ones((7, 41, 41), dtype=np.float32)
                data[1] = 2.0  # green
                data[3] = 3.0 + index  # nir; red remains 1.0
                data[:, 22:, :] = GEE_NODATA_SENTINEL
                with rasterio.open(
                    chips / f"{point_id:05d}.tif", "w", driver="GTiff",
                    width=41, height=41, count=7, dtype="float32",
                    crs="EPSG:4326", transform=from_bounds(-.01, -.01, .01, .01, 41, 41),
                    nodata=GEE_NODATA_SENTINEL,
                ) as raster:
                    raster.write(data)
            for n_workers in (1, 2):
                shared, _metadata = _empty_shared_array(requests, points_per_step=5)
                env, valid = _extract_env_block(
                    study_id="fixture", study_dir=study_dir, plan=plan,
                    reqs=requests, sampler_state=state, n_workers=n_workers,
                    shared_out=shared,
                )
                outputs.append((env, valid, shared))

        serial, spawned = outputs
        torch.testing.assert_close(spawned[0], serial[0], rtol=0, atol=0)
        torch.testing.assert_close(spawned[1], serial[1])
        for field in serial[2].dtype.names:
            np.testing.assert_array_equal(spawned[2][field], serial[2][field])
        np.testing.assert_array_equal(spawned[2]["point_id_start"], point_ids)
        self.assertTrue(spawned[1].any())
        self.assertTrue((~spawned[1]).any())
        self.assertTrue(spawned[1][:, :, -1].all())
        self.assertTrue((spawned[0][~spawned[1]] == 0).all())
        expected_ndvi = torch.tensor([(2.0 + i) / (4.0 + i) for i in range(12)])
        torch.testing.assert_close(spawned[0][:, 0, -1], expected_ndvi)


if __name__ == "__main__":
    unittest.main()
