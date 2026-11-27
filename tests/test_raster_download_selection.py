import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from movebench.download_reports import resolve_chip_request_hash
from movebench.layers.config import FixedStepSpec
from movebench.layers.plan import LayerPlan
from movebench.trajectories import (
    fit_interval_step_support,
    select_raster_download_rows,
)


class RasterDownloadSelectionTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "trajectories.csv"
        self.df = pd.DataFrame(
            {
                "point_id": [80, 20, 70, 10, 60, 30, 50, 40, 90],
                "timestamp": pd.date_range("2020-01-01", periods=9, freq="h"),
                "individual-local-identifier": ["animal"] * 9,
                "location-long": [0, .001, .003, .006, .007, .008, .009, .010, .011],
                "location-lat": [0.0] * 9,
                "set": ["train"] * 4 + ["test_temporal"] * 4 + ["test_individual"],
            }
        )
        self.df.to_csv(self.path, index=False)
        self.step = FixedStepSpec(
            step_time_s=3600, step_multiplier=2.0,
            step_q=0.95, max_step_q=0.99, gap_q=0.999,
        )
        self.support = fit_interval_step_support(
            self.df[self.df["set"] == "train"], **vars(self.step)
        )
        self.plan = LayerPlan(
            rasters_hash="fixture", layers_in_order=[], channels=[],
            chip_groups={}, derived_dependencies={}, step=self.step,
        )
        # Captured from the original Study selector and download hash function.
        self.cases = [
            (["train"], [20], "4c1da9a862fa1ff4"),
            (["test-temporal"], [30, 50], "20fbc5147978c266"),
            (["train", "test-temporal"], [20, 10, 60, 30, 50], "0e072463507ad437"),
            ([], [], None),
            (["missing"], [], None),
            (["test_individual"], [], None),
        ]

    def test_selection_keeps_combined_split_starts_and_input_order(self):
        original = self.df.copy(deep=True)
        for splits, point_ids, _hash in self.cases:
            with self.subTest(splits=splits):
                selected = select_raster_download_rows(
                    self.df, splits=splits, step_spec=self.step, support=self.support
                )
                self.assertEqual(selected["point_id"].tolist(), point_ids)
                pd.testing.assert_frame_equal(
                    selected, self.df[self.df["point_id"].isin(point_ids)]
                )
        pd.testing.assert_frame_equal(self.df, original)

    def test_request_hashes_match_original_selection(self):
        study = SimpleNamespace(trajectories_path=self.path)
        for splits, point_ids, request_hash in self.cases:
            with self.subTest(splits=splits):
                self.assertEqual(
                    resolve_chip_request_hash(study=study, plan=self.plan, splits=splits),
                    (request_hash, len(point_ids)),
                )
        self.df[self.df["set"] != "train"].to_csv(self.path, index=False)
        self.assertEqual(
            resolve_chip_request_hash(
                study=study, plan=self.plan, splits=["test_temporal"]
            ),
            (None, 0),
        )


if __name__ == "__main__":
    unittest.main()
