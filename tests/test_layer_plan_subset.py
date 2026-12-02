import unittest
from dataclasses import replace

from movebench.datasets.rasters import RasterDataset
from movebench.layers.config import load_layers_config
from movebench.layers.registry import REGISTRY
from movebench.layers.selection import select_band_ids, selection_tokens, subset_plan


class LayerPlanSubsetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = REGISTRY.resolve(
            load_layers_config("configs/layers/all_ae_7d_7d.yaml")
        )

    def _subset(self, layer):
        band_ids = [
            channel.band_id
            for channel in self.plan.channels
            if channel.layer == layer
        ]
        return subset_plan(self.plan, band_ids)[1]

    @staticmethod
    def _reference_layer(plan):
        dataset = RasterDataset.__new__(RasterDataset)
        dataset.plan = plan
        dataset.registry = REGISTRY
        return dataset._select_reference_layer()

    def test_alphaearth_subset_drops_unrelated_metadata(self):
        subset = self._subset("alphaearth_embeddings")

        self.assertEqual(subset.layers_in_order, ["alphaearth_embeddings"])
        self.assertEqual(len(subset.channels), 64)
        self.assertEqual(subset.chip_groups, {})
        self.assertEqual(subset.derived_dependencies, {})
        self.assertEqual(subset.rasters_hash, self.plan.rasters_hash)
        self.assertIs(subset.step, self.plan.step)
        self.assertEqual(self._reference_layer(subset), "alphaearth_embeddings")

    def test_reference_layer_ignores_unreachable_metadata(self):
        subset = self._subset("alphaearth_embeddings")
        stale = replace(
            subset,
            chip_groups=self.plan.chip_groups,
            derived_dependencies=self.plan.derived_dependencies,
        )

        self.assertEqual(self._reference_layer(stale), "alphaearth_embeddings")

    def test_subset_preserves_transitive_dependencies_and_group_layout(self):
        subset = self._subset("orographic_uplift_hourly")

        self.assertEqual(subset.layers_in_order, ["orographic_uplift_hourly"])
        self.assertEqual(
            set(subset.derived_dependencies),
            {"orographic_uplift_hourly", "slope", "aspect"},
        )
        self.assertEqual(subset.chip_groups, {"era5": self.plan.chip_groups["era5"]})
        self.assertEqual(
            subset.chip_groups["era5"]["layers"],
            ["era5_land_hourly", "era5_hourly", "era5_land_daily"],
        )

    def test_aliases_resolve_to_canonical_band_ids(self):
        for alias in ("ndvi", "ndsi", "ndwi", "evi", "bai", "lst"):
            with self.subTest(alias=alias):
                canonical = f"landsat_{alias}"
                expected = [ch.band_id for ch in self.plan.channels if ch.layer == canonical]
                self.assertTrue(expected)
                self.assertEqual(select_band_ids(self.plan, alias), expected)
                self.assertEqual(select_band_ids(self.plan, canonical), expected)

    def test_strings_lists_and_commas_form_a_union_in_plan_order(self):
        expected = ["landsat_ndvi.NDVI", "dem.elevation"]
        for layers in ("dem, ndvi, landsat_ndvi", ["dem", "ndvi, landsat_ndvi"],
                       ["lite", "dem", "ndvi"], "lite"):
            with self.subTest(layers=layers):
                self.assertEqual(select_band_ids(self.plan, layers), expected)
        self.assertEqual(selection_tokens([" dem,ndvi ", "dem", "", "ndvi"]), ["dem", "ndvi"])

    def test_empty_and_all_selections(self):
        for layers in (None, [], "", [" , "]):
            self.assertEqual(select_band_ids(self.plan, layers), [])
        for layers in ("all", ["all"], ["all,ndvi", "lite"]):
            self.assertEqual(select_band_ids(self.plan, layers), self.plan.band_ids_in_order())

    def test_lite_uses_the_callers_marine_flag(self):
        marine_plan = REGISTRY.resolve(load_layers_config("configs/layers/all_ae_plus_marine_7d_7d.yaml"))
        for layers in ("lite", ["lite"]):
            self.assertEqual(select_band_ids(marine_plan, layers, marine=True),
                             ["bathymetry.deptho", "chlorophyll_30d.chlor_a_mean"])
            self.assertEqual(select_band_ids(marine_plan, layers),
                             ["landsat_ndvi.NDVI", "dem.elevation"])

    def test_missing_layers_and_preset_bands_are_errors(self):
        for layers in ("unknown", "bathymetry", ["all", "unknown"]):
            with self.subTest(layers=layers), self.assertRaisesRegex(ValueError, "Unknown layer"):
                select_band_ids(self.plan, layers)
        for plan, marine in ((self.plan, True), (self._subset("dem"), False)):
            with self.assertRaisesRegex(ValueError, "absent from plan"):
                select_band_ids(plan, "lite", marine=marine)
        with self.assertRaisesRegex(ValueError, "zero bands"):
            select_band_ids(self._subset("dem"), "alphaearth_only")

    def test_subsetting_deduplicates_and_preserves_original_order_and_identity(self):
        bands = ["dem.elevation", "landsat_ndvi.NDVI", "dem.elevation"]
        indices, subset = subset_plan(self.plan, bands)
        expected = ["landsat_ndvi.NDVI", "dem.elevation"]
        self.assertEqual(subset.band_ids_in_order(), expected)
        self.assertEqual(indices, [self.plan.band_index(band) for band in expected])
        self.assertEqual(subset.rasters_hash, self.plan.rasters_hash)
        self.assertIs(subset.step, self.plan.step)
        indices, unchanged = subset_plan(self.plan, list(reversed(self.plan.band_ids_in_order())))
        self.assertIs(unchanged, self.plan)
        self.assertEqual(indices, list(range(self.plan.num_channels())))

    def test_empty_subset_drops_all_layer_metadata_but_keeps_store_identity(self):
        indices, subset = subset_plan(self.plan, [])
        self.assertEqual(indices, [])
        self.assertEqual(subset.channels, [])
        self.assertEqual(subset.layers_in_order, [])
        self.assertEqual(subset.chip_groups, {})
        self.assertEqual(subset.derived_dependencies, {})
        self.assertEqual(subset.rasters_hash, self.plan.rasters_hash)
        self.assertIs(subset.step, self.plan.step)

    def test_subsetting_requires_canonical_band_ids(self):
        for band in ("all", "ndvi", "landsat_ndvi", "dem.unknown"):
            with self.subTest(band=band), self.assertRaisesRegex(ValueError, "Unknown band_id"):
                subset_plan(self.plan, [band])
