"""Layer selection and subsetting of resolved plans."""

from __future__ import annotations

from dataclasses import replace

from movebench.layers.plan import LayerPlan

COVARIATE_SETS: dict[str, dict[str, object]] = {
    "all": {
        "key": "all",
        "selection": "all",
    },
    "all_environmental": {
        "key": "all_environmental",
        "selection": "exclude_layers",
        "exclude_layers": ["alphaearth_embeddings"],
    },
    "alphaearth_only": {
        "key": "alphaearth_only",
        "selection": "include_layers",
        "include_layers": ["alphaearth_embeddings"],
    },
    "alphaearth_and_marine": {
        "key": "alphaearth_and_marine",
        "selection": "mixed",
        "include_layers": [
            "alphaearth_embeddings",
            "bathymetry",
            "dist_shore",
            "sst_30d",
            "chlorophyll_30d",
            "hycom_surface_current",
        ],
    },
    "lite": {
        "key": "lite",
        "selection": "study_specific_band_ids",
        "default_band_ids": ["landsat_ndvi.NDVI", "dem.elevation"],
        "marine_band_ids": ["bathymetry.deptho", "chlorophyll_30d.chlor_a_mean"],
    },
}

LAYER_ALIASES = {
    "ndvi": "landsat_ndvi",
    "ndsi": "landsat_ndsi",
    "ndwi": "landsat_ndwi",
    "evi": "landsat_evi",
    "bai": "landsat_bai",
    "lst": "landsat_lst",
}


def selection_tokens(selection: str | list[str] | None) -> list[str]:
    if selection is None:
        return []
    values = [selection] if isinstance(selection, str) else list(selection)
    out: list[str] = []
    for value in values:
        for part in str(value).split(","):
            text = part.strip()
            if text:
                out.append(text)
    return list(dict.fromkeys(out))


def select_band_ids(
    plan: LayerPlan, layers: str | list[str] | None, *, marine: bool = False
) -> list[str]:
    """Resolve aliases, layer names and presets to canonical IDs in plan order.

    None and empty selections request no channels. Availability comes from the
    configured plan, independent of which layers have been downloaded.
    """
    all_band_ids = plan.band_ids_in_order()
    present_layers = {channel.layer for channel in plan.channels}
    selected: set[str] = set()
    for token in selection_tokens(layers):
        name = LAYER_ALIASES.get(token, token)
        preset = COVARIATE_SETS.get(name)
        if preset is None:
            if name not in present_layers:
                raise ValueError(
                    f"Unknown layer {token!r} in plan. Available: {sorted(present_layers)}"
                )
            bands = [ch.band_id for ch in plan.channels if ch.layer == name]
        else:
            selection = preset["selection"]
            if selection == "all":
                bands = all_band_ids
            elif selection == "exclude_layers":
                bands = [
                    ch.band_id for ch in plan.channels
                    if ch.layer not in preset["exclude_layers"]
                ]
            elif selection in {"include_layers", "mixed"}:
                # Shared presets include marine layers absent from land plans.
                bands = [
                    ch.band_id for ch in plan.channels
                    if ch.layer in preset["include_layers"]
                    or ch.band_id in preset.get("include_band_ids", [])
                ]
            elif selection == "study_specific_band_ids":
                bands = preset["marine_band_ids" if marine else "default_band_ids"]
                missing = sorted(set(bands) - set(all_band_ids))
                if missing:
                    raise ValueError(f"Preset {name!r} requires bands absent from plan: {missing}")
            else:
                raise ValueError(f"Unsupported covariate selection mode={selection!r} for {name!r}")
            if not bands:
                raise ValueError(f"Covariate set {name!r} resolved to zero bands")
        selected.update(bands)
    return [band_id for band_id in all_band_ids if band_id in selected]


def subset_plan(plan: LayerPlan, band_ids: list[str]) -> tuple[list[int], LayerPlan]:
    """Subset canonical output bands, retaining their storage layout and dependencies."""
    wanted = set(band_ids)
    present = plan.band_ids_in_order()
    missing = sorted(wanted - set(present))
    if missing:
        raise ValueError(f"Unknown band_id(s) in plan: {missing}")
    indices = [i for i, band_id in enumerate(present) if band_id in wanted]
    if len(indices) == plan.num_channels():
        return indices, plan

    channels = [plan.channels[i] for i in indices]
    layers_in_order = list(dict.fromkeys(channel.layer for channel in channels))
    required_layers = set(layers_in_order)
    dependencies = list(layers_in_order)
    for layer in dependencies:
        for parent in plan.derived_dependencies.get(layer, []):
            if parent not in required_layers:
                required_layers.add(parent)
                dependencies.append(parent)

    return indices, replace(
        plan,
        layers_in_order=layers_in_order,
        channels=channels,
        chip_groups={
            name: dict(group)
            for name, group in plan.chip_groups.items()
            if required_layers.intersection(group["layers"])
        },
        derived_dependencies={
            layer: list(parents)
            for layer, parents in plan.derived_dependencies.items()
            if layer in required_layers
        },
    )
