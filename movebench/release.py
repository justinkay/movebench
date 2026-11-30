from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from movebench import paths
from movebench.layers.registry import REGISTRY, LayerRegistry, LayerSpec

# Set this only after a data release has been published.
LATEST_RELEASE: str | None = None


def release_layer_registry(definition: dict[str, Any] | None) -> LayerRegistry:
    if definition is None or definition["status"] == "draft":
        return REGISTRY
    return LayerRegistry({
        name: LayerSpec(**spec) for name, spec in definition["layer_definitions"].items()
    })


def load_release(
    version: str, *, data_root: str | Path | None = None
) -> tuple[Path, dict[str, Any]]:
    """Read the release definition from the selected data directory."""
    definition_path = paths.data_root(data_root) / "releases" / version / "release.yaml"
    definition = yaml.safe_load(definition_path.read_text(encoding="utf-8"))
    if definition["release"] != version:
        raise ValueError(
            f"Requested release {version!r}, but {definition_path} describes "
            f"{definition['release']!r}"
        )
    return definition_path.parent, definition
