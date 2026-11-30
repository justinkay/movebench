"""Read the saved definition of a data release without accessing the network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from movebench import paths

# Set this only after a data release has been published.
LATEST_RELEASE: str | None = None
PACKAGED_RELEASES_DIR = Path(__file__).with_name("releases")


def load_release(
    version: str, *, data_root: str | Path | None = None
) -> tuple[Path, dict[str, Any]]:
    """Return the configuration directory and definition, preferring a local copy."""
    local = paths.data_root(data_root) / "releases" / version / "release.yaml"
    packaged = PACKAGED_RELEASES_DIR / version / "release.yaml"
    definition_path = local if local.exists() else packaged
    if not definition_path.exists():
        raise FileNotFoundError(
            f"Data release {version!r} was not found at {local} or {packaged}"
        )
    definition = yaml.safe_load(definition_path.read_text(encoding="utf-8"))
    if definition["release"] != version:
        raise ValueError(
            f"Requested release {version!r}, but {definition_path} describes "
            f"{definition['release']!r}"
        )
    return definition_path.parent, definition
