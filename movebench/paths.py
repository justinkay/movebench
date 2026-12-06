from __future__ import annotations

import os
from pathlib import Path

import yaml


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def data_root(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override)
    env = os.environ.get("MOVEBENCH_DATA_ROOT")
    if env:
        return Path(env)
    return Path(paths_config().get("data_root", "./data"))


def results_root(override: str | Path | None = None) -> Path:
    if override is None:
        override = (
            os.environ.get("MOVEBENCH_RESULTS_ROOT")
            or repo_root() / "results"
        )
    return Path(override).expanduser().resolve()


def studies_root(
    *, root: str | Path | None = None, release: str | None = None
) -> Path:
    directory = data_root(root)
    if release is not None:
        directory = directory / "releases" / release
    return directory / "studies"


def study_dir(
    study_id: str, *, root: str | Path | None = None, release: str | None = None
) -> Path:
    return studies_root(root=root, release=release) / study_id


def paths_config_path() -> Path:
    env = os.environ.get("MOVEBENCH_PATHS_CONFIG")
    if env:
        return Path(env)
    return repo_root() / "configs" / "paths.yaml"


def paths_config() -> dict[str, str]:
    p = paths_config_path()
    if not p.exists() and not os.environ.get("MOVEBENCH_PATHS_CONFIG"):
        return {}
    with open(p, "r") as f:
        data = yaml.safe_load(f) or {}

    cfg: dict[str, str] = {}
    for k, v in data.items():
        if not isinstance(k, str) or not isinstance(v, (str, Path)):
            raise ValueError(f"paths config values must be strings. Got {k!r}: {v!r}")
        cfg[k] = str(v)

    return cfg


def get_path(key: str) -> Path:
    cfg = paths_config()
    try:
        return Path(cfg[key])
    except KeyError as e:
        available = sorted(cfg.keys())
        raise KeyError(
            f"Unknown paths key: {key!r}. Available keys: {available}. File: {paths_config_path()}"
        ) from e
