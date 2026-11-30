from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import yaml

from movebench import paths
from movebench.features.config import load_sampler_config
from movebench.features.points import build_train_sampler, serialize_sampler_state
from movebench.geometry import LOCAL_GEOMETRY
from movebench.layers import REGISTRY
from movebench.layers.config import load_layers_config
from movebench.release import load_release
from movebench.study import normalize_split_keys, selection_tokens
from movebench.trajectories import (
    SET_COL,
    fit_train_step_support,
    load_trajectories_csv,
    select_step_starts_with_support,
    write_prepared_steps,
)


def stage_release(
    *,
    release: str,
    recipe: str | Path,
    input_dir: str | Path,
    data_root: str | Path | None = None,
    studies: list[str] | None = None,       # allow override e.g. for testing a small batch
    timescales: list[str] | None = None,    # ^^
) -> Path:
    recipe_path = Path(recipe)
    definition = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    studies = selection_tokens(studies) or list(definition["studies"])
    timescales = selection_tokens(timescales) or list(definition["timescales"])
    for label, selected in (("studies", studies), ("timescales", timescales)):
        unknown = sorted(set(selected) - set(definition[label]))
        if unknown:
            raise ValueError(f"Unknown {label} in recipe: {unknown}")

    output_dir = paths.data_root(data_root) / "releases" / release
    release_path = output_dir / "release.yaml"
    if release_path.exists():
        _, existing = load_release(release, data_root=data_root)
        if existing["status"] != "draft":
            raise ValueError(f"Cannot stage over final release {release!r}")
    output_dir.mkdir(parents=True, exist_ok=True)

    definition.update(release=release, status="draft", studies=studies)
    definition["named_sets"] = {
        name: [study for study in members if study in studies]
        for name, members in definition.get("named_sets", {}).items()
    }
    definition["timescales"] = {
        timescale: definition["timescales"][timescale] for timescale in timescales
    }
    definition["unsupported"] = {
        study: {
            interval: reason
            for interval, reason in intervals.items()
            if interval in timescales
        }
        for study, intervals in definition.get("unsupported", {}).items()
        if study in studies
    }
    definition["geometry"] = LOCAL_GEOMETRY
    definition["layer_definitions"] = {}
    splits = normalize_split_keys(definition["splits"])
    definition["splits"] = splits
    for source in definition.get("shared_sources", {}).values():
        source["path"] = str((recipe_path.parent / source["path"]).resolve())

    configs = {}
    for timescale, settings in definition["timescales"].items():
        for key, filename in (
            ("layers_config", f"layers-{timescale}.yaml"),
            ("marine_layers_config", f"marine-layers-{timescale}.yaml"),
        ):
            source = recipe_path.parent / settings[key]
            destination = output_dir / filename
            if source.resolve() != destination.resolve():
                shutil.copyfile(source, destination)
            settings[key] = filename
            cfg = load_layers_config(destination)
            configs[timescale, key] = cfg, REGISTRY.resolve(cfg)
    source = recipe_path.parent / definition["sampler_config"]
    destination = output_dir / "sampler.yaml"
    if source.resolve() != destination.resolve():
        shutil.copyfile(source, destination)
    definition["sampler_config"] = destination.name
    sampler_config = load_sampler_config(destination)

    marine = definition["named_sets"].get("marine", [])
    for study in studies:
        source_dir = Path(input_dir) / study
        study_dir = output_dir / "studies" / study
        study_dir.mkdir(parents=True, exist_ok=True)
        source = source_dir / "trajectories.csv"
        destination = study_dir / "trajectories.csv"
        if source.resolve() != destination.resolve():
            shutil.copyfile(source, destination)
        manifest = json.loads((source_dir / "manifest.json").read_text(encoding="utf-8"))
        manifest["preparation"] = {}
        manifest_path = study_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        observations = load_trajectories_csv(destination)

        for timescale in timescales:
            reason = definition["unsupported"].get(study, {}).get(timescale)
            if reason is not None:
                manifest["preparation"][timescale] = {
                    "status": "unsupported",
                    "reason": reason,
                }
                continue
            key = "marine_layers_config" if study in marine else "layers_config"
            cfg, plan = configs[timescale, key]
            support, train_steps = fit_train_step_support(observations, step_spec=cfg.step)
            steps = select_step_starts_with_support(
                observations[observations[SET_COL].isin(splits)].copy(),
                step_time_s=cfg.step.step_time_s,
                gap_q=cfg.step.gap_q,
                support=support,
            )
            sampler, state, sampler_hash = build_train_sampler(
                train_steps,
                sampler_config=sampler_config,
                step_spec=cfg.step,
                max_step_len_m_train=support.max_step_length_m,
            )
            record = write_prepared_steps(
                study_dir,
                timescale=timescale,
                steps=steps,
                support=support,
                step_spec=cfg.step,
                selected_splits=splits,
                sampler=serialize_sampler_state(sampler, state),
                sampler_hash=sampler_hash,
                rasters_hash=plan.rasters_hash,
            )
            layer_names = set(plan.layers_in_order)
            for parents in plan.derived_dependencies.values():
                layer_names.update(parents)
            layer_definitions = {
                name: asdict(REGISTRY.get(name)) for name in sorted(layer_names)
            }
            definition["layer_definitions"].update(layer_definitions)
            inputs = {
                "examples_sha256": record["examples_sha256"],
                "selected_splits": splits,
                "support": record["support"],
                "sampler": record["sampler"],
                "layers_config": asdict(cfg),
                "layer_definitions": layer_definitions,
                "shared_source_revisions": {
                    name: definition["shared_sources"][name]["revision"]
                    for name in layer_names
                    if REGISTRY.get(name).source == "local_tiff"
                },
                "geometry": LOCAL_GEOMETRY,
                "raster_revision": definition["raster_revision"],
                "point_revision": definition["point_revision"],
            }
            record["input_hash"] = hashlib.sha256(
                json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            manifest["preparation"][timescale] = record
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    release_path.write_text(
        yaml.safe_dump(definition, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release", required=True,
        help="Name to give the draft release, such as 1.0.0-dev1",
    )
    parser.add_argument(
        "--recipe", required=True, type=Path,
        help="YAML file listing the studies, prediction intervals, and settings to use",
    )
    parser.add_argument(
        "--input-dir", required=True, type=Path,
        help="Directory containing the existing study folders",
    )
    parser.add_argument(
        "--data-root", type=Path,
        help="Data directory in which to save releases/<release name>/",
    )
    parser.add_argument(
        "--studies", nargs="+",
        help="Study names to include. If omitted, include every study in the recipe.",
    )
    parser.add_argument(
        "--timescales", nargs="+",
        help=(
            "Prediction intervals to include, such as 1h or 12h. "
            "If omitted, include every interval in the recipe."
        ),
    )
    parser.add_argument(
        "--paths-config", type=Path,
        help="YAML file containing your data directory settings",
    )
    args = parser.parse_args(argv)
    if args.paths_config is not None:
        os.environ["MOVEBENCH_PATHS_CONFIG"] = str(args.paths_config)
    output_dir = stage_release(
        release=args.release,
        recipe=args.recipe,
        input_dir=args.input_dir,
        data_root=args.data_root,
        studies=args.studies,
        timescales=args.timescales,
    )
    print(f"Staged draft release at {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
