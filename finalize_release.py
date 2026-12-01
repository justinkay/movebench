from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import yaml

from movebench.features.manifest import read_manifest
from movebench.features.normalization import movement_stats_from_reader
from movebench.features.points import (
    PointStoreReader,
    point_store_dir,
    point_store_train_stats_path,
)
from movebench.release import load_release


def _write_file_list(path: Path, files: dict[str, tuple[str, str]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "archive", "member"])
        writer.writerows((name, *files[name]) for name in sorted(files))


def finalize_release(
    *,
    draft_version: str,
    final_version: str,
    artifacts_dir: str | Path,
    raster_archives_manifest: str | Path,
    output_dir: str | Path,
    data_root: str | Path | None = None,
) -> Path:
    draft_dir, definition = load_release(draft_version, data_root=data_root)
    if definition["status"] != "draft":
        raise ValueError("Choose a draft release to finalize.")
    archives_path = Path(raster_archives_manifest)
    with archives_path.open(encoding="utf-8", newline="") as handle:
        archives = {row["study_id"]: row for row in csv.DictReader(handle)}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True)
    (output_dir / "files").mkdir()
    (output_dir / "points").mkdir()
    definition.update(release=final_version, status="final")
    shared_sources = {
        name: draft_dir / source["path"]
        for name, source in definition.get("shared_sources", {}).items()
    }
    for name, source in definition.get("shared_sources", {}).items():
        source["path"] = f"shared/{name}"

    configs = {definition["sampler_config"]}
    for settings in definition["timescales"].values():
        configs.update((settings["layers_config"], settings["marine_layers_config"]))
    for filename in sorted(configs):
        shutil.copyfile(draft_dir / filename, output_dir / filename)
    (output_dir / "release.yaml").write_text(
        yaml.safe_dump(definition, sort_keys=False), encoding="utf-8"
    )

    with zipfile.ZipFile(output_dir / "trajectories.zip", "w", zipfile.ZIP_STORED) as trajectories:
        for filename in sorted(configs | {"release.yaml"}):
            trajectories.write(output_dir / filename, filename)
        for study in definition["studies"]:
            study_dir = draft_dir / "studies" / study
            artifact_dir = Path(artifacts_dir) / study
            manifest = json.loads((study_dir / "manifest.json").read_text(encoding="utf-8"))
            preparation = {
                interval: manifest["preparation"][interval]
                for interval in definition["timescales"]
            }
            manifest["preparation"] = preparation
            files = {}
            for filename in ["trajectories.csv"] + [
                record["examples"] for record in preparation.values()
                if record["status"] == "available"
            ]:
                member = f"studies/{study}/{filename}"
                trajectories.write(study_dir / filename, member)
                files[filename] = (f"{final_version}/trajectories.zip", member)
            member = f"studies/{study}/manifest.json"
            trajectories.writestr(member, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            files["manifest.json"] = (f"{final_version}/trajectories.zip", member)

            points_archive = f"points/{study}.zip"
            with zipfile.ZipFile(output_dir / points_archive, "w", zipfile.ZIP_STORED) as points:
                for record in preparation.values():
                    if record["status"] != "available":
                        continue
                    for split in definition["splits"]:
                        if not record["split_counts"].get(split, 0):
                            continue
                        store_dir = point_store_dir(
                            study_dir=artifact_dir,
                            split=split,
                            rasters_hash=record["rasters_hash"],
                            sampler_hash=record["sampler_hash"],
                        )
                        metadata_path = store_dir / "manifest.json"
                        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                        metadata["input_hash"] = record["input_hash"]
                        relative = metadata_path.relative_to(artifact_dir).as_posix()
                        member = f"{study}/{relative}"
                        points.writestr(
                            member, json.dumps(metadata, indent=2, sort_keys=True) + "\n"
                        )
                        files[relative] = (f"{final_version}/{points_archive}", member)
                        payloads = [metadata["shared"]["path"]]
                        for layer in metadata["layers"].values():
                            payloads.extend((layer["env_path"], layer["valid_path"]))
                        for filename in payloads:
                            path = store_dir / filename
                            relative = path.relative_to(artifact_dir).as_posix()
                            member = f"{study}/{relative}"
                            points.write(path, member)
                            files[relative] = (f"{final_version}/{points_archive}", member)

                    stats_path = point_store_train_stats_path(
                        study_dir=artifact_dir,
                        rasters_hash=record["rasters_hash"],
                        sampler_hash=record["sampler_hash"],
                    )
                    stats = json.loads(stats_path.read_text(encoding="utf-8"))
                    with PointStoreReader(
                        store_dir=stats_path.parent,
                        manifest=read_manifest(stats_path.parent / "manifest.json"),
                    ) as reader:
                        stats["movement_stats"] = movement_stats_from_reader(reader)
                    stats["input_hash"] = record["input_hash"]
                    relative = stats_path.relative_to(artifact_dir).as_posix()
                    member = f"{study}/{relative}"
                    points.writestr(member, json.dumps(stats, indent=2, sort_keys=True) + "\n")
                    files[relative] = (f"{final_version}/{points_archive}", member)

            hashes = {
                record["rasters_hash"] for record in preparation.values()
                if record["status"] == "available"
            }
            if hashes:
                archive = archives[study]
                with zipfile.ZipFile(archives_path.parent / archive["file_name"]) as rasters:
                    for info in rasters.infolist():
                        path = PurePosixPath(info.filename)
                        parts = path.parts
                        if info.is_dir() or len(parts) < 4 or parts[1] != "rasters":
                            continue
                        if parts[2] not in hashes:
                            continue
                        relative = PurePosixPath(*parts[1:])
                        include = (
                            len(parts) == 4 and parts[3] == "chips_meta.json"
                        ) or (
                            len(parts) == 6 and parts[3] in {"chips", "tiles"}
                            and path.suffix == ".tif"
                        ) or (
                            len(parts) == 6 and parts[3] == "tiles"
                            and path.match("index*.json")
                        )
                        if include:
                            files[relative.as_posix()] = (archive["content_url"], info.filename)
            _write_file_list(output_dir / "files" / f"{study}.csv.gz", files)

    shared_files = {}
    with zipfile.ZipFile(output_dir / "shared.zip", "w", zipfile.ZIP_STORED) as shared:
        for name, spec in definition["layer_definitions"].items():
            if spec["source"] != "local_tiff":
                continue
            pattern = spec["path_pattern"]
            if "{band_num}" in pattern:
                variants = [{"band_num": band} for band in range(1, len(spec["bands"]) + 1)]
            elif "{year}" in pattern:
                first, last = spec["year_bounds"]
                variants = [{"year": year} for year in range(first, last + 1)]
            else:
                variants = [{}]
            for values in variants:
                source = Path(pattern.format(**shared_sources, **values))
                member = pattern.format(**{name: name}, **values)
                shared.write(source, member)
                shared_files[member] = (f"{final_version}/shared.zip", member)
    _write_file_list(output_dir / "files" / "shared.csv.gz", shared_files)
    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft-version", required=True, help="Version of the existing draft to package")
    parser.add_argument("--final-version", required=True, help="Version assigned to the finished release")
    parser.add_argument("--data-root", type=Path, help="Data directory containing the draft")
    parser.add_argument(
        "--artifacts-dir", required=True, type=Path,
        help="Directory containing the studies with existing point data",
    )
    parser.add_argument(
        "--raster-archives-manifest", required=True, type=Path,
        help="CSV listing the original raster ZIP filenames and published addresses",
    )
    parser.add_argument(
        "--output-dir", required=True, type=Path,
        help="New directory for the release files; it must not already exist",
    )
    args = parser.parse_args(argv)
    output_dir = finalize_release(
        draft_version=args.draft_version,
        final_version=args.final_version,
        data_root=args.data_root,
        artifacts_dir=args.artifacts_dir,
        raster_archives_manifest=args.raster_archives_manifest,
        output_dir=args.output_dir,
    )
    print(f"Packaged release at {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
