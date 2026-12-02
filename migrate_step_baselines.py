"""One-time release 1.0.0 NoMove/CRW run-key migration; no prediction conversion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from movebench import evaluation, paths
from movebench.bench import artifacts, config, planning, run, run_state
from movebench.geometry import grid_pixel_size_m
from movebench.trajectories import read_prepared_steps


METHODS = {"baseline_nomove", "baseline_randomwalk"}


def _identity(payload):
    return config.stable_payload({
        key: value for key, value in planning._canonical_run_payload(payload).items()
        if key not in {"artifact_requirement", "evaluation_split_keys", "early_stop_split_key"}
    })


def _file_state(directory):
    return {
        str(path.relative_to(directory)): [stat.st_ino, stat.st_size, stat.st_mtime_ns]
        for path in sorted(directory.rglob("*")) if path.is_file()
        for stat in [path.stat()]
    }


def prepare_migration(runs_dir: Path, planned_runs: list[dict]) -> dict:
    destinations = {_identity(payload): payload for payload in planned_runs
                    if payload["method"] in METHODS and payload.get("release") == "1.0.0"}
    entries, skipped, used = [], [], set()
    prepared_key, prepared = None, None
    sources = sorted(
        path for method in METHODS
        for path in runs_dir.glob(f"*__method={method}__*/resolved_run.json")
    )
    for resolved in sources:
        source = resolved.parent
        old = json.loads(resolved.read_text())
        if (old.get("release") != "1.0.0" or old["method"] not in METHODS
                or old.get("artifact_requirement") != "points"):
            continue
        summary = run_state.load_training_summary(source)
        if (source / "active_run.json").exists() or summary.get("status") != "completed":
            skipped.append(source.name)
            continue
        new = destinations.get(_identity(old))
        if new is None or new["artifact_requirement"] != "steps":
            raise ValueError(f"No equivalent steps-only plan for {source.name}")
        key = new["run_key"]
        if (runs_dir / key).exists() or key in used:
            raise ValueError(f"Destination collision: {key}")
        if planning._run_key(old) != source.name or planning._run_key(new) != key:
            raise ValueError(f"Run key does not match payload: {source.name}")
        if not set(old["evaluation_split_keys"]).issubset(new["evaluation_split_keys"]):
            raise ValueError(f"Evaluation splits were removed: {source.name}")
        error = run_state.completion_error(source, old, summary)
        if error:
            raise ValueError(f"{source.name}: {error}")

        study_dir = paths.study_dir(old["study_id"], release="1.0.0", root=old["data_root"])
        preparation_key = (str(study_dir), old["timescale"])
        if preparation_key != prepared_key:
            rows, support, record = read_prepared_steps(study_dir, timescale=old["timescale"])
            with (study_dir / record["examples"]).open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if checksum != record["examples_sha256"]:
                raise ValueError(f"Changed saved steps: {study_dir}/{record['examples']}")
            prepared_key, prepared = preparation_key, (rows, support, record)
        rows, support, record = prepared
        # The release fingerprint covers saved steps, support, sampler, and configuration.
        if not old.get("input_hash") or old["input_hash"] != record["input_hash"]:
            raise ValueError(f"Changed release inputs: {source.name}")
        settings = config.resolve_timescale(
            old["timescale"], study_id=old["study_id"], release="1.0.0", data_root=old["data_root"],
        )
        pixel_size = grid_pixel_size_m(output_hw=settings["output_hw"], buffer_m=support.max_step_length_m)
        rounding = []
        for split in old["evaluation_split_keys"]:
            prediction = torch.load(source / "predictions" / f"{split}.pt", weights_only=True, mmap=True)
            split_rows = rows.loc[rows["set"] == split]
            expected_ids = split_rows["point_id_start"].to_numpy()
            if not np.array_equal(np.sort(prediction["point_id_start"].numpy()), np.sort(expected_ids)):
                raise ValueError(f"Changed selected steps: {source.name}/{split}")
            metrics = json.loads((source / "final_metrics" / split / "summary.json").read_text())
            if metrics["n_steps_total"] != len(expected_ids):
                raise ValueError(f"Changed scored population: {source.name}/{split}")
            numeric = {
                "support_buffer_m": (metrics["support_buffer_m"], support.max_step_length_m),
                "support_pixel_size_m": (metrics["support_pixel_size_m"], pixel_size),
            }
            if old["method"] == "baseline_randomwalk":
                if tuple(prediction["scores"].shape) != (len(expected_ids), *settings["output_hw"]):
                    raise ValueError(f"Changed prediction grid: {source.name}/{split}")
                numeric["prediction_pixel_size_m"] = prediction["pixel_size_m"], pixel_size
            for field, (saved, current) in numeric.items():
                # Preserve the fitted-value tolerance used by migrate_bench_results.py.
                if not np.isclose(saved, current, rtol=1e-10, atol=1e-12):
                    raise ValueError(f"Changed scoring support: {source.name}/{split}/{field}")
                if saved != current:
                    rounding.append({"split": split, "field": field, "saved": saved, "current": current})
            if any(item["split"] == split for item in rounding):
                support_rows = evaluation._support_rows(
                    split_rows, output_hw=settings["output_hw"], buffer_m=support.max_step_length_m,
                )
                scored_ids = [row["point_id_start"] for row in support_rows if row["in_support"]]
                saved_ids = pd.read_csv(source / "final_metrics" / split / "energy_by_step.csv.gz")["point_id_start"]
                if not np.array_equal(np.sort(scored_ids), np.sort(saved_ids)):
                    raise ValueError(f"Changed support exclusions: {source.name}/{split}")
        used.add(key)
        entries.append({
            "source": source.name, "destination": key, "run": new,
            "additional_splits": [split for split in new["evaluation_split_keys"]
                                  if split not in old["evaluation_split_keys"]],
            "existing_rounding": rounding,
            "files": _file_state(source),
            "original_json": {str(path.relative_to(source)): path.read_text()
                              for path in source.rglob("*.json")},
        })
    return {"runs_dir": str(runs_dir.resolve()), "runs": entries, "skipped": skipped}


def apply_migration(mapping_path: Path) -> None:
    mapping = json.loads(mapping_path.read_text())
    root = Path(mapping["runs_dir"])
    # Check the entire mapping before moving any directory.
    for entry in mapping["runs"]:
        source, destination = root / entry["source"], root / entry["destination"]
        if destination.exists():
            raise ValueError(f"Destination collision: {destination}")
        if (source / "active_run.json").exists() or _file_state(source) != entry["files"]:
            raise ValueError(f"Source changed after preparation: {source}")
    for entry in mapping["runs"]:
        source, destination = root / entry["source"], root / entry["destination"]
        payload = entry["run"]
        if entry["additional_splits"]:
            resolved = artifacts._resolve_artifacts_for_run(payload)
            if resolved["status"] != "resolved":
                raise ValueError(resolved["reason"])
            splits = resolved["splits"]
            with run_state.active_run(source):
                method = run._load_implementation(payload["implementation"])(
                    model_config=payload["method_model"], hparams=payload["method_hparams"], seed=payload["seed"],
                ).fit(splits["train"], None, work_dir=source)
                for split in entry["additional_splits"]:
                    run._predict_and_score(method, splits[split], run_payload=payload, run_dir=source)
        error = run_state.completion_error(source, payload, run_state.load_training_summary(source))
        if error:
            raise ValueError(error)
        source.rename(destination)
        for path in destination.rglob("*.json"):
            original = path.read_text()
            updated = original.replace(entry["source"], entry["destination"])
            if updated != original:
                path.write_text(updated)
        run._write_json(destination / "resolved_run.json", payload)
        summary = run_state.load_training_summary(destination)
        if summary.get("early_stop_split_key") != payload["early_stop_split_key"]:
            summary["early_stop_split_key"] = payload["early_stop_split_key"]
            run_state.write_training_summary(destination, summary, status="completed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args()
    if args.apply:
        apply_migration(args.mapping)
    else:
        experiment = planning.load_experiment("experiments/main_results.py", data_selection={
            "release": "1.0.0", "data_root": args.data_root,
        })
        experiment["methods"] = sorted(METHODS)
        mapping = prepare_migration(run_state.run_dir("unused").parent, planning.expand_experiment(experiment))
        args.mapping.parent.mkdir(parents=True, exist_ok=True)
        with args.mapping.open("x") as stream:
            json.dump(mapping, stream, indent=2, sort_keys=True)
        print(f"Prepared {len(mapping['runs'])} migrations; skipped {len(mapping['skipped'])} runs.")


if __name__ == "__main__":
    main()
