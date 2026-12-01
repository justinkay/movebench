"""One-time conversion of existing benchmark results to data release 1.0.0."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from movebench import paths
from movebench.bench import artifacts, config, planning, run_state
from movebench.features.config import load_sampler_config
from movebench.features.points import point_store_dir
from movebench.layers.config import load_layers_config
from movebench.release import load_release
from movebench.training import read_checkpoint
from movebench.trajectories import INDIVIDUAL_COL, read_prepared_steps


METHODS = {
    "baseline_nomove": ("baseline_nomove", "baselines:run_nomove"),
    "baseline_constvel": ("baseline_constvel", "baselines:run_constvel"),
    "baseline_randomwalk": ("baseline_randomwalk", "baselines:run_randomwalk"),
    "issf_linear": ("issf_linear", "issf:run_linear"),
    "issf_mlp": ("issf_mlp", "issf:run_mlp"),
    "deepssf": ("deepssf", "deepssf:run"),
    "moveformer": ("moveformer_perstudy", "moveformer:run"),
    "moveformer-full-trainonly": ("moveformer_full_trainonly", "moveformer:train_full"),
    "moveformer-full": ("moveformer_full_predictonly", "moveformer:score_full"),
}


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source_files(directory):
    files = {
        name: _sha256(directory / name)
        for name in ("resolved_run.json", "training_summary.json")
    }
    checkpoint = directory / "checkpoint_best.pt"
    if checkpoint.exists():
        stat = checkpoint.stat()
        files[checkpoint.name] = [stat.st_size, stat.st_mtime_ns]
    return files


def _study_updates(old, data_root):
    study, interval = old["study_id"], old["timescale"]
    selected = {"release": "1.0.0", "data_root": str(data_root)}
    current = config.resolve_timescale(interval, study_id=study, **selected)
    record = current["preparation"]
    unsupported = record["status"] == "unsupported" and old.get("shared_zero_train_steps")
    if record["status"] != "available" and not unsupported:
        raise ValueError(f"{study}/{interval}: no release preparation record")
    for key in ("step_time_s", "rasters_hash", "sampler_hash", "geometry"):
        if old[key] != current[key]:
            raise ValueError(f"{study}/{interval}: changed {key}")
    previous_layers = load_layers_config(config._repo_relative_path(old["layers_config"]))
    saved_layers = load_layers_config(current["layers_config"])
    if old.get("artifact_requirement") == "deepssf_gpu":
        layers_match = previous_layers.raster_params == saved_layers.raster_params
    else:
        layers_match = previous_layers == saved_layers
    if not layers_match or load_sampler_config(
        config._repo_relative_path(old["sampler_config"])
    ) != current["sampler"]:
        raise ValueError(f"{study}/{interval}: changed configuration contents")
    bands = config.resolve_covariate_band_ids(
        interval, old["covariate_set"], study_id=study, **selected
    )
    if old["band_ids"] != bands:
        raise ValueError(f"{study}/{interval}: changed input bands")

    source = data_root / "studies" / study
    target = paths.study_dir(study, root=data_root, release="1.0.0")
    if _sha256(source / "trajectories.csv") != _sha256(target / "trajectories.csv"):
        raise ValueError(f"{study}: changed observations")
    updates = {
        **selected, "input_hash": record.get("input_hash"),
        "layers_config": current["layers_config"], "sampler_config": current["sampler_config"],
        "early_stop_split_key": "", "evaluation_split_keys": [],
    }
    if unsupported:
        return updates
    steps, _, record = read_prepared_steps(target, timescale=interval)
    if _sha256(target / record["examples"]) != record["examples_sha256"]:
        raise ValueError(f"{study}/{interval}: saved steps differ from their release record")
    if steps.loc[steps["set"] == "train"].empty != bool(old.get("shared_zero_train_steps")):
        raise ValueError(f"{study}/{interval}: changed availability of training examples")
    available = []
    for split in record["selected_splits"]:
        expected = steps.loc[steps["set"] == split]
        if expected.empty:
            continue
        store = point_store_dir(
            study_dir=source, split=split, rasters_hash=old["rasters_hash"],
            sampler_hash=old["sampler_hash"],
        )
        manifest = run_state._load_json(store / "manifest.json")
        shared = np.load(store / manifest["shared"]["path"], mmap_mode="r")
        for stored, saved in (
            ("point_id_start", "point_id_start"), ("point_id_end", "point_id_end"),
            ("individual_id", INDIVIDUAL_COL),
        ):
            if not np.array_equal(shared[stored], expected[saved].to_numpy()):
                raise ValueError(f"{study}/{interval}/{split}: changed {saved} records")
        for key, value in manifest["sampler"].items():
            saved = record["sampler"].get(key)
            if key in {"gamma", "vonmises"} and value["used"] and saved["used"]:
                matches = np.allclose(value["params"], saved["params"], rtol=1e-10, atol=1e-12)
            elif key == "max_step_len_m_train":
                matches = np.isclose(value, saved, rtol=1e-10, atol=1e-12)
            else:
                matches = value == saved
            if not matches:
                raise ValueError(f"{study}/{interval}/{split}: changed fitted sampler")
        if split != "train":
            available.append(split)
    ordered = [split for split in artifacts.PREFERRED_EARLY_STOP_SPLITS if split in available]
    ordered += [split for split in available if split not in ordered]
    return {
        **updates, "input_hash": record["input_hash"],
        "early_stop_split_key": artifacts._preferred_split(ordered) or "",
        "evaluation_split_keys": ordered,
    }


def _converted_run(old, study_updates, trainers):
    method = METHODS[old["method"]][0]
    run = {key: value for key, value in old.items() if key != "executor"}
    run.update(method=method, implementation=config.METHODS[method]["implementation"])
    if old.get("shared_training_run"):
        base = {key: value for key, value in run.items() if not key.startswith("shared_")}
        studies = {item["study_id"]: item for item in old["shared_studies"]}
        zero = {item["study_id"]: item["reason"] for item in old.get("shared_zero_step_studies", [])}
        candidates = []
        for study in old["shared_study_ids"]:
            if study in zero:
                previous = config.resolve_timescale(old["timescale"], study_id=study)
                candidate = {**base, "study_id": study, **{
                    key: previous[key] for key in (
                        "layers_config", "sampler_config", "rasters_hash", "sampler_hash"
                    )
                }}
                candidate.pop("early_stop_split_key")
                candidate.pop("evaluation_split_keys")
                candidate.update(shared_zero_train_steps=True, shared_zero_train_steps_reason=zero[study])
            else:
                candidate = {**base, **studies[study]}
            candidate.update(study_updates(candidate))
            candidates.append(candidate)
        collapsed = planning._collapse_shared_runs(candidates)
        if len(collapsed) != 1:
            raise ValueError("The shared training studies no longer form one training run")
        return collapsed[0]

    run.update(study_updates(run))
    dependency = old.get("shared_checkpoint_run_key")
    if dependency:
        trainer = trainers.get(dependency)
        if trainer is None or trainer["status"] != "ready":
            raise ValueError(f"Shared training run is not ready for migration: {dependency}")
        if old["shared_training_signature"] != trainer["old_training_signature"]:
            raise ValueError("Shared training signature disagrees with the saved training run")
        new_trainer = trainer["run"]
        if old["shared_training_study_ids"] != new_trainer["shared_study_ids"]:
            raise ValueError("Prediction record lists different shared training studies")
        if planning._shared_group_signature(run) != new_trainer["shared_group_signature"]:
            raise ValueError("Prediction settings disagree with the shared training run")
        run.update(
            shared_checkpoint_run_key=new_trainer["run_key"],
            shared_training_signature=new_trainer["shared_training_signature"],
            shared_training_study_ids=new_trainer["shared_study_ids"],
        )
    run["run_key"] = planning._run_key(run)
    return run


def prepare_migration(runs_dir, data_root):
    runs_dir, data_root = Path(runs_dir).resolve(), Path(data_root).resolve()
    report = {"release": "1.0.0", "data_root": str(data_root), "runs_dir": str(runs_dir),
              "notes": [], "runs": []}
    definition_path = data_root / "releases/1.0.0/release.yaml"
    release_ready = definition_path.is_file()
    if release_ready:
        _, definition = load_release("1.0.0", data_root=data_root)
        release_ready = definition["status"] == "final"
    if not release_ready:
        report["notes"].append("Final 1.0.0 settings and saved steps are needed to calculate destination names.")
    cached_studies, trainers = {}, {}

    def study_updates(old):
        fields = {key: old[key] for key in planning._SHARED_STUDY_FIELDS
                  if key in old and key not in {"release", "data_root", "input_hash"}}
        fields["shared_zero_train_steps"] = bool(old.get("shared_zero_train_steps"))
        key = config.stable_payload(fields)
        if key not in cached_studies:
            try:
                cached_studies[key] = _study_updates(old, data_root)
            except (OSError, ValueError, KeyError) as exc:
                cached_studies[key] = exc
        updated = cached_studies[key]
        if isinstance(updated, Exception):
            raise updated
        for field in ("early_stop_split_key", "evaluation_split_keys"):
            if field in old and old[field] != updated[field]:
                raise ValueError(f"{old['study_id']}/{old['timescale']}: changed {field}")
        return updated

    directories = sorted(
        (path for path in runs_dir.iterdir() if path.is_dir()),
        key=lambda path: (not path.name.startswith("study=shared__"), path.name),
    )
    for directory in tqdm(directories, desc="Inspecting saved runs", mininterval=10):
        entry = {"source": directory.name, "destination": None, "status": "unmatched"}
        report["runs"].append(entry)
        try:
            old = run_state._load_json(directory / "resolved_run.json")
            entry.update(method=old["method"], study_id=old["study_id"], timescale=old["timescale"])
            if old.get("shared_training_run"):
                trainers[directory.name] = entry
                entry["old_training_signature"] = old["shared_training_signature"]
            if "shared_checkpoint_run_key" in old:
                entry["dependency"] = old["shared_checkpoint_run_key"]
            active_marker = directory / "active_run.json"
            if active_marker.exists():
                entry["active_run"] = run_state._load_json(active_marker)
            summary = run_state._load_json(directory / "training_summary.json")
            entry["saved_status"] = summary.get("status")
            if active_marker.exists():
                entry.update(
                    status="check_job",
                    reason="Run has an active-run marker; check the recorded job before migrating",
                )
                continue
            if summary.get("status") != "completed":
                entry.update(status="incomplete", reason="Saved run was not completed")
                continue
            error = run_state.completion_error(directory, old, {**summary, "fit_completed": True})
            method, executor = METHODS[old["method"]]
            if old["executor"] != f"movebench.bench.executors.{executor}":
                raise ValueError("Unrecognized old method implementation")
            checkpoint_exists = (directory / "checkpoint_best.pt").is_file()
            if config.METHODS[method].get("fit_reuse") == "checkpoint" and not checkpoint_exists:
                error = "missing checkpoint_best.pt"
            if checkpoint_exists:
                for field in ("best_step", "train_steps", "train_metrics", "eval_metrics"):
                    if field not in summary:
                        error = f"missing training summary field: {field}"
            if error:
                entry.update(status="incomplete", reason=error)
                continue
            entry["metrics"] = run_state._load_final_metrics(directory, old["evaluation_split_keys"])
            if set(entry["metrics"]) != set(old["evaluation_split_keys"]):
                entry.update(status="incomplete", reason="Unreadable evaluation summary")
                continue
            entry["source_files"] = _source_files(directory)
            if not release_ready:
                entry.update(status="pending_release", reason=report["notes"][0])
                continue
            new = _converted_run(old, study_updates, trainers)
            entry.update(status="ready", destination=new["run_key"], run=new)
        except (OSError, ValueError, KeyError) as exc:
            entry["reason"] = str(exc)

    destinations = Counter(item["destination"] for item in report["runs"] if item["destination"])
    for entry in report["runs"]:
        destination = entry["destination"]
        if destination and (destinations[destination] > 1 or (runs_dir / destination).exists()):
            entry.update(status="unmatched", reason="Destination already exists or has more than one source")
    by_source = {item["source"]: item for item in report["runs"]}
    for entry in report["runs"]:
        dependency = entry.get("dependency")
        if entry["status"] in {"ready", "pending_release"} and dependency:
            if dependency not in by_source or by_source[dependency]["status"] not in {"ready", "pending_release"}:
                entry.update(status="unmatched", reason=f"Missing or ineligible shared training run: {dependency}")
    report["counts"] = dict(Counter(item["status"] for item in report["runs"]))
    report["saved_status_counts"] = dict(Counter(
        item.get("saved_status", "missing or unreadable") for item in report["runs"]
    ))
    return report


def _updated_metadata(metadata, run):
    return {**metadata, **{
        key: run.get(key, metadata[key]) for key in (
            "method", "shared_checkpoint_run_key", "shared_training_signature",
            "shared_group_signature", "shared_study_ids", "shared_data_study_ids",
            "shared_zero_step_studies", "shared_training_study_ids",
        ) if key in metadata
    }}


def _convert_checkpoint(source, destination, summary, run):
    old = torch.load(source, map_location="cpu", weights_only=True)
    if old["meta"]["best_step"] != summary["best_step"]:
        raise ValueError(f"Checkpoint and training summary disagree on best_step: {source}")
    checkpoint = {
        "model_state": old["state_dict"],
        "model_metadata": _updated_metadata(old["meta"], run),
        "best_step": summary["best_step"], "completed_steps": summary["train_steps"],
        "train_metrics": summary["train_metrics"], "eval_metrics": summary["eval_metrics"],
        "schedule": summary.get("schedule", {}),
    }
    torch.save(checkpoint, destination)
    loaded = read_checkpoint({
        "checkpoint_path": destination, "training_run_key": run["run_key"],
        "training_signature": run.get("shared_training_signature"),
    })
    for key, value in old["state_dict"].items():
        torch.testing.assert_close(loaded["model_state"][key], value, rtol=0, atol=0, equal_nan=True)


def apply_migration(mapping_path):
    report = run_state._load_json(mapping_path)
    runs_dir = Path(report["runs_dir"])
    selected = [entry for entry in report["runs"] if entry["status"] == "ready"]
    if not selected:
        raise ValueError("The mapping has no runs ready to migrate")
    destinations = [entry["destination"] for entry in selected]
    if len(set(destinations)) != len(destinations):
        raise ValueError("More than one source has the same destination")
    for entry in selected:
        source = runs_dir / entry["source"]
        run = entry["run"]
        if any(Path(entry[key]).name != entry[key] for key in ("source", "destination")):
            raise ValueError("Run names must be directory names within the results directory")
        if (
            planning._run_key(run) != entry["destination"]
            or run["run_key"] != entry["destination"]
            or run["release"] != "1.0.0"
            or run["data_root"] != report["data_root"]
        ):
            raise ValueError(f"Destination disagrees with the reviewed settings: {source}")
        if (runs_dir / entry["destination"]).exists():
            raise FileExistsError(runs_dir / entry["destination"])
        if (source / "active_run.json").exists() or _source_files(source) != entry["source_files"]:
            raise ValueError(f"Run changed or has an active-run marker: {source}")
        if run.get("shared_checkpoint_run_key") and run["shared_checkpoint_run_key"] not in destinations:
            raise ValueError(f"Shared training run is missing from the selected mapping: {source}")
        error = run_state.completion_error(source, run, {"fit_completed": True})
        if error:
            raise ValueError(f"{source}: {error}")
    for entry in tqdm(selected, desc="Creating release result folders", mininterval=10):
        source, target = runs_dir / entry["source"], runs_dir / entry["destination"]
        target.mkdir()
        run = entry["run"]
        summary = run_state._load_json(source / "training_summary.json")
        updated = {**_updated_metadata(summary, run), "fit_completed": True}
        run_state._write_json(target / "resolved_run.json", run)
        if "checkpoint_best.pt" in entry["source_files"]:
            _convert_checkpoint(source / "checkpoint_best.pt", target / "checkpoint_best.pt", summary, run)
        for split in run["evaluation_split_keys"]:
            prediction = target / "predictions" / f"{split}.pt"
            prediction.parent.mkdir(exist_ok=True)
            prediction.symlink_to(Path("../..") / entry["source"] / "predictions" / prediction.name)
        if (source / "final_metrics").exists():
            shutil.copytree(source / "final_metrics", target / "final_metrics")
        if (source / "history.json").exists():
            shutil.copy2(source / "history.json", target / "history.json")
        if run_state.completion_error(target, run, updated):
            raise ValueError(f"Converted run is incomplete: {target}")
        if run_state._load_final_metrics(target, run["evaluation_split_keys"]) != entry["metrics"]:
            raise ValueError(f"Saved scores changed: {target}")
        run_state._write_json(target / "training_summary.json", updated)
    return len(selected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("plan", help="Inspect existing results without changing them")
    prepare.add_argument("--runs-dir", type=Path, default=paths.repo_root() / "results/bench/runs")
    prepare.add_argument("--data-root", type=Path, default=paths.data_root())
    prepare.add_argument("--output", type=Path, required=True)
    apply = commands.add_parser("apply", help="Apply a previously reviewed mapping")
    apply.add_argument("mapping", type=Path)
    args = parser.parse_args(argv)
    if args.command == "plan":
        report = prepare_migration(args.runs_dir, args.data_root)
        run_state._write_json(args.output, report)
        print(json.dumps({key: report[key] for key in ("counts", "notes")}, indent=2))
    else:
        print(f"Migrated {apply_migration(args.mapping)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
