from __future__ import annotations

import csv
import gzip
import json
from dataclasses import replace
from pathlib import Path

import torch

import movebench.bench.config as bench_config
import movebench.bench.run_state as bench_run_state
from movebench import evaluation, paths
from movebench.features.points import point_store_manifest_path
from movebench.geometry import LOCAL_GEOMETRY
from movebench.trajectories import canonicalize_split_key, load_step_rows


def _load_json(path: Path) -> dict[str, object]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _prediction_path(run_dir: Path, split_key: str) -> Path:
    return run_dir / "predictions" / f"{split_key}.pt"


def _selected_splits_for_split(
    *,
    run_payload: dict[str, object],
    split_key: str,
) -> list[str] | None:
    if run_payload.get("release") is not None or run_payload.get("artifact_requirement") == "steps":
        return None
    raw_selected_splits = run_payload.get("selected_splits")
    if str(run_payload.get("deepssf_data", "wds")) != "gpu":
        manifest_path = point_store_manifest_path(
            study_dir=paths.study_dir(
                str(run_payload["study_id"]), release=run_payload.get("release"),
                root=run_payload.get("data_root"),
            ),
            split=split_key,
            rasters_hash=str(run_payload["rasters_hash"]),
            sampler_hash=str(run_payload["sampler_hash"]),
        )
        if not manifest_path.exists():
            return None
        extraction = _load_json(manifest_path).get("extraction", {})
        if not isinstance(extraction, dict):
            return None
        raw_selected_splits = extraction.get("selected_splits")
    if not isinstance(raw_selected_splits, list) or not raw_selected_splits:
        return None
    selected_splits: list[str] = []
    seen: set[str] = set()
    for raw_split in raw_selected_splits:
        split = canonicalize_split_key(raw_split)
        if not split or split in seen:
            continue
        selected_splits.append(split)
        seen.add(split)
    return selected_splits or None


def _evaluation_inputs(
    *, run_payload: dict[str, object], split_key: str
) -> dict[str, object]:
    """Resolve saved release rows or the existing unversioned run's selection."""
    if run_payload.get("geometry") != LOCAL_GEOMETRY:
        raise ValueError("run payload geometry does not match the current contract")
    study_id = str(run_payload["study_id"])
    timescale_key = str(run_payload["timescale"])
    release = run_payload.get("release")
    data_root = run_payload.get("data_root")
    study_dir = paths.study_dir(study_id, release=release, root=data_root)
    timescale = bench_config.resolve_timescale(
        timescale_key, study_id=study_id, release=release, data_root=data_root
    )
    steps, support = load_step_rows(
        study_dir=study_dir,
        trajectories_path=study_dir / "trajectories.csv",
        split=split_key,
        step_spec=replace(timescale["plan"].step_spec, step_time_s=int(timescale["step_time_s"])),
        prepared_timescale=timescale_key if release is not None else None,
        selected_splits=_selected_splits_for_split(run_payload=run_payload, split_key=split_key),
    )
    return {
        "steps": steps,
        "split": split_key,
        "output_hw": tuple(int(value) for value in timescale["output_hw"]),
        "support_buffer_m": float(support.max_step_length_m),
    }


def _write_energy_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["step_index", "point_id_start", "energy_score", "accuracy", "calibration"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_split_metrics(run_dir: Path, split_key: str, rows, summary) -> None:
    out_dir = run_dir / "final_metrics" / split_key
    _write_energy_rows(out_dir / "energy_by_step.csv.gz", rows)
    _write_json(out_dir / "summary.json", summary)


def evaluate_run_dir(
    run_dir: str | Path,
    *,
    mlflow_run_id: str | None = None,
) -> dict[str, object]:
    """
    Prediction scorer contract at the evaluation boundary:

    `prediction_kind == "deterministic"`:
        {"prediction_kind": "deterministic", "geometry": ..., "point_id_start": ..., "dx_m": ..., "dy_m": ...}

    `prediction_kind == "discrete"`:
        {"prediction_kind": "discrete", "geometry": ..., "point_id_start": ..., "coords_m": ..., "probs": ...}

    `prediction_kind == "grid"`:
        {
            "prediction_kind": "grid",
            "geometry": ...,
            "point_id_start": ...,
            "scores": ...,
            "pixel_size_m": ...,
        }

    The runner converts each split artifact into per-step scorer inputs before
    computing exact energy terms.
    """

    run_dir = Path(run_dir)
    run_payload = _load_json(run_dir / "resolved_run.json")
    run_key = str(run_payload.get("run_key") or run_dir.name)
    del mlflow_run_id
    training_summary = bench_run_state.load_training_summary(run_dir)
    if not bench_run_state.metric_repair_eligible(run_dir, run_payload, training_summary):
        raise ValueError(f"Run {run_key} is not eligible for metric evaluation")

    split_summaries: dict[str, dict[str, object]] = {}
    with bench_run_state.active_run(run_dir):
        try:
            bench_run_state.write_training_summary(
                run_dir, training_summary, status="running"
            )
            for split_key in run_payload["evaluation_split_keys"]:
                pred_artifact = torch.load(
                    _prediction_path(run_dir, split_key), map_location="cpu"
                )
                rows, summary = evaluation.evaluate(
                    dict(pred_artifact),
                    **_evaluation_inputs(run_payload=run_payload, split_key=split_key),
                )
                _write_split_metrics(run_dir, split_key, rows, summary)
                split_summaries[split_key] = summary
                del pred_artifact, rows
            bench_run_state.write_training_summary(
                run_dir, training_summary, status="completed"
            )
        except (KeyboardInterrupt, bench_run_state.RunInterrupted) as exc:
            bench_run_state.write_training_summary(
                run_dir,
                training_summary,
                status="interrupted",
                reason=bench_run_state.interrupt_reason(exc),
            )
            raise
        except Exception as exc:
            bench_run_state.write_training_summary(
                run_dir, training_summary, status="failed", reason=str(exc)
            )
            raise
    return {
        "run_key": run_key,
        "run_dir": str(run_dir),
        "splits": split_summaries,
    }


def evaluate_run(run_key: str) -> dict[str, object]:
    return evaluate_run_dir(
        bench_run_state.run_dir(str(run_key))
    )
