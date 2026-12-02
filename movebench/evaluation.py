"""Energy-score evaluation for a selected table of forecast steps."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm

from movebench.bench.evaluation import energy
from movebench.geometry import (
    LOCAL_GEOMETRY,
    centered_grid_coordinates_m,
    grid_pixel_size_m,
    local_xy_m_from_lonlat,
)


def _truth_xy_m_for_step(
    start_lon: float,
    start_lat: float,
    end_lon: float,
    end_lat: float,
) -> torch.Tensor:
    x_m, y_m = local_xy_m_from_lonlat(
        start_lon,
        start_lat,
        end_lon,
        end_lat,
    )
    return torch.tensor([float(x_m), float(y_m)], dtype=torch.float64)


def _support_row_col(
    truth_xy_m: torch.Tensor,
    *,
    output_hw: tuple[int, int],
    buffer_m: float,
) -> tuple[int, int]:
    pixel_size_m = grid_pixel_size_m(output_hw=output_hw, buffer_m=buffer_m)
    rr = math.floor(
        (float(buffer_m) + 0.5 * pixel_size_m - float(truth_xy_m[1])) / pixel_size_m
    )
    cc = math.floor(
        (float(truth_xy_m[0]) + float(buffer_m) + 0.5 * pixel_size_m) / pixel_size_m
    )
    return int(rr), int(cc)


def _is_truth_in_support(
    truth_xy_m: torch.Tensor,
    *,
    output_hw: tuple[int, int],
    buffer_m: float,
) -> bool:
    rr, cc = _support_row_col(
        truth_xy_m,
        output_hw=output_hw,
        buffer_m=buffer_m,
    )
    return 0 <= int(rr) < int(output_hw[0]) and 0 <= int(cc) < int(output_hw[1])


def _support_rows(
    steps: pd.DataFrame, *, output_hw: tuple[int, int], buffer_m: float
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for step_index, row in enumerate(steps.itertuples(index=False)):
        truth_xy_m = _truth_xy_m_for_step(
            row.start_lon,
            row.start_lat,
            row.end_lon,
            row.end_lat,
        )
        rows.append(
            {
                "step_index": int(step_index),
                "point_id_start": int(row.point_id_start),
                "point_id_end": int(row.point_id_end),
                "truth_xy_m": truth_xy_m,
                "in_support": _is_truth_in_support(
                    truth_xy_m,
                    output_hw=output_hw,
                    buffer_m=float(buffer_m),
                ),
            }
        )
    return rows


def _point_rows_by_id(rows: list[dict[str, object]]) -> dict[int, dict[str, object]]:
    out: dict[int, dict[str, object]] = {}
    for row in rows:
        point_id = int(row["point_id_start"])
        if point_id in out:
            raise ValueError(f"duplicate point_id_start {point_id} in support reconstruction")
        out[point_id] = row
    return out


def _numeric_tensor(value: Any, *, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    # Preserve list precision without first allocating float64 copies on a GPU.
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value, dtype=dtype)
    return value.detach().to(device="cpu", dtype=dtype)


def _tensor_1d(
    value: Any, *, field: str, dtype: torch.dtype = torch.float64
) -> torch.Tensor:
    tensor = _numeric_tensor(value, dtype=dtype)
    if tensor.ndim != 1:
        raise ValueError(f"{field} must be rank-1, got {tuple(tensor.shape)}")
    return tensor


def _deterministic_contracts(pred_artifact: dict[str, object]) -> tuple[torch.Tensor, list[dict[str, object]]]:
    point_ids = _tensor_1d(pred_artifact["point_id_start"], field="point_id_start", dtype=torch.int64)
    dx_m = _tensor_1d(pred_artifact["dx_m"], field="dx_m")
    dy_m = _tensor_1d(pred_artifact["dy_m"], field="dy_m")
    if int(point_ids.shape[0]) != int(dx_m.shape[0]) or int(point_ids.shape[0]) != int(dy_m.shape[0]):
        raise ValueError("deterministic artifact fields must have the same number of steps")
    rows = [
        {
            "prediction_kind": "deterministic",
            "dx_m": float(dx_m[idx].item()),
            "dy_m": float(dy_m[idx].item()),
        }
        for idx in range(int(point_ids.shape[0]))
    ]
    return point_ids, rows


def _discrete_contracts(pred_artifact: dict[str, object]) -> tuple[torch.Tensor, list[dict[str, object]]]:
    point_ids = _tensor_1d(pred_artifact["point_id_start"], field="point_id_start", dtype=torch.int64)
    coords_m = _numeric_tensor(pred_artifact["coords_m"])
    probs = _numeric_tensor(pred_artifact["probs"])
    if coords_m.ndim != 3 or int(coords_m.shape[2]) != 2:
        raise ValueError(f"coords_m must have shape (N,P,2), got {tuple(coords_m.shape)}")
    if probs.ndim != 2:
        raise ValueError(f"probs must have shape (N,P), got {tuple(probs.shape)}")
    if int(point_ids.shape[0]) != int(coords_m.shape[0]) or int(point_ids.shape[0]) != int(probs.shape[0]):
        raise ValueError("discrete artifact fields must have the same number of steps")
    if int(coords_m.shape[1]) != int(probs.shape[1]):
        raise ValueError("discrete artifact coords_m and probs must share the same support size")
    rows = [
        {
            "prediction_kind": "discrete",
            "coords_m": coords_m[idx],
            "probs": probs[idx],
        }
        for idx in range(int(point_ids.shape[0]))
    ]
    return point_ids, rows


def _grid_coordinates(
    *,
    width: int,
    height: int,
    pixel_size_m: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_m, y_m = centered_grid_coordinates_m(
        (height, width),
        pixel_size_m,
    )
    return torch.from_numpy(x_m), torch.from_numpy(y_m)


def _grid_contracts(
    pred_artifact: dict[str, object],
    *,
    expected_pixel_size_m: float,
    expected_output_hw: tuple[int, int],
) -> tuple[torch.Tensor, list[dict[str, object]]]:
    if "point_id_start" not in pred_artifact:
        raise ValueError("grid prediction artifact must include point_id_start")
    point_ids = _tensor_1d(
        pred_artifact["point_id_start"],
        field="point_id_start", dtype=torch.int64,
    )
    if "scores" in pred_artifact:
        scores = _numeric_tensor(pred_artifact["scores"])
        if scores.ndim != 3:
            raise ValueError(f"grid scores must have shape (N,H,W), got {tuple(scores.shape)}")
        pixel_size_m = float(_numeric_tensor(pred_artifact["pixel_size_m"]))
        height, width = int(scores.shape[1]), int(scores.shape[2])
        x_coords_m, y_coords_m = _grid_coordinates(
            width=width,
            height=height,
            pixel_size_m=pixel_size_m,
        )
        contracts = [
            {
                "prediction_kind": "grid",
                "probs_hw": torch.softmax(scores[idx].reshape(-1), dim=0).reshape(height, width),
                "x_coords_m": x_coords_m,
                "y_coords_m": y_coords_m,
            }
            for idx in range(int(scores.shape[0]))
        ]
    else:
        probs_hw = _numeric_tensor(pred_artifact["probs_hw"])
        if probs_hw.ndim == 2:
            probs_hw = probs_hw.unsqueeze(0)
        if probs_hw.ndim != 3:
            raise ValueError(f"grid probs_hw must have shape (N,H,W), got {tuple(probs_hw.shape)}")
        height, width = int(probs_hw.shape[1]), int(probs_hw.shape[2])
        x_coords_m = _numeric_tensor(pred_artifact["x_coords_m"])
        y_coords_m = _numeric_tensor(pred_artifact["y_coords_m"])
        contracts = [
            {
                "prediction_kind": "grid",
                "probs_hw": probs_hw[idx],
                "x_coords_m": x_coords_m,
                "y_coords_m": y_coords_m,
            }
            for idx in range(int(probs_hw.shape[0]))
        ]
        if int(x_coords_m.numel()) != width or int(y_coords_m.numel()) != height:
            raise ValueError("grid coordinate arrays must match probs_hw shape")
        if width > 1:
            pixel_size_m = float(torch.diff(x_coords_m)[0].abs().item())
        elif height > 1:
            pixel_size_m = float(torch.diff(y_coords_m)[0].abs().item())
        else:
            pixel_size_m = 0.0

    if (height, width) != tuple(int(v) for v in expected_output_hw):
        raise ValueError(
            f"grid prediction shape {height}x{width} does not match expected output_hw {list(expected_output_hw)}"
        )
    if not math.isclose(float(pixel_size_m), float(expected_pixel_size_m), rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError(
            f"grid prediction pixel_size_m={pixel_size_m} does not match expected {expected_pixel_size_m}"
        )

    if int(point_ids.shape[0]) != len(contracts):
        raise ValueError(
            f"grid artifact point_id_start has {int(point_ids.shape[0])} rows but predictions contain {len(contracts)} rows"
        )
    return point_ids, contracts


def evaluate(
    predictions: dict[str, object],
    *,
    steps: pd.DataFrame,
    split: str,
    output_hw: tuple[int, int],
    support_buffer_m: float,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Score predictions against a complete selected step table without writing files.

    Numeric prediction fields may be tensors, NumPy arrays, or lists. Scoring
    uses detached CPU tensors, preserves prediction order, and excludes truths
    outside the existing support. Empty results retain the benchmark's counts
    and None-valued mean scores.
    """
    if predictions.get("geometry") != LOCAL_GEOMETRY:
        raise ValueError("prediction artifact geometry does not match the current contract")
    buffer_m = float(support_buffer_m)
    ordered_rows = _support_rows(steps, output_hw=output_hw, buffer_m=buffer_m)
    truth_by_point = _point_rows_by_id(ordered_rows)
    expected_point_ids = [int(row["point_id_start"]) for row in ordered_rows]
    pred_kind = str(predictions.get("prediction_kind", "")).strip()
    expected_pixel_size_m = grid_pixel_size_m(output_hw=output_hw, buffer_m=buffer_m)

    if pred_kind == "deterministic":
        point_ids, contracts = _deterministic_contracts(predictions)
    elif pred_kind == "discrete":
        point_ids, contracts = _discrete_contracts(predictions)
    elif pred_kind == "grid":
        point_ids, contracts = _grid_contracts(
            predictions,
            expected_pixel_size_m=float(expected_pixel_size_m),
            expected_output_hw=output_hw,
        )
    else:
        raise ValueError(f"Unsupported prediction_kind {pred_kind!r}")

    if len(contracts) != len(ordered_rows):
        raise ValueError(
            f"prediction artifact for split {split!r} contains {len(contracts)} rows but {len(ordered_rows)} steps were reconstructed"
        )
    actual_point_ids = [int(point_id) for point_id in point_ids.tolist()]
    if len(set(actual_point_ids)) != len(actual_point_ids):
        raise ValueError(f"prediction artifact for split {split!r} contains duplicate point_id_start values")
    if set(actual_point_ids) != set(expected_point_ids):
        raise ValueError(
            f"prediction artifact for split {split!r} point_id_start values do not match reconstructed steps"
        )
    aligned_rows = [truth_by_point[point_id] for point_id in actual_point_ids]

    by_step_rows: list[dict[str, object]] = []
    excluded = 0
    for point_id, contract, meta in tqdm(zip(actual_point_ids, contracts, aligned_rows), desc="Computing energy scores..."):
        if int(meta["point_id_start"]) != int(point_id):
            raise ValueError(
                f"prediction row point_id_start={int(point_id)} does not align with reconstructed step point_id_start={int(meta['point_id_start'])}"
            )
        if not bool(meta["in_support"]):
            excluded += 1
            continue

        truth_xy_m = meta["truth_xy_m"]
        if pred_kind == "deterministic":
            score, accuracy, calibration = energy._energy_terms_deterministic(contract, truth_xy_m)
        elif pred_kind == "discrete":
            score, accuracy, calibration = energy._energy_terms_discrete(contract, truth_xy_m)
        else:
            score, accuracy, calibration = energy._energy_terms_grid(contract, truth_xy_m)
        by_step_rows.append(
            {
                "step_index": int(meta["step_index"]),
                "point_id_start": int(point_id),
                "energy_score": float(score),
                "accuracy": float(accuracy),
                "calibration": float(calibration),
            }
        )

    summary: dict[str, object] = {
        "split_key": str(split),
        "prediction_kind": pred_kind,
        "geometry": LOCAL_GEOMETRY,
        "n_steps_total": int(len(ordered_rows)),
        "n_steps_scored": int(len(by_step_rows)),
        "n_steps_excluded_out_of_support": int(excluded),
        "support_buffer_m": float(buffer_m),
        "support_pixel_size_m": float(expected_pixel_size_m),
    }
    if by_step_rows:
        summary.update(
            {
                "energy_score": float(sum(float(row["energy_score"]) for row in by_step_rows) / float(len(by_step_rows))),
                "accuracy": float(sum(float(row["accuracy"]) for row in by_step_rows) / float(len(by_step_rows))),
                "calibration": float(sum(float(row["calibration"]) for row in by_step_rows) / float(len(by_step_rows))),
            }
        )
    else:
        summary.update(
            {
                "energy_score": None,
                "accuracy": None,
                "calibration": None,
            }
        )
    return by_step_rows, summary
