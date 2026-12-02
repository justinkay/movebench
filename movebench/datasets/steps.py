"""Step identities, observed endpoints, and incoming movement without covariates."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from movebench.datasets.types import DataSplit
from movebench.geometry import (
    DEFAULT_OUTPUT_HW,
    LOCAL_GEOMETRY,
    grid_pixel_size_m,
    local_xy_m_from_lonlat,
)
from movebench.layers.config import FixedStepSpec
from movebench.trajectories import (
    INDIVIDUAL_COL,
    LAT_COL,
    LON_COL,
    POINT_ID_COL,
    TIME_COL,
    canonicalize_split_key,
    geodesic_distance_m,
    load_step_rows,
)


def incoming_step_rows(
    trajectories_path: str | Path, point_ids: list[int]
) -> list[dict[str, object]]:
    """Use the baseline predecessor rule without parsing raw timestamps."""
    rows: list[dict[str, object]] = []
    with open(trajectories_path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            timestamp = str(row.get(TIME_COL, "")).strip()
            if not timestamp:
                continue
            rows.append({
                "point_id": int(row[POINT_ID_COL]),
                "timestamp": timestamp,
                "lon": float(row[LON_COL]),
                "lat": float(row[LAT_COL]),
                "individual": str(row[INDIVIDUAL_COL]),
            })

    rows.sort(key=lambda row: (str(row["individual"]), str(row["timestamp"])))
    prev_by_individual: dict[str, dict[str, object]] = {}
    by_point: dict[int, dict[str, object]] = {}
    for row in rows:
        prev = prev_by_individual.get(str(row["individual"]))
        if prev is None:
            length_m = float("nan")
        else:
            length_m = float(geodesic_distance_m(
                [float(prev["lat"])], [float(prev["lon"])],
                [float(row["lat"])], [float(row["lon"])],
            )[0])
        row["prev_step_length_m"] = length_m
        row["prev_timestamp"] = None if prev is None else prev["timestamp"]
        by_point[int(row["point_id"])] = row
        prev_by_individual[str(row["individual"])] = row
    return [by_point[int(point_id)] for point_id in point_ids]


def prepare_step_fields(
    rows: pd.DataFrame, trajectories_path: str | Path
) -> dict[str, torch.Tensor | list[str]]:
    """Prepare shared fields once, preserving the supplied step order and precision."""
    incoming = incoming_step_rows(trajectories_path, rows["point_id_start"].tolist())
    for row in incoming:
        row["prev_step_dt_s"] = (
            float("nan") if row["prev_timestamp"] is None else (
                pd.Timestamp(row["timestamp"]).value
                - pd.Timestamp(row["prev_timestamp"]).value
            ) / 1e9
        )
    start = rows[["start_lon", "start_lat"]].to_numpy(dtype=np.float64)
    end = rows[["end_lon", "end_lat"]].to_numpy(dtype=np.float64)
    x_m, y_m = local_xy_m_from_lonlat(start[:, 0], start[:, 1], end[:, 0], end[:, 1])
    fields = {
        "point_id_start": torch.as_tensor(rows["point_id_start"].to_numpy(dtype=np.int64)),
        "point_id_end": torch.as_tensor(rows["point_id_end"].to_numpy(dtype=np.int64)),
        "start_lonlat": torch.from_numpy(start),
        "end_lonlat": torch.from_numpy(end),
        "truth_xy_m": torch.from_numpy(np.stack([x_m, y_m], axis=-1)),
        "start_bearing_rad": torch.as_tensor(rows["start_bearing"].to_numpy(dtype=np.float64)),
        "individual_id": rows[INDIVIDUAL_COL].astype(str).tolist(),
    }
    for field, column in (
        ("timestamp_ns", "timestamp"), ("timestamp_end_ns", "timestamp_end")
    ):
        fields[field] = torch.from_numpy(
            rows[column].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        )
    for field in ("prev_step_length_m", "prev_step_dt_s"):
        fields[field] = torch.tensor([row[field] for row in incoming], dtype=torch.float64)
    return fields


class StepDataset(Dataset):
    """Prepared step metadata, indexed and collated into ordinary batch dictionaries."""

    geometry = LOCAL_GEOMETRY

    def __init__(
        self,
        *,
        study_dir: str | Path,
        trajectories_path: str | Path,
        split: str,
        step_spec: FixedStepSpec,
        output_hw: tuple[int, int] = DEFAULT_OUTPUT_HW,
        prepared_timescale: str | None = None,
        selected_splits: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.split = canonicalize_split_key(split)
        self.step_time_s = int(step_spec.step_time_s)
        self.output_hw = tuple(int(value) for value in output_hw)
        self.step_starts_df, support = load_step_rows(
            study_dir=study_dir,
            trajectories_path=trajectories_path,
            split=self.split,
            step_spec=step_spec,
            prepared_timescale=prepared_timescale,
            selected_splits=selected_splits,
        )
        self.pixel_size_m = grid_pixel_size_m(
            output_hw=self.output_hw, buffer_m=support.max_step_length_m
        )
        self._fields = prepare_step_fields(self.step_starts_df, trajectories_path)

    def __len__(self) -> int:
        return len(self.step_starts_df)

    def __getitem__(self, idx: int) -> int:
        return int(idx)

    def load_batch(self, indices) -> dict[str, torch.Tensor | list[str]]:
        indices = [int(idx) for idx in indices]
        return {
            key: [value[idx] for idx in indices] if isinstance(value, list) else value[indices]
            for key, value in self._fields.items()
        }

    def collate(self, indices) -> dict[str, torch.Tensor | list[str]]:
        return self.load_batch(indices)


def step_dataset(data: DataSplit) -> StepDataset:
    return StepDataset(
        study_dir=data.inputs["study_dir"],
        trajectories_path=data.inputs["trajectories_path"],
        split=data.split_key,
        step_spec=data.inputs["plan"].step_spec,
        output_hw=data.metadata["output_hw"],
        prepared_timescale=data.inputs.get("prepared_timescale"),
        selected_splits=data.inputs.get("selected_splits"),
    )


def step_loader(
    dataset: StepDataset, *, batch_size: int, shuffle: bool, num_workers: int
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        collate_fn=dataset.collate,
        drop_last=False,
        persistent_workers=bool(num_workers > 0),
    )
