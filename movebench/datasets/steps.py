"""Step identities and observed endpoints without covariates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from movebench.datasets.types import DataSplit
from movebench.features.points import build_train_sampler, restore_sampler_state
from movebench.geometry import (
    DEFAULT_OUTPUT_HW,
    LOCAL_GEOMETRY,
    grid_pixel_size_m,
    local_xy_m_from_lonlat,
)
from movebench.layers.config import FixedStepSpec
from movebench.ssf_grid import _replay_sampler_state
from movebench.trajectories import (
    INDIVIDUAL_COL,
    IntervalStepSupport,
    canonicalize_split_key,
    fit_train_step_support,
    load_step_rows,
    load_trajectories_csv,
    read_prepared_steps,
)


def prepare_step_fields(rows: pd.DataFrame) -> dict[str, torch.Tensor | list[str]]:
    """Convert the step DataFrame into tensors and metadata for PyTorch datasets."""
    start = rows[["start_lon", "start_lat"]].to_numpy(dtype=np.float64, copy=True)
    end = rows[["end_lon", "end_lat"]].to_numpy(dtype=np.float64, copy=True)
    x_m, y_m = local_xy_m_from_lonlat(start[:, 0], start[:, 1], end[:, 0], end[:, 1])
    fields = {
        "point_id_start": torch.as_tensor(
            rows["point_id_start"].to_numpy(dtype=np.int64, copy=True)
        ),
        "point_id_end": torch.as_tensor(
            rows["point_id_end"].to_numpy(dtype=np.int64, copy=True)
        ),
        "start_lonlat": torch.from_numpy(start),
        "end_lonlat": torch.from_numpy(end),
        "truth_xy_m": torch.from_numpy(np.stack([x_m, y_m], axis=-1)),
        "start_bearing_rad": torch.as_tensor(
            rows["start_bearing"].to_numpy(dtype=np.float64, copy=True)
        ),
        "individual_id": rows[INDIVIDUAL_COL].astype(str).tolist(),
    }
    for field, column in (
        ("timestamp_ns", "timestamp"), ("timestamp_end_ns", "timestamp_end")
    ):
        fields[field] = torch.from_numpy(
            rows[column].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        )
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
        self._fields = prepare_step_fields(self.step_starts_df)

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


def training_steps(train: DataSplit) -> tuple[IntervalStepSupport, pd.DataFrame]:
    return fit_train_step_support(
        load_trajectories_csv(train.inputs["trajectories_path"]),
        step_spec=train.inputs["plan"].step_spec,
    )


def training_sampler(train: DataSplit) -> dict[str, Any]:
    timescale = train.inputs.get("prepared_timescale")
    if timescale is not None:
        _, _, preparation = read_prepared_steps(
            train.inputs["study_dir"], timescale=timescale
        )
        return restore_sampler_state(preparation["sampler"])
    support, rows = training_steps(train)
    if train.inputs["kind"] == "steps":
        _, state, _ = build_train_sampler(
            rows, sampler_config=train.inputs["sampler"],
            step_spec=train.inputs["plan"].step_spec,
            max_step_len_m_train=support.max_step_length_m,
        )
        return state
    return _replay_sampler_state(
        train_manifest=train.inputs["point_stores"]["train"]["manifest"],
        step_lengths_m=rows["step_length_m"].to_numpy(),
        turn_angles_rad=rows["turn_angle_rad"].to_numpy(),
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
