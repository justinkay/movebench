from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from movebench.datasets.types import DataSplit
from movebench.features.points import PointStoreReader, restore_sampler_state
from movebench.ssf_grid import _replay_sampler_state
from movebench.trajectories import (
    IntervalStepSupport,
    fit_train_step_support,
    load_trajectories_csv,
    read_prepared_steps,
)


def load_point_ids(data: DataSplit) -> torch.Tensor:
    store = data.inputs["point_stores"][data.split_key]
    with PointStoreReader(store_dir=store["store_dir"], manifest=store["manifest"]) as reader:
        shared = reader.load_shared_rows(
            keys=["point_id_start"],
            row_idxs=np.arange(reader.n_rows, dtype=np.int64),
        )
    return shared["point_id_start"].to(dtype=torch.int64).cpu()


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
    _, steps = training_steps(train)
    return _replay_sampler_state(
        train_manifest=train.inputs["point_stores"]["train"]["manifest"],
        step_lengths_m=steps["step_length_m"].to_numpy(),
        turn_angles_rad=steps["turn_angle_rad"].to_numpy(),
    )
