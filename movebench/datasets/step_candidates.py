"""Step candidate datasets backed by extracted point feature stores."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from movebench.datasets.steps import prepare_step_fields
from movebench.datasets.types import DataSplit
from movebench.features.config import SamplerConfig
from movebench.features.normalization import (
    load_movement_stats,
    load_points_normalization_mean_std,
)
from movebench.features.points import (
    PointStoreReader,
    load_point_store_manifest,
    resolve_sampler_hash,
)
from movebench.layers.plan import LayerPlan
from movebench.layers.selection import select_band_ids, subset_plan
from movebench.trajectories import canonicalize_split_key, load_step_rows


class StepCandidateDataset(Dataset):
    """Step candidates, with the observed endpoint last when included."""

    def __init__(
        self,
        *,
        study_dir: str | Path,
        trajectories_path: str | Path,
        plan: LayerPlan,
        sampler_config: SamplerConfig,
        split: str,
        normalize_env: bool = True,
        subset_env_layers: list[str] | None = None,
        subset_band_ids: list[str] | None = None,
        normalize_movement: bool = True,
        include_time: bool = False,
        include_observed_endpoint: bool = True,
        movement_stats: dict[str, float] | None = None,
        prepared_timescale: str | None = None,
    ) -> None:
        if str(sampler_config.type) != "parametric":
            raise ValueError(
                f"StepCandidateDataset requires a parametric sampler_config, got {sampler_config.type!r}"
            )
        self.study_dir = Path(study_dir)
        self.split = canonicalize_split_key(split)
        self.include_observed_endpoint = bool(include_observed_endpoint)
        if self.include_observed_endpoint and self.split.startswith("test_"):
            warnings.warn(
                f"include_observed_endpoint=True for split={self.split!r} includes "
                "the observed endpoint among candidates. This is okay for computing "
                "validation loss, but should not be used for computing energy scores "
                "or forecasting. Set include_observed_endpoint=False for those uses.",
                UserWarning,
                stacklevel=2,
            )
        self.step_time_s = int(plan.step_spec.step_time_s)
        if subset_env_layers is not None and subset_band_ids is not None:
            raise ValueError("Pass at most one of subset_env_layers or subset_band_ids")
        if subset_env_layers is not None:
            if not set(subset_env_layers).issubset(plan.layers_in_order):
                raise ValueError(
                    "subset_env_layers requires canonical layer names; use Study for presets"
                )
            subset_band_ids = select_band_ids(plan, subset_env_layers)
        elif subset_band_ids is None:
            subset_band_ids = plan.band_ids_in_order()
        _indices, self.plan = subset_plan(plan, subset_band_ids)
        sampler_hash = resolve_sampler_hash(sampler_config)
        store_dir, manifest = load_point_store_manifest(
            study_dir=self.study_dir,
            split=self.split,
            rasters_hash=str(plan.rasters_hash),
            sampler_hash=str(sampler_hash),
        )
        self.store_dir = store_dir
        self.manifest = manifest
        self.reader = PointStoreReader(store_dir=store_dir, manifest=manifest)
        self.sampler_hash = str(manifest.sampler_hash)
        self.normalize_env = bool(normalize_env)
        self.normalize_movement = bool(normalize_movement)
        self.include_time = bool(include_time)
        self.c_env = int(self.plan.num_channels())
        self.band_ids = self.plan.band_ids_in_order()

        rows, _ = load_step_rows(
            study_dir=self.study_dir,
            trajectories_path=trajectories_path,
            split=self.split,
            step_spec=plan.step_spec,
            prepared_timescale=prepared_timescale,
            selected_splits=manifest.extraction.get("selected_splits"),
        )
        point_ids = self.reader.load_shared_rows(
            keys=["point_id_start"], row_idxs=torch.arange(len(self))
        )["point_id_start"].numpy()
        rows = rows.set_index("point_id_start", drop=False).loc[point_ids]
        self._step_fields = prepare_step_fields(rows)

        if self.normalize_env and self.c_env:
            self._mean, self._std = load_points_normalization_mean_std(
                study_dir=self.study_dir,
                plan=self.plan,
                sampler_config=sampler_config,
            )
        else:
            self._mean = None
            self._std = None

        if self.normalize_movement:
            if movement_stats is None:
                movement_stats = load_movement_stats(
                    study_dir=self.study_dir,
                    rasters_hash=str(plan.rasters_hash),
                    sampler_hash=str(sampler_hash),
                )
            self._movement_stats = dict(movement_stats)
        else:
            self._movement_stats = None

    def __len__(self) -> int:
        return int(self.manifest.n_rows)

    def _movement_tensor(
        self,
        *,
        step_length_m: torch.Tensor,
        turn_angle_rad: torch.Tensor,
    ) -> torch.Tensor:
        move = torch.stack(
            [
                step_length_m.to(dtype=torch.float32),
                torch.log(step_length_m.to(dtype=torch.float32) + 1e-8),
                torch.cos(turn_angle_rad.to(dtype=torch.float32)),
            ],
            dim=1,
        )
        if self._movement_stats is None:
            return move
        stats = self._movement_stats
        move[:, 0, :] = (move[:, 0, :] - float(stats["sl_mean"])) / float(
            stats["sl_std"]
        )
        move[:, 1, :] = (move[:, 1, :] - float(stats["log_sl_mean"])) / float(
            stats["log_sl_std"]
        )
        move[:, 2, :] = (move[:, 2, :] - float(stats["cos_ta_mean"])) / float(
            stats["cos_ta_std"]
        )
        return move

    def _time_tensor(self, timestamp_ns: torch.Tensor) -> torch.Tensor:
        ts = pd.to_datetime(timestamp_ns.detach().cpu().numpy(), unit="ns", utc=True)
        doy = torch.from_numpy(ts.dayofyear.to_numpy(dtype="float32", copy=True))
        hour = torch.from_numpy(ts.hour.to_numpy(dtype="float32", copy=True))
        minute = torch.from_numpy(ts.minute.to_numpy(dtype="float32", copy=True))
        second = torch.from_numpy(ts.second.to_numpy(dtype="float32", copy=True))
        hour_frac = hour + (minute / 60.0) + (second / 3600.0)
        two_pi = float(2.0 * math.pi)
        return torch.stack(
            [
                torch.sin(two_pi * doy / 365.25),
                torch.cos(two_pi * doy / 365.25),
                torch.sin(two_pi * hour_frac / 24.0),
                torch.cos(two_pi * hour_frac / 24.0),
            ],
            dim=1,
        ).contiguous()

    def load_batch(
        self,
        indices: list[int] | torch.Tensor,
    ) -> dict[str, object]:
        idxs = torch.as_tensor(indices, dtype=torch.long)
        env, valid = self.reader.load_env_valid_rows(
            band_ids=self.band_ids,
            row_idxs=idxs,
        )
        if self.normalize_env and self.c_env:
            assert self._mean is not None
            assert self._std is not None
            env = (env - self._mean.view(1, -1, 1)) / self._std.view(1, -1, 1)
        env = torch.where(valid, env, torch.zeros_like(env))

        shared_keys = ["step_length_m", "turn_angle_rad", "candidate_x_m", "candidate_y_m"]
        shared = self.reader.load_shared_rows(
            keys=shared_keys + (["timestamp_ns"] if self.include_time else []), row_idxs=idxs,
        )
        if not self.include_observed_endpoint:
            env, valid = env[..., :-1], valid[..., :-1]
            for key in shared_keys:
                shared[key] = shared[key][:, :-1]
        batch = self.make_model_batch(
            env=env,
            valid=valid,
            step_length_m=shared["step_length_m"],
            turn_angle_rad=shared["turn_angle_rad"],
            timestamp_ns=shared.get("timestamp_ns"),
        )
        batch.update({
            key: [value[idx] for idx in idxs.tolist()] if isinstance(value, list) else value[idxs]
            for key, value in self._step_fields.items()
        })
        batch.update(
            candidate_xy_m=torch.stack([shared["candidate_x_m"], shared["candidate_y_m"]], dim=-1),
            step_length_m=shared["step_length_m"],
            turn_angle_rad=shared["turn_angle_rad"],
        )
        return batch

    def make_model_batch(
        self,
        *,
        env: torch.Tensor,
        valid: torch.Tensor,
        step_length_m: torch.Tensor,
        turn_angle_rad: torch.Tensor,
        timestamp_ns: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Assemble CPU features without normalizing environmental values again.

        env/valid are prepared float32/bool [N,C,P]; distances/angles are [N,P].
        Optional time features use int64 timestamps [N]. Returns env, valid,
        move [N,3,P], and time [N,4] or None.
        """
        batch: dict[str, torch.Tensor | None] = {
            "env": env,
            "valid": valid,
            "move": self._movement_tensor(
                step_length_m=step_length_m,
                turn_angle_rad=turn_angle_rad,
            ),
            "time": None,
        }
        if self.include_time:
            batch["time"] = self._time_tensor(timestamp_ns)
        return batch

    def __getitem__(self, idx: int) -> int:
        return int(idx)

    def collate(self, indices: list[int] | torch.Tensor) -> dict[str, object]:
        return self.load_batch(indices)


def step_candidate_dataset(
    data: DataSplit, *, include_time: bool = False, include_observed_endpoint: bool = True
) -> StepCandidateDataset:
    return StepCandidateDataset(
        study_dir=data.inputs["study_dir"],
        trajectories_path=data.inputs["trajectories_path"],
        plan=data.inputs["plan"],
        sampler_config=data.inputs["sampler"],
        split=data.split_key,
        subset_band_ids=list(data.metadata["band_ids"]),
        include_time=include_time,
        include_observed_endpoint=include_observed_endpoint,
        prepared_timescale=data.inputs.get("prepared_timescale"),
    )


def load_point_ids(data: DataSplit) -> torch.Tensor:
    store = data.inputs["point_stores"][data.split_key]
    with PointStoreReader(store_dir=store["store_dir"], manifest=store["manifest"]) as reader:
        shared = reader.load_shared_rows(
            keys=["point_id_start"], row_idxs=torch.arange(reader.n_rows),
        )
    return shared["point_id_start"].to(dtype=torch.int64).cpu()


def _base_dataset(ds):
    return ds.dataset if isinstance(ds, Subset) else ds


def step_candidate_loader(
    dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    base = _base_dataset(dataset)
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        collate_fn=base.collate,
        drop_last=False,
        pin_memory=device.type == "cuda",
        persistent_workers=bool(num_workers > 0),
    )


def step_candidate_eval_loader(
    dataset: StepCandidateDataset,
    *,
    batch_size: int,
    seed: int,
    max_items: int | None,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    if max_items is None:
        return step_candidate_loader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            device=device,
        )
    k = min(int(max_items), int(len(dataset)))
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    subset = Subset(dataset, torch.randperm(len(dataset), generator=g)[:k].tolist())
    return step_candidate_loader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        device=device,
    )
