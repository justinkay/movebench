"""Deterministic and fitted movement baselines."""

from __future__ import annotations

import torch

import movebench.ssf_grid as ssf_grid
from movebench.datasets.steps import step_dataset, step_loader, training_sampler
from movebench.geometry import LOCAL_GEOMETRY


class NoMove:
    def __init__(self, *, model_config, hparams, seed):
        self.model_config = dict(model_config)
        self.hparams = dict(hparams)
        self.seed = int(seed)

    def fit(self, train, validation, *, work_dir, restore_from=None):
        return self

    def predict(self, data):
        loader = step_loader(
            step_dataset(data), batch_size=int(self.hparams.get("batch_size", 256)),
            shuffle=False, num_workers=int(self.hparams.get("num_workers", 0) or 0),
        )
        chunks = [batch["point_id_start"] for batch in loader]
        point_ids = torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.int64)
        zeros = torch.zeros_like(point_ids, dtype=torch.float32)
        return {
            "prediction_kind": "deterministic",
            "geometry": LOCAL_GEOMETRY,
            "point_id_start": point_ids,
            "dx_m": zeros,
            "dy_m": zeros,
        }


class RandomWalk:
    def __init__(self, *, model_config, hparams, seed):
        self.model_config = dict(model_config)
        self.hparams = dict(hparams)
        self.seed = int(seed)

    def fit(self, train, validation, *, work_dir, restore_from=None):
        self.sampler_state_ = training_sampler(train)
        return self

    def predict(self, data):
        grid = step_dataset(data)
        loader = step_loader(
            grid,
            batch_size=ssf_grid.scaled_step_batch_size(
                batch_size=int(self.hparams.get("batch_size", 256)),
                train_points_per_step=int(self.sampler_state_["num_candidates"]) + 1,
                output_hw=grid.output_hw,
            ),
            shuffle=False,
            num_workers=int(self.hparams.get("num_workers", 0) or 0),
        )
        return ssf_grid.build_ssf_grid_artifact(
            loader=loader,
            sampler_state=self.sampler_state_,
            device=torch.device("cpu"),
            model=None,
            feature_adapter=None,
        )
