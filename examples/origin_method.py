"""Minimal contribution: predict zero displacement from prepared point inputs."""

import torch

from movebench.datasets.step_candidates import load_point_ids


class OriginMethod:
    def __init__(self, *, model_config, hparams, seed):
        pass

    def fit(self, train, validation, *, work_dir, restore_from=None):
        return self

    def predict(self, data):
        point_ids = load_point_ids(data)
        zeros = torch.zeros_like(point_ids, dtype=torch.float32)
        return {
            "prediction_kind": "deterministic",
            "geometry": data.metadata["geometry"],
            "point_id_start": point_ids,
            "dx_m": zeros,
            "dy_m": zeros,
        }
