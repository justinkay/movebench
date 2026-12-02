import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from movebench.bench import run
from movebench.datasets.types import DataSplit
from movebench.models import baselines, deepssf, moveformer, ssf


class MethodInterfaceTest(unittest.TestCase):
    def test_constructors_only_remember_settings(self):
        constructors = (
            baselines.NoMove, baselines.RandomWalk,
            ssf.linear_method, ssf.mlp_method, deepssf.DeepSSFMethod,
            moveformer.MoveFormerMethod, moveformer.SharedMoveFormerTrainer,
            moveformer.SharedMoveFormerScorer,
        )
        with (
            patch.object(baselines, "training_sampler") as sampler,
            patch.object(ssf, "step_candidate_dataset") as candidates,
            patch.object(deepssf, "PreparedRasters") as rasters,
            patch.object(moveformer, "sequence_dataset") as sequences,
            patch.object(torch.cuda, "is_available") as cuda,
        ):
            state = torch.random.get_rng_state()
            for constructor in constructors:
                with self.subTest(constructor=constructor):
                    config, hparams = {"setting": 3}, {"batch_size": 2}
                    method = constructor(model_config=config, hparams=hparams, seed=7)
                    self.assertEqual(method.model_config, config)
                    self.assertEqual(method.hparams, hparams)
                    self.assertIsNot(method.model_config, config)
                    self.assertIsNot(method.hparams, hparams)
                    self.assertEqual(method.seed, 7)
                    self.assertFalse(hasattr(method, "model_"))
            torch.testing.assert_close(torch.random.get_rng_state(), state)
        for operation in (sampler, candidates, rasters, sequences, cuda):
            operation.assert_not_called()

    def test_no_move_needs_only_point_ids_and_preserves_order_and_precision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for ids in ([2**53 + 20, 2**53 + 10], []):
                with self.subTest(ids=ids):
                    shared = np.zeros(len(ids), dtype=[("point_id_start", "i8")])
                    shared["point_id_start"] = ids
                    np.save(root / "shared.npy", shared)
                    manifest = SimpleNamespace(n_rows=len(ids), shared={"path": "shared.npy"})
                    data = DataSplit("test_temporal", {}, {"point_stores": {
                        "test_temporal": {"store_dir": root, "manifest": manifest},
                    }})
                    prediction = baselines.NoMove(model_config={}, hparams={}, seed=0).predict(data)
                    torch.testing.assert_close(
                        prediction["point_id_start"], torch.tensor(ids, dtype=torch.int64),
                        rtol=0, atol=0,
                    )
                    for field in ("dx_m", "dy_m"):
                        torch.testing.assert_close(
                            prediction[field], torch.zeros(len(ids), dtype=torch.float32),
                            rtol=0, atol=0,
                        )

    def test_random_walk_prepares_distribution_once_for_multiple_predictions(self):
        data = DataSplit("train", {}, {"plan": object(), "point_stores": {
            "train": {"manifest": object()},
        }})
        state = {"num_candidates": 10}
        with (
            patch.object(baselines, "training_sampler", return_value=state) as sampler,
            patch.object(baselines, "grid_dataset", return_value=SimpleNamespace(output_hw=(5, 5))) as grid,
            patch.object(baselines, "make_grid_loader") as make_loader,
            patch.object(baselines.ssf_grid, "build_ssf_grid_artifact", return_value={}) as predict,
        ):
            method = baselines.RandomWalk(model_config={}, hparams={}, seed=0)
            self.assertIs(method.fit(data, None, work_dir=Path("unused")), method)
            for split in ("test_temporal", "test_individual"):
                method.predict(DataSplit(split, data.metadata, data.inputs))
        sampler.assert_called_once_with(data)
        self.assertEqual(grid.call_count, 2)
        for call in grid.call_args_list:
            self.assertFalse(call.kwargs["include_env"])
        for call in predict.call_args_list:
            self.assertIs(call.kwargs["sampler_state"], state)
            self.assertIs(call.kwargs["loader"], make_loader.return_value)
        for call in make_loader.call_args_list:
            self.assertFalse(call.kwargs["shuffle"])
            self.assertEqual(call.kwargs["batch_size"], 112)

    def test_prepared_rasters_reuses_wds_training_loader_and_keeps_evaluation_order(self):
        inputs = {
            "kind": "wds", "channel_indices": [2, 0],
            "cache_manifests": {
                split: {"cache_dir": Path(split), "manifest": {
                    "sample_identity": "point_id_start", "pixel_size_m": 100., "num_samples": 7,
                }} for split in ("train", "test_temporal")
            },
        }
        train = DataSplit("train", {"output_hw": (5, 5)}, inputs)
        loaders = [object(), object(), object()]
        with (
            patch.object(deepssf, "make_deepssf_wds_loader", side_effect=loaders) as make_loader,
            patch.object(deepssf, "build_deepssf_gpu_datasets", side_effect=AssertionError("GPU setup")),
        ):
            prepared = deepssf.PreparedRasters(train, batch_size=2, seed=7, device=torch.device("cpu"))
            self.assertIs(prepared.loader("train", shuffle=True), loaders[0])
            self.assertIs(prepared.loader("train", shuffle=True), loaders[0])
            self.assertIs(prepared.loader("train", shuffle=False), loaders[1])
            self.assertIs(prepared.loader("test_temporal", shuffle=False), loaders[2])
        self.assertEqual(prepared.steps_per_epoch, 4)
        self.assertEqual(prepared.pixel_size_m, 100.)
        self.assertEqual(prepared.channel_indices, [2, 0])
        self.assertEqual(make_loader.call_count, 3)
        self.assertGreater(make_loader.call_args_list[0].kwargs["shuffle_buffer"], 0)
        for call in make_loader.call_args_list[1:]:
            self.assertEqual(call.kwargs["shardshuffle"], 0)
            self.assertEqual(call.kwargs["shuffle_buffer"], 0)

    def test_issf_defers_prediction_support_and_reuses_training_features(self):
        train = DataSplit("train", {}, {"point_stores": {"train": {"manifest": object()}}})
        validation = DataSplit("test_temporal", {}, train.inputs)
        dataset = SimpleNamespace(c_env=2, include_time=False, n_individuals=0, plan=object())
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(torch.multiprocessing, "set_sharing_strategy") as sharing,
            patch.object(ssf, "step_candidate_dataset", return_value=dataset) as candidates,
            patch.object(ssf, "step_candidate_loader", return_value=[]),
            patch.object(ssf, "step_candidate_eval_loader", return_value=[]),
            patch.object(ssf, "fit_or_restore", return_value={
                "completed_steps": 2, "best_step": 1,
                "train_metrics": {}, "eval_metrics": {},
            }),
            patch.object(ssf, "training_sampler", return_value={"num_candidates": 10}) as sampler,
            patch.object(ssf, "grid_dataset", return_value=SimpleNamespace(output_hw=(5, 5))) as grid,
            patch.object(ssf, "make_grid_loader") as make_loader,
            patch.object(ssf.ssf_grid, "build_ssf_grid_artifact", return_value={}) as predict,
        ):
            method = ssf.linear_method(model_config={}, seed=0, hparams={
                "lr": .01, "weight_decay": 0., "max_steps": 2,
                "eval_every_steps": 1, "patience_evals": 2,
            })
            method.fit(train, validation, work_dir=Path(directory))
            sharing.assert_called_once_with("file_system")
            sampler.assert_not_called()
            self.assertFalse(hasattr(method, "runtime_"))
            method.predict(validation)
            method.predict(validation)
            method.predict(DataSplit("test_individual", {}, train.inputs))
            method.predict(train)
        self.assertEqual(candidates.call_count, 2)
        sampler.assert_called_once_with(train)
        self.assertEqual([call.args[0].split_key for call in grid.call_args_list],
                         ["test_temporal", "test_temporal", "test_individual", "train"])
        for call in predict.call_args_list:
            self.assertIs(call.kwargs["feature_adapter"], dataset)
            self.assertIs(call.kwargs["loader"], make_loader.return_value)
        for call in make_loader.call_args_list:
            self.assertFalse(call.kwargs["shuffle"])
            self.assertEqual(call.kwargs["batch_size"], 112)

    def test_runner_owns_saved_predictions_and_reuses_valid_files(self):
        validation = DataSplit("test_temporal", {}, {})
        prediction = {"prediction_kind": "grid", "point_id_start": torch.tensor([8]),
                      "scores": torch.zeros(1, 2, 2)}
        method = Mock()
        method.predict.return_value = prediction
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(run.evaluation_runner, "_evaluation_inputs", return_value={}),
        ):
            kwargs = dict(run_payload={}, run_dir=Path(directory))
            with patch.object(run.evaluation, "evaluate", return_value=([], {})) as score:
                run._predict_and_score(method, validation, **kwargs)
                run._predict_and_score(method, validation, **kwargs)
                self.assertEqual(score.call_count, 2)
            path = Path(directory) / "predictions/test_temporal.pt"
            torch.testing.assert_close(torch.load(path)["scores"], prediction["scores"])
            method.predict.assert_called_once_with(validation)
            with patch.object(run.evaluation, "evaluate", side_effect=ValueError("invalid")):
                with self.assertRaisesRegex(ValueError, "invalid"):
                    run._predict_and_score(method, validation, **kwargs)
            self.assertEqual(method.predict.call_count, 2)
            method.fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
