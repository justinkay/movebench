import hashlib
import json
import tempfile
import unittest
import warnings
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from movebench import ssf_grid, trajectories
from movebench.features import points
from movebench.features.config import SamplerConfig
from movebench.layers.config import FixedStepSpec
from movebench.trajectories import (
    INDIVIDUAL_COL,
    SET_COL,
    IntervalGapCutoffs,
    IntervalStepSupport,
    fit_train_step_support,
    load_trajectories_csv,
    read_prepared_steps,
    select_step_starts_with_support,
    write_prepared_steps,
)


class PreparedStepsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.study_dir = Path(directory.name)
        self.raw_path = self.study_dir / "trajectories.csv"
        raw = pd.DataFrame(
            {
                "point_id": [80, 20, 70, 10, 60, 30, 50, 40, 90],
                "timestamp": (
                    pd.date_range("2020-01-01T00:00:00.123456789Z", periods=9, freq="h")
                    + pd.to_timedelta(np.arange(9), unit="ns")
                ),
                INDIVIDUAL_COL: ["animal"] * 9,
                "location-long": [0, 0.001, 0.003, 0.006, 0.007, 0.008, 0.009, 0.010, 0.011],
                "location-lat": [0.0] * 9,
                SET_COL: ["train"] * 4 + ["test_temporal"] * 4 + ["test_individual"],
            }
        )
        raw.to_csv(self.raw_path, index=False)
        self.raw_bytes = self.raw_path.read_bytes()
        self.raw = load_trajectories_csv(self.raw_path)
        self.manifest = {
            "study_id": "fixture",
            "trajectories": {"file": "trajectories.csv"},
        }
        (self.study_dir / "manifest.json").write_text(json.dumps(self.manifest))
        self.step = FixedStepSpec(3600, 2.0, 0.95, 0.99, 0.999)
        self.support, self.train_steps = fit_train_step_support(
            self.raw, step_spec=self.step
        )
        self.splits = ["train", "test_temporal"]
        self.steps = select_step_starts_with_support(
            self.raw[self.raw[SET_COL].isin(self.splits)].copy(),
            step_time_s=self.step.step_time_s,
            gap_q=self.step.gap_q,
            support=self.support,
        )
        self.sampler, self.state, sampler_hash = points.build_train_sampler(
            self.train_steps,
            sampler_config=SamplerConfig("empirical", 16, 7),
            step_spec=self.step,
            max_step_len_m_train=self.support.max_step_length_m,
        )
        self.write_args = dict(
            timescale="1h",
            steps=self.steps,
            support=self.support,
            step_spec=self.step,
            selected_splits=self.splits,
            sampler=points.serialize_sampler_state(self.sampler, self.state),
            sampler_hash=sampler_hash,
            rasters_hash="fixture-rasters",
        )
        self.record = self._write_steps()

    def _write_steps(self, **changes):
        args = {**self.write_args, **changes}
        record = write_prepared_steps(self.study_dir, **args)
        manifest_path = self.study_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.setdefault("preparation", {})[args["timescale"]] = record
        manifest_path.write_text(json.dumps(manifest))
        return record

    def test_round_trip_preserves_preparation_without_selecting_or_fitting(self):
        with (
            patch.object(trajectories, "select_step_starts", side_effect=AssertionError),
            patch.object(
                trajectories, "fit_interval_step_support", side_effect=AssertionError
            ),
            patch.object(points, "build_train_sampler", side_effect=AssertionError),
        ):
            steps, support, record = read_prepared_steps(self.study_dir, timescale="1h")
            state = points.restore_sampler_state(record["sampler"])

        pd.testing.assert_frame_equal(steps, self.steps, check_exact=True)
        self.assertEqual(support, self.support)
        self.assertEqual(record, self.record)
        self.assertEqual(record["step_spec"], asdict(self.step))
        self.assertEqual(record["split_counts"], {"train": 2, "test_temporal": 3})
        self.assertEqual(
            record["examples_sha256"],
            hashlib.sha256((self.study_dir / "steps-1h.csv").read_bytes()).hexdigest(),
        )
        self.assertEqual(self.raw_path.read_bytes(), self.raw_bytes)
        manifest = json.loads((self.study_dir / "manifest.json").read_text())
        for key, value in self.manifest.items():
            self.assertEqual(manifest[key], value)

        self.assertEqual(self.train_steps["point_id_start"].tolist(), [20])
        self.assertEqual(steps["point_id_start"].tolist(), [20, 10, 60, 30, 50])
        # Sampler draws come from train-only fitting, not the two saved train rows.
        self.assertEqual(record["sampler"]["n_valid_lengths_train"], 1)
        for key in ("valid_lengths", "valid_turns"):
            np.testing.assert_array_equal(state[key], self.state[key])
        for before, after in zip(
            points._sample_pseudo_steps(self.state, 20),
            points._sample_pseudo_steps(state, 20),
        ):
            np.testing.assert_array_equal(after, before)

    def test_split_reads_filter_the_saved_combined_selection(self):
        for splits, expected_ids in [
            (["train"], [20, 10]),
            (["test-temporal"], [60, 30, 50]),
            (["test_individual"], []),
        ]:
            with self.subTest(splits=splits):
                steps, support, record = read_prepared_steps(
                    self.study_dir, timescale="1h", splits=splits
                )
                self.assertEqual(steps["point_id_start"].tolist(), expected_ids)
                pd.testing.assert_frame_equal(
                    steps,
                    self.steps[self.steps["point_id_start"].isin(expected_ids)],
                    check_exact=True,
                )
                self.assertEqual(support, self.support)
                self.assertEqual(record, self.record)

    def test_support_keeps_numeric_and_string_keys_and_nanoseconds(self):
        for fallback in (None, pd.Timedelta(5000000000003, unit="ns")):
            with self.subTest(fallback=fallback):
                support = IntervalStepSupport(
                    gap_cutoffs=IntervalGapCutoffs(
                        per_individual={
                            np.int64(7): pd.Timedelta(3600000000001, unit="ns"),
                            "7": pd.Timedelta(7200000000002, unit="ns"),
                        },
                        fallback=fallback,
                    ),
                    max_step_length_m=np.nextafter(
                        self.support.max_step_length_m, np.inf
                    ),
                )
                self._write_steps(support=support, timescale="12h")
                _, restored, _ = read_prepared_steps(self.study_dir, timescale="12h")
                self.assertEqual(restored, support)
                self.assertEqual(list(restored.gap_cutoffs.per_individual), [7, "7"])
                # Writing another interval must preserve the first preparation record.
                _, original, record = read_prepared_steps(self.study_dir, timescale="1h")
                self.assertEqual(original, self.support)
                self.assertEqual(record, self.record)

    def test_ids_preserve_precision_and_animal_text_without_original_csv(self):
        self.raw_path.unlink()
        for animal, expected_id in ((np.int64(1234), "1234"), ("007", "007")):
            with self.subTest(animal=animal):
                steps = self.steps.copy()
                steps["point_id_start"] += 2**53
                steps["point_id_end"] += 2**53
                steps[INDIVIDUAL_COL] = animal
                self._write_steps(steps=steps)
                restored, _, _ = read_prepared_steps(self.study_dir, timescale="1h")
                steps[INDIVIDUAL_COL] = expected_id
                pd.testing.assert_frame_equal(restored, steps, check_exact=True)

    def test_saved_sampler_reproduces_draws_and_candidates(self):
        lengths = [100.12345678901235, 120.0, 75.0, 165.0, 150.0]
        turns = [-0.5, -0.1, 0.0, 0.25, 0.9]
        request = points._build_step_requests(self.steps)[0]
        for kind, fit_lengths, fit_turns in [
            ("parametric", lengths, turns),
            ("empirical", lengths, turns),
            ("parametric", lengths[:1], turns[:1]),
        ]:
            with self.subTest(kind=kind, count=len(fit_lengths)):
                # scipy warns before the existing one-length fit falls back to draws.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    sampler, state, sampler_hash = points.build_train_sampler(
                        pd.DataFrame(
                            {"step_length_m": fit_lengths, "turn_angle_rad": fit_turns}
                        ),
                        sampler_config=SamplerConfig(kind, 16, 7),
                        step_spec=self.step,
                        max_step_len_m_train=self.support.max_step_length_m,
                    )
                saved = points.serialize_sampler_state(sampler, state)
                self.assertNotIn("empirical_lengths_m", sampler)
                self.assertNotIn("empirical_turns_rad", sampler)
                self.assertEqual("empirical_lengths_m" in saved, not state["gamma_used"])
                self.assertEqual("empirical_turns_rad" in saved, not state["vonmises_used"])
                if kind == "parametric":
                    self.assertEqual(state["gamma_used"], len(fit_lengths) > 1)
                    self.assertTrue(state["vonmises_used"])
                self._write_steps(sampler=saved, sampler_hash=sampler_hash)
                with (
                    patch.object(points.stats.gamma, "fit", side_effect=AssertionError),
                    patch.object(points.stats.vonmises, "fit", side_effect=AssertionError),
                ):
                    _, _, record = read_prepared_steps(self.study_dir, timescale="1h")
                    restored = points.restore_sampler_state(record["sampler"])
                for before, after in zip(
                    points._sample_pseudo_steps(state, request.point_id_start),
                    points._sample_pseudo_steps(restored, request.point_id_start),
                ):
                    np.testing.assert_array_equal(after, before)
                before = points._compute_candidates(request, sampler_state=state)
                after = points._compute_candidates(request, sampler_state=restored)
                for field in (
                    "lons", "lats", "x_m", "y_m", "step_lengths_m", "turn_angles_rad"
                ):
                    np.testing.assert_array_equal(
                        getattr(after, field), getattr(before, field)
                    )
                self.assertEqual(after.bounds_4326_parts, before.bounds_4326_parts)

    def test_grid_replay_keeps_caller_point_store_values(self):
        lengths = np.array([100.12345678901235, 200.98765432109876])
        turns = np.array([0.12345678901234568, -0.9876543210987654])
        saved = {
            **self.sampler,
            "empirical_lengths_m": lengths.tolist(),
            "empirical_turns_rad": turns.tolist(),
        }
        caller_lengths = lengths.astype(np.float32)
        caller_turns = turns.astype(np.float32)
        restored = ssf_grid._replay_sampler_state(
            train_manifest=SimpleNamespace(sampler=saved),
            step_lengths_m=caller_lengths,
            turn_angles_rad=caller_turns,
        )
        np.testing.assert_array_equal(
            restored["valid_lengths"], caller_lengths.astype(np.float64)
        )
        np.testing.assert_array_equal(
            restored["valid_turns"], caller_turns.astype(np.float64)
        )
        self.assertFalse(np.array_equal(restored["valid_lengths"], lengths))
        self.assertFalse(np.array_equal(restored["valid_turns"], turns))


if __name__ == "__main__":
    unittest.main()
