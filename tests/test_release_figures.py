import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

import export_baseline_scores as exporter
from movebench import paths
from movebench.bench import results as bench_results
from movebench.geometry import LOCAL_GEOMETRY
from visualizations import generate_final_two_row_latex_table as latex_table
from visualizations import plot_covariate_ablation as covariate_plot
from visualizations import plot_energy_scores_by_distance_group as energy_plot


class ReleaseFiguresTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.selections = [
            {"release": "1.0.0", "data_root": str(self.root / "data-a")},
            {"release": "1.1.0", "data_root": str(self.root / "data-a")},
            {"release": "1.0.0", "data_root": str(self.root / "data-b")},
            {"release": None, "data_root": str(self.root / "data-a")},
        ]
        self.citations_csv = self.root / "citations.csv"
        self.citations_csv.write_text("study_id,citation,species\nfixture,Citation,Animal\n")
        self.traits_csv = self.root / "traits.csv"
        self.traits_csv.write_text("study_species,study_species_original,group\nAnimal,Animal,Mammals\n")
        for index, (selection, distance) in enumerate(zip(self.selections, [.1, 1., 7., .05])):
            directory = paths.study_dir("fixture", release=selection["release"], root=selection["data_root"])
            directory.mkdir(parents=True)
            pd.DataFrame({
                "point_id": [1, 2], "individual-local-identifier": [f"{index:03}"] * 2,
                "timestamp": ["2020-01-01", "2020-01-02"],
                "location-lat": [0., 0.], "location-long": [0., distance],
            }).to_csv(directory / "trajectories.csv", index=False)
            if selection["release"] is not None:
                (directory.parent.parent / "release.yaml").write_text(yaml.safe_dump({
                    "release": selection["release"], "studies": ["fixture", "other"],
                    "status": "final",
                    "named_sets": {"mini": ["other" if index == 1 else "fixture"]},
                }))

    def test_trajectory_reads_and_averages_follow_the_selected_data(self):
        for index, selection in enumerate(self.selections):
            with self.subTest(selection=selection):
                groups = energy_plot.build_study_groups(self.citations_csv, self.traits_csv, **selection)
                self.assertEqual(groups["distance_bin"].tolist(), [["short", "medium", "long", "short"][index]])
                rows = []
                for method, score in [("baseline_nomove", 10.), ("issf_linear", index + 1.)]:
                    run_dir = self.root / "runs" / f"{index}-{method}"
                    metrics_dir = run_dir / "final_metrics/test_temporal"
                    metrics_dir.mkdir(parents=True)
                    pd.DataFrame({"point_id_start": [1, 2], "energy_score": [score, score]}).to_csv(
                        metrics_dir / "energy_by_step.csv.gz", index=False,
                    )
                    rows.append({
                        **selection, "study_id": "fixture", "method": method, "energy_score": score,
                        "run_dir": str(run_dir), "timescale": "1h", "split_key": "test_temporal",
                    })
                results = pd.DataFrame(rows)
                individuals = bench_results.load_individual_results(results)
                self.assertEqual(individuals["individual_id"].tolist(), [str(index)] * 2)
                counts = energy_plot.count_plot_individuals(
                    bench_results.count_study_individuals(individuals, baseline_method=energy_plot.NORMALIZE_BY),
                    groups,
                )
                self.assertEqual(counts["n_individuals"].tolist(), [1, 1])
                aggregate = energy_plot.aggregate_plot_results(results, groups)
                self.assertEqual(aggregate["normalized_energy_score_mean"].tolist(), [(index + 1) / 10] * 2)
        output = self.root / "energy"
        energy_plot.write_outputs(aggregate, counts, output)
        self.assertTrue(output.with_suffix(".png").is_file())
        self.assertTrue(output.with_suffix(".pdf").is_file())

    def test_covariate_plot_uses_the_release_mini_set_and_matching_baselines(self):
        for index, selection in enumerate(self.selections[:3]):
            rows = pd.DataFrame([
                {**selection, "study_id": study, "method": method, "energy_score": score,
                 "timescale": "1h", "split_key": "test_temporal", "covariate_set": "all",
                 "geometry": LOCAL_GEOMETRY}
                for study in ("fixture", "other")
                for method, score in [("baseline_nomove", 10.), ("issf_linear", index + 1.)]
            ])
            with self.subTest(selection=selection), patch.object(
                covariate_plot.bench_results, "load_results", return_value=rows,
            ) as load:
                results = covariate_plot.load_plot_results(data_selection=selection)
                self.assertEqual(set(results["study_id"]), {"other" if index == 1 else "fixture"})
                self.assertTrue(all(call.kwargs["data_selection"] == selection for call in load.call_args_list))
                aggregate = covariate_plot.aggregate_plot_results(results)
                self.assertEqual(aggregate["normalized_energy_score_mean"].tolist(), [(index + 1) / 10] * 2)
        with patch.object(covariate_plot.bench_results, "load_results", side_effect=[
            rows[rows["method"] == "issf_linear"],
            rows[rows["method"] == "baseline_nomove"].assign(release="1.1.0"),
        ]), self.assertRaisesRegex(ValueError, "Choose one release"):
            covariate_plot.load_plot_results()
        output = self.root / "covariates"
        covariate_plot.write_outputs(aggregate, output)
        self.assertTrue(output.with_suffix(".png").is_file())
        self.assertTrue(output.with_suffix(".pdf").is_file())

    def test_exported_scores_reproduce_local_plot_without_runs_or_trajectories(self):
        selection = self.selections[0]
        self.citations_csv.write_text(
            "study_id,citation,species\nfixture,Citation,Animal\nother,Other citation,Animal\n"
        )
        rows = []
        for study in ("fixture", "other"):
            directory = paths.study_dir(study, release=selection["release"], root=selection["data_root"])
            directory.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({
                "point_id": [1, 2, 3, 4, 5, 6],
                "individual-local-identifier": ["a", "a", "b", "stationary", "baseline_only", "c"],
                "timestamp": ["2020-01-01", "2020-01-02"] * 3,
                "location-lat": [0.] * 6,
                "location-long": [0., .1, 0., 0., 0., 0.],
            }).to_csv(directory / "trajectories.csv", index=False)
            for timescale in ("1h", "12h"):
                baseline = {1: 2., 2: 4., 3: 0. if timescale == "1h" else 6., 4: 0., 5: 8., 6: 8.}
                point_ids = [1, 2, 3, 4, 5] if timescale == "1h" else [1, 2, 3, 4, 5, 6]
                if study == "other":
                    point_ids = [1, 2, 4, 5]
                for method in ("baseline_nomove", "baseline_constvel", "issf_linear", "issf_mlp"):
                    selected = point_ids if method.startswith("baseline_") else [i for i in point_ids if i != 5]
                    scores = [baseline[i] if method == "baseline_nomove" else 1.2345678901234567 for i in selected]
                    run_key = f"{study}-{timescale}-{method}"
                    run_dir = self.root / "runs" / run_key
                    metrics_dir = run_dir / "final_metrics/test_temporal"
                    metrics_dir.mkdir(parents=True)
                    pd.DataFrame({"point_id_start": selected, "energy_score": scores}).to_csv(
                        metrics_dir / "energy_by_step.csv.gz", index=False,
                    )
                    rows.append({
                        **selection, "study_id": study, "method": method,
                        "timescale": timescale, "split_key": "test_temporal",
                        "covariate_set": "alphaearth_only", "method_variant": "", "seed": 0,
                        "geometry": LOCAL_GEOMETRY, "energy_score": sum(scores) / len(scores),
                        "accuracy": None, "calibration": None, "n_steps_scored": len(selected),
                        "n_steps_excluded_out_of_support": 1,
                        "experiment_name": "main_results", "experiment_names": ("main_results",),
                        "run_key": run_key, "run_id": run_key, "run_status": "completed", "run_dir": str(run_dir),
                    })
        raw = pd.DataFrame(rows)
        groups = energy_plot.build_study_groups(self.citations_csv, self.traits_csv, **selection)
        csv_path = Path(selection["data_root"]) / "releases/1.0.0/baseline_scores.csv"
        cache_path = self.root / "scores.cache.pkl"
        with (
            patch.object(bench_results, "load_results", return_value=raw),
            patch.object(exporter, "DEFAULT_CITATIONS_CSV", self.citations_csv),
            patch.object(exporter, "DEFAULT_TRAITS_CSV", self.traits_csv),
            patch.object(latex_table, "DEFAULT_CITATIONS_CSV", self.citations_csv),
        ):
            self.assertEqual(exporter.main([
                "--release", "1.0.0", "--data-root", selection["data_root"], "--output", str(csv_path),
            ]), 0)
            local_aggregate, local_counts = energy_plot.load_or_build_plot_data(
                self.citations_csv, self.traits_csv, cache_path, False,
                scores_source="local", data_selection=selection,
            )
            local_table = latex_table.build_table_lines(scores_source="local", data_selection=selection)
            original = csv_path.read_bytes()
            with self.assertRaises(FileExistsError):
                exporter.export_baseline_scores(**selection, output=csv_path)
            self.assertEqual(csv_path.read_bytes(), original)

        published = bench_results.load_release_results(**selection)
        self.assertEqual(set(published["method"]), set(raw["method"]))
        pd.testing.assert_series_equal(published["energy_score"], raw["energy_score"], check_exact=True)
        self.assertEqual(published["method_variant"].tolist(), [""] * len(raw))
        self.assertNotIn(str(self.root), csv_path.read_text())
        self.assertNotIn("run_dir", published)
        self.assertNotIn("data_root", published)
        pd.testing.assert_frame_equal(
            published[["study_id", *bench_results.BASELINE_GROUP_COLUMNS]].drop_duplicates().reset_index(drop=True),
            groups,
        )
        self.assertEqual(published.groupby("study_id")["n_individuals"].unique().apply(list).to_dict(),
                         {"fixture": [3], "other": [1]})
        self.assertEqual(local_counts["n_individuals"].tolist(), [4, 4])
        self.assertEqual(local_counts["n_studies"].tolist(), [2, 2])

        shutil.rmtree(self.root / "runs")
        studies_dir = Path(selection["data_root"]) / "releases/1.0.0/studies"
        with (
            patch.object(bench_results, "load_results", side_effect=AssertionError("local runs")),
            patch.object(bench_results, "load_individual_results", side_effect=AssertionError("per-step scores")),
            patch.object(energy_plot.bench_planning, "load_experiment", side_effect=AssertionError("current experiment")),
            patch.object(energy_plot, "build_study_groups", side_effect=AssertionError("local grouping")),
            patch.object(latex_table, "DEFAULT_CITATIONS_CSV", self.citations_csv),
        ):
            for installation in ("partial", "none"):
                with self.subTest(trajectories=installation):
                    if installation == "partial":
                        shutil.rmtree(studies_dir / "other")
                    else:
                        shutil.rmtree(studies_dir)
                        pd.to_pickle({
                            "data_selection": selection, "scores_source": "release",
                            "aggregate": pd.DataFrame(), "individual_counts": pd.DataFrame(),
                        }, cache_path)
                    aggregate, counts = energy_plot.load_or_build_plot_data(
                        self.root / "missing-citations.csv", self.root / "missing-traits.csv",
                        cache_path, False, data_selection=selection,
                    )
                    pd.testing.assert_frame_equal(aggregate, local_aggregate)
                    pd.testing.assert_frame_equal(counts, local_counts)
                    cached = pd.read_pickle(cache_path)
                    self.assertEqual(cached["scores_source"], "release")
                    self.assertEqual(cached["cache_version"], energy_plot.PLOT_CACHE_VERSION)
            output = self.root / "published-figure"
            with patch.object(sys, "argv", [
                "plot", "--release", "1.0.0", "--data-root", selection["data_root"],
                "--citations-csv", str(self.root / "missing-citations.csv"),
                "--traits-csv", str(self.root / "missing-traits.csv"), "--output-stem", str(output),
            ]):
                self.assertEqual(energy_plot.main(), 0)
            self.assertTrue(output.with_suffix(".png").is_file())
            self.assertTrue(output.with_suffix(".pdf").is_file())
            table_path = self.root / "published-table.tex"
            with patch.object(sys, "argv", [
                "table", "--release", "1.0.0", "--data-root", selection["data_root"], "--output", str(table_path),
            ]):
                latex_table.main()
            self.assertEqual(table_path.read_text(), "\n".join(local_table))
        with (
            patch.object(bench_results, "load_results", side_effect=RuntimeError("local selected")),
            patch.object(energy_plot, "build_study_groups", return_value=groups),
        ):
            with self.assertRaisesRegex(RuntimeError, "local selected"):
                energy_plot.load_or_build_plot_data(
                    self.citations_csv, self.traits_csv, cache_path, False,
                    scores_source="local", data_selection=selection,
                )

        published["release"] = "1.1.0"
        published.to_csv(csv_path, index=False)
        with self.assertRaisesRegex(ValueError, "release '1.0.0'"):
            bench_results.load_release_results(**selection)

    def test_release_scores_require_a_version_and_published_csv(self):
        with patch.object(bench_results, "load_results", side_effect=AssertionError("local fallback")):
            with self.assertRaisesRegex(ValueError, "require --release"):
                energy_plot.load_plot_results(data_selection=self.selections[3])
            with self.assertRaisesRegex(ValueError, "require --release"):
                bench_results.load_release_results(**self.selections[3])
            with self.assertRaises(FileNotFoundError):
                energy_plot.load_plot_results(data_selection=self.selections[0])

    def test_export_rejects_scored_studies_without_grouping_metadata(self):
        output = self.root / "scores.csv"
        raw = pd.DataFrame([{
            "study_id": "other", "method": "issf_linear", "geometry": LOCAL_GEOMETRY,
            "split_key": "test_temporal",
        }], columns=bench_results.RESULT_COLUMNS)
        with (
            patch.object(bench_results, "load_results", return_value=raw),
            patch.object(exporter, "DEFAULT_CITATIONS_CSV", self.citations_csv),
            patch.object(exporter, "DEFAULT_TRAITS_CSV", self.traits_csv),
        ):
            with self.assertRaisesRegex(ValueError, "Missing plot grouping metadata.*other"):
                exporter.export_baseline_scores(**self.selections[0], output=output)
        self.assertFalse(output.exists())

    def test_export_requires_final_release_and_completed_results(self):
        selection = self.selections[0]
        output = self.root / "scores.csv"
        with patch.object(bench_results, "load_results", return_value=bench_results.empty_results_df()):
            with self.assertRaisesRegex(ValueError, "No completed"):
                exporter.export_baseline_scores(**selection, output=output)
        definition_path = Path(selection["data_root"]) / "releases/1.0.0/release.yaml"
        definition = yaml.safe_load(definition_path.read_text())
        definition["status"] = "draft"
        definition_path.write_text(yaml.safe_dump(definition))
        with self.assertRaisesRegex(ValueError, "final release"):
            exporter.export_baseline_scores(**selection, output=output)
        self.assertFalse(output.exists())

    def test_table_cli_passes_data_options_and_preserves_the_table_layout(self):
        citations = self.root / "citations.csv"
        citations.write_text(
            "study_id,citation,species\nfixture,Citation,Animal\n"
            "other,Pending study,Animal\noutside,Outside release,Animal\n"
        )
        module = self.root / "experiment.py"
        module.write_text("EXPERIMENT = " + repr({"name": "main_results", **self.selections[0]}))
        output = self.root / "table.tex"
        rows = pd.DataFrame([{
            "study_id": "fixture", "method": "baseline_nomove", "energy_score": 1.25,
            "timescale": "1h", "split_key": "test_temporal", "n_steps_scored": 2,
        }])
        for options, expected in (
            ([], self.selections[0]),
            (["--release", "1.1.0"], self.selections[1]),
            (["--data-root", self.selections[2]["data_root"]], self.selections[2]),
            (["--unversioned"], self.selections[3]),
        ):
            with (
                self.subTest(options=options),
                patch.object(sys, "argv", ["table", "--scores-source", "local", "--output", str(output), *options]),
                patch.object(energy_plot, "MAIN_RESULTS_EXPERIMENT", module),
                patch.object(latex_table, "DEFAULT_CITATIONS_CSV", citations),
                patch.object(latex_table, "load_plot_results", return_value=rows) as load,
            ):
                latex_table.main()
                load.assert_called_once_with(scores_source="local", data_selection=expected)
                table = output.read_text()
                self.assertIn("Citation", table)
                self.assertIn("don't move & 1.25 & --", table)
                self.assertIn("Pending study", table)
                self.assertIn("don't move & -- & --", table)
                self.assertEqual("Outside release" in table, expected["release"] is None)
                self.assertIn(r"\begin{longtable}", table)


if __name__ == "__main__":
    unittest.main()
