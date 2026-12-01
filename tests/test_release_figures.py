import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

from movebench import paths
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
                individuals = energy_plot.load_individual_results(results)
                self.assertEqual(individuals["individual_id"].tolist(), [str(index)] * 2)
                counts = energy_plot.count_plot_individuals(individuals, groups)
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
                patch.object(sys, "argv", ["table", "--output", str(output), *options]),
                patch.object(latex_table, "MAIN_RESULTS_EXPERIMENT", module),
                patch.object(latex_table, "DEFAULT_CITATIONS_CSV", citations),
                patch.object(latex_table, "load_plot_results", return_value=rows) as load,
            ):
                latex_table.main()
                load.assert_called_once_with(data_selection=expected)
                table = output.read_text()
                self.assertIn("Citation", table)
                self.assertIn("don't move & 1.25 & --", table)
                self.assertIn("Pending study", table)
                self.assertIn("don't move & -- & --", table)
                self.assertEqual("Outside release" in table, expected["release"] is None)
                self.assertIn(r"\begin{longtable}", table)


if __name__ == "__main__":
    unittest.main()
