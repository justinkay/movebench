from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import pandas as pd

import plot_energy_scores_by_distance_group as plot
from movebench import paths
from movebench.bench import results as bench_results

DEFAULT_RESULTS_DIR = (
    paths.data_root() / "results/bench/cross_population/f4a30a0bda56e223"
)
DEFAULT_OUTPUT_STEM = plot.DEFAULT_OUTPUT_STEM.with_name(
    "cross_population_energy_scores_by_distance_group"
)
STUDY_KEYS = ["study_id", "timescale", "split_key"]
CROSS_POPULATION_PANEL_ORDER = [
    panel for panel in plot.PANEL_ORDER if panel != "reptiles_all"
]
EXCLUDED_STUDY_PAIRS = {
    frozenset(
        {
            "bastillerousseau_12f99da9_chelonoidis_hoodensis",
            "bastillerousseau_9eaf99f2_chelonoidis_hoodensis",
        }
    ),
    frozenset(
        {
            "bildstein_3e431f5b_cathartes_aura",
            "bildstein_b6a0d056",
        }
    ),
    frozenset(
        {
            "buitendijk_8318572a_branta_leucopsis",
            "kolzsch_a61cb8c5_branta_leucopsis",
        }
    ),
    frozenset(
        {
            "spiegel_5935dd02_gyps_africanus",
            "spiegel_77b4dd70_gyps_africanus",
        }
    ),
}


def build_plot_data(
    results_dir: Path,
    study_groups: pd.DataFrame,
    *,
    data_selection: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = pd.read_csv(results_dir / "pair_results.csv")
    pairs = pairs.loc[
        [
            frozenset(pair) not in EXCLUDED_STUDY_PAIRS
            for pair in zip(pairs["source_study"], pairs["target_study"])
        ]
    ].rename(
        columns={"target_study": "study_id"},
    )
    pairs["method"] = pairs["method"].replace({"crw": "baseline_randomwalk"})
    # Each target study contributes once, averaging its available source models.
    cross_results = pairs.groupby(
        [*STUDY_KEYS, "method"], as_index=False
    )["energy_score"].mean()

    within_results = bench_results.load_results(
        "main_results", experiment_module_path=plot.MAIN_RESULTS_EXPERIMENT,
        data_selection=data_selection,
    )
    within_results = within_results[
        within_results["method"].isin(
            [plot.NORMALIZE_BY, *cross_results["method"].unique()]
        )
        & (within_results["geometry"] == plot.LOCAL_GEOMETRY)
    ].merge(pairs[STUDY_KEYS].drop_duplicates(), on=STUDY_KEYS, validate="many_to_one")
    baselines = within_results[within_results["method"] == plot.NORMALIZE_BY]
    within_aggregate = plot.aggregate_plot_results(
        within_results, study_groups
    ).assign(split_label="Within-population")
    cross_aggregate = plot.aggregate_plot_results(
        pd.concat([cross_results, baselines], ignore_index=True),
        study_groups,
    ).assign(split_key="cross_population", split_label="Cross-population")

    within_individuals = bench_results.load_individual_results(within_results)
    within_counts = plot.count_plot_individuals(
        bench_results.count_study_individuals(within_individuals, baseline_method=plot.NORMALIZE_BY),
        study_groups,
    )
    individual_rows = [
        within_individuals[within_individuals["method"] == plot.NORMALIZE_BY]
    ]
    crw_pairs = pairs[pairs["method"] == "baseline_randomwalk"]
    for study_id, study_pairs in crw_pairs.groupby("study_id"):
        trajectory_index = pd.read_csv(
            paths.study_dir(
                study_id, release=data_selection["release"], root=data_selection["data_root"]
            ) / "trajectories.csv",
            usecols=["point_id", plot.INDIVIDUAL_COL],
        ).rename(
            columns={
                "point_id": "point_id_start",
                plot.INDIVIDUAL_COL: "individual_id",
            }
        )
        trajectory_index["point_id_start"] = trajectory_index["point_id_start"].astype(
            int
        )
        trajectory_index["individual_id"] = trajectory_index["individual_id"].astype(
            str
        )
        # All three models score the same target steps in each saved pair.
        for pair in study_pairs.itertuples(index=False):
            energy = pd.read_csv(
                results_dir / "runs" / pair.task_key / "energy_by_step.csv.gz",
                usecols=["point_id_start", "energy_score"],
            )
            energy["point_id_start"] = energy["point_id_start"].astype(int)
            grouped = (
                energy.merge(
                    trajectory_index,
                    on="point_id_start",
                    how="left",
                    validate="many_to_one",
                )
                .groupby("individual_id", as_index=False, sort=False)["energy_score"]
                .mean()
            )
            individual_rows.append(
                grouped.assign(
                    study_id=study_id,
                    timescale=pair.timescale,
                    split_key=pair.split_key,
                    method=pair.method,
                )
            )
    cross_counts = plot.count_plot_individuals(
        bench_results.count_study_individuals(
            pd.concat(individual_rows, ignore_index=True), baseline_method=plot.NORMALIZE_BY
        ),
        study_groups,
    ).assign(split_key="cross_population")
    aggregate = pd.concat([within_aggregate, cross_aggregate], ignore_index=True).assign(
        evaluation_split_key="test_individual"
    )
    individual_counts = pd.concat([within_counts, cross_counts], ignore_index=True)
    return aggregate, individual_counts


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare within- and cross-population energy scores by distance group."
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT_STEM)
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)
    cache_path = args.output_stem.with_suffix(".cache.pkl")
    if cache_path.exists() and not args.refresh_cache:
        cached = pd.read_pickle(cache_path)
        aggregate, individual_counts = cached["aggregate"], cached["individual_counts"]
    else:
        experiment = plot.bench_planning.load_experiment(plot.MAIN_RESULTS_EXPERIMENT)
        selection = plot.bench_planning.experiment_data_selection([experiment])
        study_groups = plot.build_study_groups(
            plot.DEFAULT_CITATIONS_CSV, plot.DEFAULT_TRAITS_CSV, **selection
        )
        aggregate, individual_counts = build_plot_data(
            args.results_dir, study_groups, data_selection=selection
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(
            {"aggregate": aggregate, "individual_counts": individual_counts}, cache_path
        )
    plot.write_outputs(
        aggregate,
        individual_counts,
        args.output_stem,
        title=(
            r"$\bf{Cross‐population~comparison:}$ Energy score ($\downarrow$) "
            "on other studies of the same species"
        ),
        auto_ylim=True,
        panel_order=CROSS_POPULATION_PANEL_ORDER,
        show_study_counts=True,
    )
    print(args.output_stem.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
