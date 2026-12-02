from __future__ import annotations

import argparse
from pathlib import Path

from movebench.bench import results as bench_results
from movebench.release import load_release
from visualizations.plot_energy_scores_by_distance_group import (
    DEFAULT_CITATIONS_CSV,
    DEFAULT_TRAITS_CSV,
    MAIN_RESULTS_EXPERIMENT,
    NORMALIZE_BY,
    build_study_groups,
    filter_plot_results,
)


def export_baseline_scores(
    *, release: str, output: str | Path, data_root: str | Path | None = None
) -> Path:
    """Snapshot main-results scores, animal counts, and study grouping metadata."""
    _, definition = load_release(release, data_root=data_root)
    if definition["status"] != "final":
        raise ValueError("Choose a final release to export baseline scores.")
    results = bench_results.load_results(
        "main_results", experiment_module_path=MAIN_RESULTS_EXPERIMENT,
        data_selection={"release": release, "data_root": data_root},
    )
    plot_results = filter_plot_results(results)
    if plot_results.empty:
        raise ValueError(f"No completed main-results scores for release {release!r}.")
    groups = build_study_groups(
        DEFAULT_CITATIONS_CSV, DEFAULT_TRAITS_CSV, release=release, data_root=data_root
    )
    missing = sorted(set(plot_results["study_id"]) - set(groups["study_id"]))
    if missing:
        raise ValueError(f"Missing plot grouping metadata for scored studies: {', '.join(missing)}")
    counts = bench_results.count_study_individuals(
        bench_results.load_individual_results(plot_results), baseline_method=NORMALIZE_BY
    )
    results = results.merge(
        counts, on=["study_id", "split_key"], how="left", validate="many_to_one"
    ).merge(groups, on="study_id", how="left", validate="many_to_one")
    results["n_individuals"] = results["n_individuals"].fillna(0).astype(int)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results[bench_results.BASELINE_SCORE_COLUMNS].to_csv(output, index=False, mode="x")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the official baseline score table for a release.")
    parser.add_argument("--release", required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = export_baseline_scores(
        release=args.release, data_root=args.data_root, output=args.output
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
