from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import movebench.bench.config as bench_config
import movebench.bench.planning as bench_planning
import movebench.bench.run_state as bench_run_state
from movebench import paths
from movebench.release import load_release
from movebench.trajectories import INDIVIDUAL_COL

TIMESCALE_ORDER = list(bench_config.TIMESCALES.keys())
RESULT_COLUMNS = [
    "experiment_name",
    "experiment_names",
    "run_key",
    "run_id",
    "run_status",
    "run_dir",
    "release",
    "data_root",
    "study_id",
    "timescale",
    "method",
    "method_variant",
    "covariate_set",
    "seed",
    "geometry",
    "split_key",
    "energy_score",
    "accuracy",
    "calibration",
    "n_steps_scored",
    "n_steps_excluded_out_of_support",
]
BASELINE_GROUP_COLUMNS = [
    "study_species",
    "high_level_group",
    "median_max_displacement_km",
    "distance_bin",
    "panel",
]
BASELINE_SCORE_COLUMNS = [
    name for name in RESULT_COLUMNS
    if name not in {
        "experiment_name", "experiment_names", "run_id", "run_status", "run_dir", "data_root",
    }
] + ["n_individuals", *BASELINE_GROUP_COLUMNS]


def load_release_results(
    *, release: str | None, data_root: str | Path | None = None
) -> pd.DataFrame:
    """Read the published score table without consulting local benchmark runs."""
    if release is None:
        raise ValueError("Release scores require --release; use --scores-source local for unversioned data.")
    directory, _ = load_release(release, data_root=data_root)
    results = pd.read_csv(
        directory / "baseline_scores.csv",
        dtype={"release": str, "study_id": str},
        float_precision="round_trip",
    )[BASELINE_SCORE_COLUMNS]
    if results.empty or not results["release"].eq(release).all():
        raise ValueError(f"baseline_scores.csv must contain scores for release {release!r}.")
    results["method_variant"] = results["method_variant"].fillna("")
    return results


def load_individual_results(raw_results: pd.DataFrame) -> pd.DataFrame:
    """Read per-animal means from local per-step scores and release trajectories."""
    trajectory_indexes: dict[str, pd.DataFrame] = {}
    rows: list[pd.DataFrame] = []

    for result in raw_results.itertuples(index=False):
        study_id = str(result.study_id)
        if study_id not in trajectory_indexes:
            trajectory_index = pd.read_csv(
                paths.study_dir(study_id, release=result.release, root=result.data_root)
                / "trajectories.csv",
                usecols=["point_id", INDIVIDUAL_COL],
            ).rename(
                columns={
                    "point_id": "point_id_start",
                    INDIVIDUAL_COL: "individual_id",
                }
            )
            trajectory_index["point_id_start"] = trajectory_index["point_id_start"].astype(int)
            trajectory_index["individual_id"] = trajectory_index["individual_id"].astype(str)
            trajectory_indexes[study_id] = trajectory_index

        energy = pd.read_csv(
            Path(result.run_dir) / "final_metrics" / str(result.split_key) / "energy_by_step.csv.gz",
            usecols=["point_id_start", "energy_score"],
        )
        energy["point_id_start"] = energy["point_id_start"].astype(int)
        grouped = (
            energy.merge(
                trajectory_indexes[study_id],
                on="point_id_start",
                how="left",
                validate="many_to_one",
            )
            .groupby("individual_id", as_index=False, sort=False)["energy_score"]
            .mean()
        )
        rows.append(grouped.assign(
            study_id=study_id, timescale=result.timescale,
            split_key=result.split_key, method=result.method,
        ))

    return pd.concat(rows, ignore_index=True)


def count_study_individuals(
    individual_results: pd.DataFrame, *, baseline_method: str
) -> pd.DataFrame:
    """Count eligible animals once per study/split across methods and timescales."""
    normalized = normalize_results(
        individual_results,
        baseline_method=baseline_method,
        by=["study_id", "timescale", "split_key", "individual_id"],
    )
    return normalized.groupby(["study_id", "split_key"], as_index=False).agg(
        n_individuals=("individual_id", "nunique"),
    )


def empty_results_df() -> pd.DataFrame:
    return pd.DataFrame(columns=RESULT_COLUMNS)


def planned_run_index(
    expanded_experiments: list[dict[str, object]] | None = None,
) -> dict[str, dict[str, object]]:
    expanded_experiments = (
        bench_planning.expanded_checked_in_experiments()
        if expanded_experiments is None
        else expanded_experiments
    )
    planned: dict[str, dict[str, object]] = {}
    for entry in expanded_experiments:
        experiment_name = str(dict(entry.get("experiment", {})).get("name", ""))
        for run in entry.get("runs", []):
            run_payload = dict(run)
            run_key = str(run_payload["run_key"])
            if run_key not in planned:
                planned[run_key] = {
                    **run_payload,
                    "experiment_names": [experiment_name],
                }
            elif experiment_name not in planned[run_key]["experiment_names"]:
                planned[run_key]["experiment_names"].append(experiment_name)
    return planned


def _sort_results_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    order = {value: index for index, value in enumerate(TIMESCALE_ORDER)}
    df = df.assign(
        _timescale_order=df["timescale"].map(
            lambda value: order.get(str(value), len(order))
        )
    )
    return (
        df.sort_values(
            [
                "study_id",
                "split_key",
                "_timescale_order",
                "method",
                "method_variant",
                "covariate_set",
                "run_key",
            ]
        )
        .drop(columns="_timescale_order")
        .reset_index(drop=True)
    )


def load_results(
    experiment_names: str | list[str] | tuple[str, ...] | None = None,
    *,
    experiment_module_path: str | Path | None = None,
    latest_run_records: dict[str, dict[str, object]] | None = None,
    expanded_experiments: list[dict[str, object]] | None = None,
    data_selection: dict[str, object] | None = None,
) -> pd.DataFrame:
    """Load one row per completed planned run and evaluation split."""
    if expanded_experiments is not None and data_selection:
        raise ValueError(
            "Pass either expanded_experiments or data_selection, not both."
        )
    if expanded_experiments is None and experiment_module_path is not None:
        module_path = str(Path(experiment_module_path).resolve())
        experiment = bench_planning.load_experiment(module_path, data_selection=data_selection)
        expanded_experiments = [
            {
                "module_path": module_path,
                "experiment": experiment,
                "runs": bench_planning.expand_experiment(experiment),
            }
        ]
    elif expanded_experiments is not None and experiment_module_path is not None:
        module_path = Path(experiment_module_path).resolve()
        expanded_experiments = [
            entry
            for entry in expanded_experiments
            if Path(str(entry["module_path"])).resolve() == module_path
        ]
    if experiment_names is None:
        if experiment_module_path is None:
            raise ValueError("Pass experiment_names or experiment_module_path.")
        experiment_names = [
            str(entry["experiment"]["name"]) for entry in expanded_experiments
        ]
    names = (
        [str(experiment_names)]
        if isinstance(experiment_names, str)
        else [str(name) for name in experiment_names]
    )
    wanted = set(names)
    if expanded_experiments is None:
        expanded_experiments = bench_planning.expanded_checked_in_experiments(
            experiments_override=names, data_selection=data_selection
        )
    planned_runs = {
        run_key: run
        for run_key, run in planned_run_index(expanded_experiments).items()
        if wanted.intersection(run["experiment_names"])
    }
    if not planned_runs:
        return empty_results_df()
    bench_planning.experiment_data_selection(list(planned_runs.values()))
    if latest_run_records is None:
        latest_run_records = bench_run_state.load_run_records(
            list(planned_runs)
        )

    rows: list[dict[str, object]] = []
    for run_key, planned_run in planned_runs.items():
        latest = dict(latest_run_records.get(run_key, {}))
        if str(latest.get("status", "")) != "completed":
            continue
        metrics = dict(latest.get("metrics", {}))
        experiment_names = tuple(
            str(name) for name in planned_run["experiment_names"]
        )
        matched_experiments = tuple(
            name for name in names if name in planned_run["experiment_names"]
        )
        for split_key in planned_run.get("evaluation_split_keys", []):
            split_key = str(split_key)
            split_summary = metrics.get(split_key, {})
            energy_score = split_summary.get("energy_score")
            if energy_score is None:
                continue
            accuracy = split_summary.get("accuracy")
            calibration = split_summary.get("calibration")
            n_steps_scored = split_summary.get("n_steps_scored")
            n_steps_excluded = split_summary.get(
                "n_steps_excluded_out_of_support"
            )
            rows.append(
                {
                    "experiment_name": matched_experiments[0],
                    "experiment_names": experiment_names,
                    "run_key": run_key,
                    "run_id": run_key,
                    "run_status": "completed",
                    "run_dir": str(bench_run_state.run_dir(run_key)),
                    "release": planned_run["release"],
                    "data_root": planned_run["data_root"],
                    "study_id": str(planned_run["study_id"]),
                    "timescale": str(planned_run["timescale"]),
                    "method": str(planned_run["method"]),
                    "method_variant": str(planned_run.get("method_variant", "")),
                    "covariate_set": str(planned_run["covariate_set"]),
                    "seed": int(planned_run.get("seed", 0)),
                    "geometry": str(planned_run.get("geometry", "")),
                    "split_key": split_key,
                    "energy_score": float(energy_score),
                    "accuracy": np.nan if accuracy is None else float(accuracy),
                    "calibration": (
                        np.nan if calibration is None else float(calibration)
                    ),
                    "n_steps_scored": (
                        np.nan if n_steps_scored is None else float(n_steps_scored)
                    ),
                    "n_steps_excluded_out_of_support": (
                        np.nan if n_steps_excluded is None else float(n_steps_excluded)
                    ),
                }
            )
    if not rows:
        return empty_results_df()
    return _sort_results_df(pd.DataFrame.from_records(rows, columns=RESULT_COLUMNS))


def normalize_results(
    results: pd.DataFrame,
    *,
    baseline_method: str,
    by: list[str],
    value: str = "energy_score",
) -> pd.DataFrame:
    """Normalize each non-baseline row by its matching baseline value."""
    baseline_value = f"baseline_{value}"
    normalized_value = f"normalized_{value}"
    baseline = results.loc[
        results["method"] == baseline_method,
        [*by, value],
    ].rename(columns={value: baseline_value})
    normalized = results[results["method"] != baseline_method].merge(
        baseline,
        on=by,
        how="inner",
        validate="many_to_one",
    )
    normalized = normalized[normalized[baseline_value] > 0].copy()
    normalized[normalized_value] = normalized[value] / normalized[baseline_value]
    return normalized


def aggregate_results(
    results: pd.DataFrame,
    *,
    by: list[str],
    value: str = "normalized_energy_score",
) -> pd.DataFrame:
    """Compute equal-study summary statistics for the requested groups."""
    study_by = list(dict.fromkeys([*by, "study_id"]))
    if results.duplicated(study_by).any():
        raise ValueError(f"Multiple result rows for {study_by}")
    mean_col = f"{value}_mean"
    std_col = f"{value}_std"
    sem_col = f"{value}_sem"
    aggregate = results.groupby(by, as_index=False).agg(
        **{
            mean_col: (value, "mean"),
            std_col: (value, "std"),
            "n_studies": ("study_id", "nunique"),
        }
    )
    aggregate[sem_col] = aggregate[std_col].fillna(0.0) / np.sqrt(
        aggregate["n_studies"]
    )
    return aggregate
