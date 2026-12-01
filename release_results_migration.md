# Existing benchmark results and release 1.0.0

The maintainer confirmed that the existing benchmark results used
`/archive/vision/beery/movebench` and that these data represent v1.0.0. The data
now live under `/archive/vision/beery/movebench/releases/1.0.0/`. On December 1,
2026, the migration created 6,518 new result folders with updated records and
kept all 7,019 original run folders intact.

`migrate_bench_results.py` is a one-time maintainer script. It has two commands:
`plan` writes a report without changing results, and `apply` uses a reviewed
report to update eligible results. It does not move the underlying study data.

## Reviewed mapping

The full report is in `results/maintenance/release-1.0.0-migration.json`. It is a
local artifact, outside Git. The December 1, 2026 mapping contains:

| Finding | Runs |
| --- | ---: |
| Completed runs migrated | 6,518 |
| Duplicate baseline runs with an extra empty test group | 26 |
| Baseline runs with no test examples | 14 |
| Failed or interrupted records without a job marker | 311 |
| Records with missing or unreadable training summaries | 146 |
| Other incomplete records with a job marker to check | 4 |
| Total | 7,019 |

The migrated group includes four shared MoveFormer training runs and their
560 dependent prediction runs. Of the 146 missing or unreadable summaries,
140 are missing and six cannot be read as JSON. All 146 also have job markers.
A marker records a process or Slurm job; it does not establish that the job is
still running. The report includes the recorded job information for checking.

Each of the 26 duplicate runs has an eligible counterpart with identical scores
and predictions for its nonempty test group. Keeping those counterparts avoids
creating duplicate results. The 14 runs without test examples have no scores to
preserve. All excluded runs remain in their original folders.

## How the mapping was prepared

The final release metadata were installed before running:

```bash
python migrate_bench_results.py plan \
  --data-root /archive/vision/beery/movebench \
  --output results/maintenance/release-1.0.0-migration.json
```

This comparison requires both the original `studies/` directory and the final
release metadata. It was completed before moving the data directories; do not
regenerate this one-time mapping against the adopted directory layout.

For each completed run, the script compares configuration contents, input bands,
observations, saved start/end observation pairs, animal IDs, fitted sampling
values, and test splits. It uses the final release's preparation identifier and
settings paths. It retains the original model settings, including custom
variants. A changed configuration or different example records leaves the run
unmatched rather than assigning it a release name.

Fitted numeric values can differ slightly because of floating-point rounding.
The comparison allows a relative difference of `1e-10` and an absolute difference
of `1e-12` for those values. Other sampler settings and the saved example
identifiers must match exactly. A test verifies that larger changes are rejected.

The earlier method wrappers were checked against commit `cbdcd56`. Their current
equivalents are recorded explicitly in the script. In particular:

| Old name | Current name |
| --- | --- |
| `moveformer` | `moveformer_perstudy` |
| `moveformer-full-trainonly` | `moveformer_full_trainonly` |
| `moveformer-full` | `moveformer_full_predictonly` |

The existing benchmark planner calculates the new directory names and shared
training identifiers. Shared training runs are handled first so their prediction
runs can point to the correct new directory. Studies recorded as contributing no
training examples remain part of the shared run's description.

The review checked each entry's `source`, `destination`, `status`, and `reason`.
Only entries marked `ready` were applied. Missing dependencies, conflicting
destinations, incomplete outputs, and job markers prevent migration. Runs with
job markers were left unchanged, and no markers were removed.

## Applying the reviewed mapping

The reviewed mapping was applied with this command while benchmark jobs were
stopped:

```bash
python migrate_bench_results.py apply \
  results/maintenance/release-1.0.0-migration.json
```

This operation is complete. Do not run `apply` again: the destination folders
already exist.

The script checks that the reviewed records have not changed and that the new
folder names are unused. It creates a new folder for each eligible run, with its
own updated records and converted model file. Original run folders stay intact;
there is no separate backup directory.

The conversion replaces the old `executor` field with `implementation`, adds
the release and data directory, and updates shared-model references. It adds
`fit_completed: true` only to eligible completed runs. For older checkpoints,
it keeps the weights and takes the training progress and metrics from the saved
training summary. The current checkpoint reader verifies the converted file,
and every weight tensor is compared with the original.

Each prediction file in the new run folder is a symlink to the original file.
Scores and histories are copied so later updates can change them independently.
The script checks completion and saved metric summaries before marking each new
run completed. It does not train models, make predictions, or recompute scores.
The report and figure cache were rebuilt after the migration and data-directory
adoption using the saved scores.

Keep the original folders in place while their prediction files are linked.
When a later benchmark run needs to replace a linked prediction, it removes the
link before writing the replacement, leaving the original file unchanged.

Retain the reviewed mapping. To undo the migration or clear an interrupted
attempt, remove the new folders listed as destinations while jobs are stopped.
Removing those folders removes their links without deleting the original files.
No original records need to be restored. Symlinks apply only to benchmark
results; the study data were moved separately as described below.

## Local data locations

All paths below are relative to `/archive/vision/beery/movebench/`.

| Previous location | Current location |
| --- | --- |
| `studies/` | `releases/1.0.0/studies/` |
| `human_impact_index/` | `releases/1.0.0/shared/hii/` |
| `bioclim/` | `releases/1.0.0/shared/bioclim/` |

These were directory renames on the same filesystem. The raster images and point
arrays were not copied. Published observations, saved steps, and JSON descriptions
were installed alongside them. The configured shared-data paths now use these
locations, and `1.0.0` is the package default. The existing 147 raster ZIPs under
`zips_v1.0/` remain unchanged; the new hosted assets are under `zips_v1.0/1.0.0/`.

## Verification performed

The normal results loader found all 6,518 migrated runs as completed and loaded
12,005 evaluation rows. Their scores exactly match the reviewed mapping. All
12,005 prediction links resolve to the original files. The conversion checked
every weight in 4,278 model files, and the final check confirmed that the original
run records and model-file sizes and modification times were unchanged.

The default data reader loaded the saved 12-hour steps and point data for Accio,
plus DEM, HII, and Bioclim rasters from the new directories. All 297 recorded
study, raster, point, and shared directories retained their filesystem identities
after the moves. The original 147 raster ZIPs retained their sizes and modification
times. Local verification counts are saved in
`results/maintenance/release-1.0.0-verification.json`.

The refreshed benchmark report uses release `1.0.0` and did not recalculate any
scores. The refreshed distance-group figure cache has exactly the same summary
values and animal counts as the previous cache.

Temporary fixtures cover an ordinary iSSF run, shared MoveFormer training and
prediction runs, and a shared run containing a study with no training examples.
The resulting names match the current planner, and the normal results loader
finds the converted results. Tests compare weights, scores, prediction files,
and histories, and check that every original file stays unchanged even after
removing the new folders. They also cover changed examples,
changed settings, missing dependencies, conflicting destinations, job markers,
changed records after review, and a checkpoint that disagrees with its summary.
Benchmark tests check that valid prediction links can be reused and that reruns
replace invalid or broken links without writing to the original files.
