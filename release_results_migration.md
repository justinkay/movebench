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
After the study-name update below, use the `after` folder names in
`results/maintenance/study-rename-1.0.0/results-map.json` instead. The original
migration mapping is retained as a record of the earlier conversion.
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

The default data reader loaded the saved 12-hour steps and point data for Acácio,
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

## Approved study-name update

The approved table is `study_name_proposals.csv`. Of its 147 studies, 137 changed
names and 10 already matched the chosen format. The new names are lowercase,
omit the old `_raw` and `_raw_merged` additions, and include the approved author
spelling corrections. The table keeps the previous names for reference.

### Repository files

| File | What changed |
| --- | --- |
| `configs/releases/1.0.0.yaml` | Study names, named study selections, and names attached to unsupported intervals. |
| `movebench/study.py` | Names in the small example selection and the marine selection. |
| `movebench/bench/assets/moveformer_taxa.csv` | Study names used to find species information. Row order, species information, and the separate array of species vectors are unchanged. |
| `MoveBench Studies V2.csv` | Short study labels used by figures, including corrected author spellings. Other columns are unchanged. |
| `visualizations/plot_energy_scores_by_distance_group.py` | Matching figure labels and study names, including lowercase species suffixes. |
| `visualizations/prediction_examples.ipynb` | Study names in the example selections. |
| `finalize_release.py` | Allows a raster ZIP to keep its original top-level directory name. The CSV chooses which study the ZIP belongs to. |
| `tests/test_finalize_release.py` | Exercises packaging with different current and archived study names. |
| `tests/test_release_download.py` | Uses the renamed study in the download selection example. |
| `README.md` | Commands and Python examples use `acacio_967b7813`. |
| `release_v1_proposal.md` | Updated study examples, current artifact location, and an explanation of reusing archives after a rename. |
| `release_results_migration.md` | This account of the changes and where their records are saved. |

Three existing files that were not tracked by Git were also updated where they
refer to these studies: `experiments/main_results_valid_7d_repairs.py`,
`visualizations/study_citations.csv`, and
`visualizations/plot_cross_population_energy_scores_by_distance_group.py`.
The cross-population figure now also reads observations from the release selected
by the main-results experiment. These three files are now included in Git, along
with the two pre-existing animal-group corrections in the main figure script.
Those corrections use the current study IDs.

### Installed data and hosted downloads

Paths in this table are relative to `/archive/vision/beery/movebench/`.
The table records the initial study-name update. The later hosted ZIP moves
are described under "Hosted ZIP organization" below.

| Location | What changed |
| --- | --- |
| `releases/1.0.0/studies/` | Renamed 137 study directories and updated their study descriptions and point-data descriptions, including older point stores retained locally. |
| `releases/1.0.0-dev1/studies/` | Applied the same 137 directory and study-description changes to the draft. |
| Both releases' `release.yaml` files | Updated study names and named selections. The draft's shared-raster paths now point to the existing `releases/1.0.0/shared/` directories. |
| `releases/1.0.0/files/` | Updated the names and contents of 137 installed download lists. |
| `zips_v1.0/1.0.0/release.yaml` and `trajectories.zip` | Updated release settings and study names. The ZIP also supplies 1,463 corrected point-data descriptions, so the existing point-data ZIPs can remain unchanged. |
| `zips_v1.0/1.0.0/files/` | Renamed 137 published download lists and updated their references to the corrected descriptions. References to raster and point arrays still use the original archives and member names. |
| `zips_v1.0/movebench_zips_v1_manifest.csv` and `movebench_zips_v1_sample_manifest.csv` | Updated the study-name column; filenames, download addresses, and sizes are unchanged. |
| `zips_v1.0/index.html` | Updated displayed study labels. All download links are unchanged. |

Across the installed release and draft, this changed 274 study descriptions and
2,925 point-data descriptions. Observation files, saved movement steps, animal
identifiers, raster images, and point arrays were not changed. All 1,428
observation and movement-step files have the same checksums as before. Every
study directory retained its filesystem identity after the rename.

During that naming pass, the original 147 raster ZIPs, the 147 point-data ZIPs,
`shared.zip`, and the older sample archives remained unchanged. Their filenames
and internal paths could still contain the old study names. The subsequent ZIP
moves are recorded below. Original source CSV filenames and recorded source
paths also remain unchanged, as do metadata describing the original ZIP contents.
Names outside the approved 147-study table were not changed.

### Results and figures

Under the repository's `results/bench/runs/`, 5,733 migrated result directories
changed names. Their saved run descriptions now contain the new study names and
references to the renamed shared-model results. This also updated 564 training
summaries and the descriptions inside four shared-model files. The other 4,274
model files were untouched. The four rewritten files retain exactly the same
learned weights.

All 6,518 migrated results still load as completed with exactly the same scores.
All 12,005 prediction links still point to their original files, and all 7,019
original result folders remain in place. The current experiment definitions find
the renamed main results, covariate comparison, shared training, and shared
prediction results.

The benchmark report under `results/bench/report/` was rebuilt with the new
names, including `index.html`, `status_report.json`, and its plot images under
`assets/`. Its result counts are unchanged, and no scores were recomputed.
The `energy_scores_by_distance_group` cache, CSV, PNG, and PDF were regenerated;
their summary values and animal counts match the previous outputs. Rebuilding
the cross-population figure data also reproduced its previous values and counts.
The study-name column was also updated in `compute_runtime_jobs.csv` and
`final_two_row_energy_scores_table.csv`; their other fields are unchanged,
including historical job and original-run references.

Three cross-population result tables under
`/archive/vision/beery/movebench/results/bench/cross_population/f4a30a0bda56e223/`
were updated: `pair_results.csv`, `source_summary.csv`, and `source_summary.md`.
Their study labels changed; all saved scores and original checkpoint references
are unchanged. The original cross-population plan and individual task records
remain as records of how those results were produced.

The rename records and backups are in
`results/maintenance/study-rename-1.0.0/`. In particular, `data-before.json` records
the old and new data paths, `results-map.json` records the old and new result
folder names, and the verification JSON files record the checks performed.
The earlier release-migration records have been retained unchanged.

All 47 focused packaging, download, release, and figure tests passed. A fresh
download from the public server successfully installed `acacio_967b7813` and
loaded its 241 selected 12-hour test examples, point data, and DEM rasters.

## Hosted ZIP organization

Moved the 147 raster ZIPs and 147 point-data ZIPs into the release directory,
using the approved study names as their filenames. Paths below are relative to
`/archive/vision/beery/movebench/zips_v1.0/`.

| Location | What changed |
| --- | --- |
| `1.0.0/rasters/<study>.zip` | Raster ZIPs moved here from the hosting root. |
| `1.0.0/points/<study>.zip` | Point-data ZIPs moved here from `1.0.0/<old-study>-points.zip`. |
| `1.0.0/rasters/archives.csv` | Replaces `movebench_zips_v1_manifest.csv`; records the new ZIP filenames and public addresses. Local filenames resolve against the CSV's directory. |
| `1.0.0/files/<study>.csv.gz` | All 147 tables now point to the new ZIP addresses. |
| `/archive/vision/beery/movebench/releases/1.0.0/files/<study>.csv.gz` | Updated the installed copies of those tables to match the hosted copies. |

The public base URL remains `https://data.csail.mit.edu/movebench/`. For example,
the renamed raster ZIP is now at `1.0.0/rasters/acacio_967b7813.zip` under that
address. The old ZIP addresses have been retired.

All 294 moves preserved each file's filesystem identity, size, and modification
time. No ZIP contents were rewritten. Across 25,713,116 download-table rows,
only ZIP addresses changed; installed paths and filenames inside ZIPs are
identical to the backed-up tables. Shared-data tables, `trajectories.zip`, and
`shared.zip` stayed unchanged. Existing website files, older sample/code ZIPs,
and temporary files were left as they were.

`finalize_release.py` now creates point ZIPs at `points/<study>.zip` and accepts
older study-folder names inside existing raster ZIPs. The downloader needs no
change. Both draft and installed final data keep their existing study directory
layout. The 28 packaging and downloader tests passed, including extraction from
an archive whose internal study name differs from its installed name.

A fresh public CLI download used the new raster and point ZIP addresses for
`acacio_967b7813`. It loaded all 241 selected 12-hour test examples, read point
values and DEM pixels, and installed the study and point-data descriptions under
the new name. The public download table and raster archive CSV matched the
prepared files. Both new ZIP addresses for `kolzsch_22d42221_2e9dace9_all` were
also accessible.

The complete move list, table backups, one-time scripts, and verification records
are saved under `results/maintenance/release-layout-1.0.0/`. `before.json` records
the original files, `moves.csv` lists all destinations, and
`applied-verification.json` records the completed moves and table checks.
`public-download-verification.json` records the successful public download.

## Shared study information for figures

Removed `MoveBench Studies V2.csv`. The distance-group plots now read the
existing `visualizations/study_citations.csv`, also used by the appendix table.
That table has one row per released study, with its current ID, citation, and
species, and is now included in Git.

Using the study IDs directly removes the spreadsheet-name overrides and name
matching function. The plot's `--studies-csv` option is now `--citations-csv`.
Animal-group corrections are keyed by study ID. One duplicate correction was
removed because the species lookup already supplies it.

Historical spreadsheet references in `study_name_proposals.csv` refer to the
file retained in Git at `df13dd4:MoveBench Studies V2.csv`. The copy with renamed
labels and the comparison records are saved under
`results/maintenance/figure-citation-table/`.

All 147 studies retain exactly the same species labels, animal groups, movement
distances, and figure panels. All 280 figure-summary rows calculated from 5,982
existing result rows match exactly. The eight figure tests passed.
