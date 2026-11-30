# Existing benchmark results and release 1.0.0

The maintainer confirmed that the existing benchmark results used
`/archive/vision/beery/movebench` and that these data represent v1.0.0. The data
have not yet been put in a release directory. This migration creates new result
folders with updated records and keeps the original run folders intact.

`migrate_bench_results.py` is a one-time maintainer script. It has two commands:
`plan` writes a report without changing results, and `apply` uses a reviewed
report to update eligible results. It does not move the underlying study data.

## Inventory prepared for review

The full report is in `results/maintenance/release-1.0.0-migration.json`. It is a
local artifact, outside Git. The November 30, 2026 inventory contains:

| Finding | Runs |
| --- | ---: |
| Completed records with the required output files; waiting for final release records | 6,558 |
| Failed or interrupted records without a job marker | 311 |
| Records with missing or unreadable training summaries | 146 |
| Other incomplete records with a job marker to check | 4 |
| Total | 7,019 |

The completed group includes four shared MoveFormer training runs and their
560 dependent prediction runs. Of the 146 missing or unreadable summaries,
140 are missing and six cannot be read as JSON. All 146 also have job markers.
A marker records a process or Slurm job; it does not establish that the job is
still running. The report includes the recorded job information for checking.

No real results have been migrated. The final release definition and saved
steps do not yet exist at `/archive/vision/beery/movebench/releases/1.0.0`.
Therefore this report leaves destination names empty. It cannot be applied.

## Finishing the mapping

Once the final release metadata are available, run:

```bash
python migrate_bench_results.py plan \
  --data-root /archive/vision/beery/movebench \
  --output results/maintenance/release-1.0.0-migration.json
```

Run this before moving the original `studies/` directory. The script needs both
the existing studies and the final release metadata to compare them. Keep the
final metadata available separately for installation after the directory moves
described in the release plan.

For each completed run, the script compares configuration contents, input bands,
observations, saved start/end observation pairs, animal IDs, fitted sampling
values, and test splits. It uses the final release's preparation identifier and
settings paths. It retains the original model settings, including custom
variants. A changed configuration or different example records leaves the run
unmatched rather than assigning it a release name.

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

Review each report entry's `source`, `destination`, `status`, and `reason`.
Only entries marked `ready` can be applied. Missing dependencies, conflicting
destinations, incomplete outputs, and job markers prevent migration. Check any
recorded jobs separately; remove a stale marker only after confirming its job has
stopped, then regenerate the report. The script does not remove job markers.

## Applying a reviewed mapping later

Finish adopting the study data into the release directory before using the
migrated runs for benchmarks or figures. Keep benchmark jobs stopped during the
directory moves and result migration. After reviewing the completed mapping:

```bash
python migrate_bench_results.py apply \
  results/maintenance/release-1.0.0-migration.json
```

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
Rebuild report and figure caches with the normal reporting commands after the
migration and data-directory adoption.

Keep the original folders in place while their prediction files are linked.
When a later benchmark run needs to replace a linked prediction, it removes the
link before writing the replacement, leaving the original file unchanged.

Retain the reviewed mapping. To undo the migration or clear an interrupted
attempt, remove the new folders listed as destinations while jobs are stopped.
Removing those folders removes their links without deleting the original files.
No original records need to be restored. This use of symlinks applies only to
benchmark results; adopting the study data still uses the planned directory moves.

## Verification performed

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
