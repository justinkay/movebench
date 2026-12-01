# MoveBench v1.0.0 release proposal

This proposal contains the scope, file formats, inventory exceptions, and implementation steps for the first MoveBench data release. It is intended for review and feedback.

The aim is to publish the accepted dataset, let users download the parts they need, and make every user of a release use the same saved observation pairs. We will retain the information needed to reuse these files in later releases. The code that decides what to reuse, and how to save disk space across installed releases, can come later.

## 1. Agreed requirements

The first version must provide:

- Saved observation pairs for each study and supported prediction interval, also called frozen examples. Section 2 explains exactly what is saved.
- Downloads selected by study, prediction interval, training or test group, and environmental layer. These choices are exposed as `--studies`, `--timescales`, `--splits`, and `--layers`.
- Explicit selection of a data release, with an installed package default. Reading already downloaded data must work without an internet connection.
- Reuse of the 147 existing raster ZIPs. Move them into the release directory and use the approved study names for their filenames, while preserving their contents.
- New uncompressed ZIPs for point data, trajectories, and the shared environmental rasters. Use the existing approach for downloading selected files from a ZIP.
- Records of which archive each published file comes from, and the settings used to prepare the release. Later software should be able to use these records with data downloaded for v1.0.0.

Users who want to change the data preparation can clone the source and work with their own data directories. v1 does not need a special workflow for producing custom data inside an official release.

The accepted raster images and point arrays will not be regenerated. The existing `points/` directory layout and Python package `movebench.features` stay in place.

## 2. Save the observation pairs once

A prediction starts from one recorded animal location and uses a later recorded location as the answer to predict. For example, a row might identify a position at 10:00 and a position at 11:00 for a one-hour prediction. Actual intervals continue to follow the existing selection rules; this work does not tighten the timing tolerance or change which movements qualify.

During release preparation, run the existing selection code once and save the selected pairs. Readers then load those rows instead of choosing the pairs again from the original GPS observations. Filter the saved rows when a user asks for a particular training or test group.

Keep `trajectories.csv` for the original GPS observations. Save the selected movement pairs in one steps file per available prediction interval:

```text
steps-1h.csv
steps-12h.csv
steps-1d.csv
steps-7d.csv
```

Each file contains the current selector's output in its current column order:

```text
point_id_start, point_id_end, timestamp, timestamp_end,
start_lon, start_lat, start_bearing, end_lon, end_lat,
step_length_m, turn_angle_rad, actual_step_time_s, step_time_error_s,
burst_id, set, individual-local-identifier
```

The observation IDs identify the original records; `set` identifies the training or test group. `burst_id` identifies a continuous track segment. Keep all rows in the order returned by the existing selector.

Also save the values calculated from training observations that the readers need: the movement-distance limit, the time-gap limits used to separate tracks, and the fitted settings for generating additional possible movements. The code calls the latter a sampler. Where it draws directly from observed distances or angles, save those values in their original order too. At 1h, `bildstein_b6a0d056` and `toivonen_338388ea` each use a single observed training length because fitting the length distribution fails. Preserve those values in their saved sampler records.

Use the existing functions in this order:

1. `fit_train_step_support` calculates the limits and selects the training movements used to fit the sampler.
2. `select_step_starts_with_support` chooses the official pairs from the requested training and test groups together, using those limits.
3. `build_train_sampler` fits the sampler using the training movements from step 1.

The training-only selection is not always the same as the training rows in the combined selection. Preserve that distinction. Save the sampler's results, then discard the temporary training table; do not substitute the combined table when fitting it.

Extend the existing study `manifest.json`, the small file describing the study, with one preparation record per interval using the fields below. A fingerprint means a value calculated from a file or record so it can be compared with a later version:

| Fields | What they record |
|---|---|
| `status`, `reason` | `available` or `unsupported`, and the recorded reason when unsupported. |
| `examples`, `examples_sha256` | The `steps-<interval>.csv` filename and a SHA-256 fingerprint of that small file. |
| `selected_splits`, `split_counts` | The included training/test groups and their row counts. |
| `step_spec`, `support` | The selection settings and fitted movement-distance/time-gap limits. |
| `sampler`, `sampler_hash` | The fitted sampler information and the existing sampler configuration identifier. |
| `rasters_hash` | The existing raster configuration identifier used in directory names. |
| `input_hash` | A fingerprint of the saved preparation inputs, described in section 7. |

Write floating-point values without rounding away precision. Read them with pandas round-trip parsing, restore observation and segment IDs as 64-bit integers, and preserve timestamp nanoseconds. Read animal identifiers directly from the saved step CSV as text, so an identifier such as `007` stays `007` and a numeric ID such as `123` loads as text `"123"`. The saved-step reader needs only the step CSV and study manifest.

Store time-gap limits as `[animal_id, nanoseconds]` pairs and the existing nullable `fallback_ns`; store `max_step_length_m` as a float. Keep the animal IDs in these pairs in the number or text form used to calculate the limits from the original observations. Save `empirical_lengths_m` and `empirical_turns_rad` only when the sampler draws directly from those observations, preserving their 64-bit values and order. Use the existing data structures; no general table-schema system is needed.

The inventory is 147 studies and 567 available study/interval combinations: 129 at 1h, 146 at 12h, 147 at 1d, and 145 at 7d. Section 11 lists the other 21 combinations and their reasons. Include their original trajectories, but do not invent prediction rows or generate data to fill those gaps. Unexpected preparation failures must remain errors.

## 3. Give each release its own location and saved settings

Use the following public Python interface:

```python
Study("forrest2024_buffalo")
Study("forrest2024_buffalo", release="1.0.0")
Study("my_custom_study", release=None)
```

The first form uses the package's default data release. The last form uses the existing research-data location outside numbered releases, called unversioned data in this proposal. An explicitly requested release must never silently load a different release.

```text
<data_root>/studies/<study>/                    # release=None
<data_root>/releases/1.0.0/
    release.yaml
    sampler.yaml
    layers-1h.yaml, layers-12h.yaml, layers-1d.yaml, layers-7d.yaml
    marine-layers-1h.yaml, ...
    files/<study>.csv.gz
    files/shared.csv.gz
    shared/hii/...
    shared/bioclim/...
    studies/<study>/
        trajectories.csv
        steps-1h.csv, ...
        manifest.json
        rasters/<existing layout>
        points/<existing layout>
        cache/<existing layout>
```

`release.yaml` records the release version in `release`, and lists the studies, the `mini` and `marine` study groups, supported intervals, saved configuration filenames, known unavailable combinations, and the publication URL. It also holds the small preparation records described in section 7. Use ordinary dictionaries and YAML.

Store the study list under `studies` and groups under `named_sets`. Under `timescales`, each interval has a `layers_config` filename and a `marine_layers_config` filename. The `sampler_config` field names the saved sampler YAML. These filenames are relative to the directory containing `release.yaml`.

Use `status: draft` for a working release that can be edited, and `status: final` for the published definition. Preparation methods allow drafts and unversioned data, and reject final releases. v1 has no `base_release`, `update_studies`, or `update_timescales` fields, and no inheritance from an earlier release.

Resolve the data root in this order: explicit `data_root` or `--data-root`, `MOVEBENCH_DATA_ROOT`, the paths configuration, then `./data`. Preserve `MOVEBENCH_PATHS_CONFIG` and `--paths-config`. An explicitly requested missing configuration file should raise its normal file error. Require HII/Bioclim paths only when those layers are used.

Store release definitions and configuration files under `<data_root>/releases/<version>/`. Download commands install these files automatically along with the requested data. Readers load the settings from that directory; missing files raise normal file errors. Reading installed data does not contact a website. For final releases, download selection, layer plans, and raster readers use the saved layer definitions, including band names and supported years. Drafts and unversioned data use the current code definitions.

A `Study` stores the study name, optional release, and optional data root. Look up its paths and release settings when needed. Add `timescale="1h"` to the dataset-reading methods and their `layer_plan`/`layer_io` helpers so they can choose the saved configuration for another interval. For example, `study.issf_dataset(timescale="12h")` uses that release's twelve-hour settings, including the marine settings for a marine study. Keep the existing method names.

An explicit layer configuration can continue to select layers and supply its forecast interval. For unversioned data, the default one-hour configuration is `configs/layers/all.yaml`. Requests for another interval use the existing `all_ae_<interval>_<interval>.yaml` configuration, or `all_ae_plus_marine_<interval>_<interval>.yaml` for marine studies. Released prediction rows and fitted preparation values still come from the saved release. Producing different observation pairs or new point data belongs in a draft release or an unversioned working directory.

## 4. Prepare and package v1 without copying the large data trees

Keep two maintainer scripts with separate responsibilities.

`stage_release.py` copies the original trajectory CSVs and configuration files, calculates the saved observation pairs and fitted values, and writes the small release records. It does not read raster pixels, read point arrays, or walk the raster directory tree.

```bash
python stage_release.py --release 1.0.0-dev1 \
    --recipe configs/releases/1.0.0.yaml \
    --input-dir data/rasters/studies \
    --data-root data/rasters
```

Create `configs/releases/1.0.0.yaml` with these fields. Relative input filenames resolve against the recipe's directory.

| Field | Initial contents |
|---|---|
| `studies` | The 147 `study_id` values in `data/rasters/zips_v1.0/1.0.0/rasters/archives.csv`. |
| `named_sets` | Copies of `MINI_STUDIES` and `MARINE_STUDIES` from `movebench/study.py`, under `mini` and `marine`. |
| `timescales` | Keys `1h`, `12h`, `1d`, and `7d`. Each has `layers_config: ../layers/all_ae_<interval>_<interval>.yaml` and `marine_layers_config: ../layers/all_ae_plus_marine_<interval>_<interval>.yaml`, substituting the interval. |
| `sampler_config` | `../samplers/issf_defaults.yaml`. |
| `splits` | `train`, `test_temporal`, `test_individual`, in that order. |
| `unsupported` | A mapping from study ID to interval to reason, with exactly the 21 entries in section 11. |
| `shared_sources` | `hii` and `bioclim`, each with a `path` copied from the maintainer's paths configuration and a `revision`, initially `1`. Relative paths resolve against the recipe's directory. Staging records the absolute locations without opening those directories. |
| `raster_revision`, `point_revision` | Integers, initially `1`. These describe changes to data preparation, as explained in section 7. |
| `publication_url` | `https://data.csail.mit.edu/movebench/`. New v1.0.0 files are served from its `1.0.0/` subdirectory. It may be omitted for local preparation tests. |

Allow `--studies` and `--timescales` to limit a staging run, including small test datasets. They specify the complete scope of that staged release, not changes to a previous release. Finalization uses that recorded scope. Rerunning staging repeats the selected preparation and replaces its small outputs; it does not record checkpoints or touch rasters, point arrays, caches, or benchmark runs.

Staging writes `status: draft` automatically and refuses to overwrite a final release. `--studies` accepts study IDs, and `--timescales` accepts interval names, separated by spaces or commas. To refresh an edited draft, pass its own `release.yaml` as `--recipe` and its `studies/` directory as `--input-dir`. The script then uses the edited observations and saved settings already in that draft. Each study manifest lists exactly the requested intervals; earlier files outside the recorded scope are left in place and must not be packaged.

The script saves the used layer definitions, including inputs to derived layers, under `layer_definitions` in `release.yaml`, and the existing geometry identifier under `geometry`. The step-writing function writes the observation-pair CSV and returns its preparation record; staging collects the records and writes each study description once. Each available interval's study-manifest record receives the `input_hash` described in section 7.

`finalize_release.py` reads the staged records and packages the accepted files supplied by the maintainer:

```bash
python finalize_release.py --draft-version 1.0.0-dev1 --final-version 1.0.0 \
    --data-root data/rasters \
    --artifacts-dir data/rasters/releases/1.0.0/studies \
    --raster-archives-manifest data/rasters/zips_v1.0/1.0.0/rasters/archives.csv \
    --output-dir release_builds/1.0.0
```

The output directory must not already exist. The script leaves the source studies, existing ZIPs, and staging directory in place. It does not rerun selection, refit the sampler, generate rasters, or rebuild point arrays.

The raster archive CSV supplies `study_id`, `file_name`, `content_url`, and `content_size_bytes`. Resolve local ZIP filenames relative to that CSV. The CSV identifies the study; the top-level folder inside its ZIP can have an older name. Read one ZIP's directory of member names at a time, retain the recorded URL and member names, and select entries for the release's raster configurations. Do not unpack or rewrite these archives.

Create the following new files:

| Output | Contents and source |
|---|---|
| `points/<study>.zip` | Existing point arrays and their descriptions for the included intervals and training/test groups, read directly from `--artifacts-dir`. |
| `trajectories.zip` | Original `trajectories.csv` files, saved `steps-*.csv` files, updated study descriptions, and the final release definition/configurations. |
| `shared.zip` | The required HII/Bioclim rasters, read directly from the configured source directories. |
| `files/<study>.csv.gz` | The complete list of published files for that study and where to download each one. |
| `files/shared.csv.gz` | The equivalent list for the shared environmental rasters. |
| `release.yaml` and configuration YAMLs | Small standalone copies published alongside the ZIPs. |

All new ZIPs use `ZIP_STORED`, meaning no compression, so the existing download approach can read individual files. ZIP creation does require reading the new archive contents and enough space for the archive files. It does not require a second extracted data tree.

The published definition uses paths relative to the release for HII/Bioclim. The maintainer's absolute source directories remain preparation inputs and must not become required paths on users' machines.

Use existing point-store manifests to enumerate their files. A point store is the existing directory containing the sampled coordinates, environmental arrays, and a JSON description for a particular study, interval, and training/test group. Add `input_hash` to the point-store and normalization JSON copies placed in the ZIPs. Reuse the existing movement-statistics calculation on the training point data and save its six values under `movement_stats` in the packaged `train_stats.json`. This requires the training point data during packaging even when only test groups are being published. Leave source JSON files and arrays unchanged during packaging.

Package point arrays for the selected training/test groups that have saved movement pairs. Include the training statistics for each available interval even when only test groups are selected. Package shared raster files using the filenames, bands, and years recorded in the draft's layer definitions. In the final `release.yaml`, change each shared source's `path` to `shared/hii` or `shared/bioclim`, preserving its revision number.

Exclude caches, model checkpoints, run outputs, scratch files, and download reports. Packaging accepts the maintainer's stated relationship between the prepared records and existing data. It does not add a scientific audit or compare large arrays against newly calculated expectations. Missing required inputs raise normal file errors.

## 5. Record file locations and download selected files

Use this three-column file list:

```csv
path,archive,member
rasters/<hash>/chips/high_res/00123.tif,https://data.csail.mit.edu/movebench/1.0.0/rasters/<study>.zip,<archive-study>/rasters/<hash>/chips/high_res/00123.tif
points/train/<hash>/<sampler>/shared/shared.npy,1.0.0/points/<study>.zip,<archive-study>/points/train/<hash>/<sampler>/shared/shared.npy
steps-12h.csv,1.0.0/trajectories.zip,studies/<study>/steps-12h.csv
```

`path` is the installed path relative to the study directory. `archive` is an absolute ZIP URL or a path relative to the publication URL. `member` is the filename inside that ZIP. `<study>` is the approved study name; `<archive-study>` is the folder name actually stored inside the ZIP. The other placeholders show the existing raster/sampler identifiers and directory layout; they are not new naming rules.

Study names can differ from the folder names inside an existing ZIP. The file list records both names, so renaming a study does not require rewriting its raster or point arrays. For the approved v1.0.0 naming update, corrected point descriptions are included in `trajectories.zip`; the file lists select those descriptions and keep using the existing point-data ZIPs for arrays.

There is one chosen source for each installed file. The original trajectories, saved steps, and study's `manifest.json` come from the new `trajectories.zip`. Older copies inside the raster ZIPs must not overwrite them. The shared file list uses paths relative to the release's `shared/` directory. In `shared.zip`, keep member paths under `hii/` and `bioclim/`.

The definition and configuration files are at the root of `trajectories.zip`; study files are under `studies/<study>/`. Their fixed names allow the downloader to install the release settings without another file-list format. The per-study file lists are hosted at `<version>/files/<study>.csv.gz` and downloaded when needed. Copies are saved under `<data_root>/releases/<version>/files/`. These tables are not bundled with the Python package. Old names can remain in their source filenames and in completed-download records; installed study directories use the approved names.

Support these commands:

```bash
movebench download trajectories --release 1.0.0 --studies all

movebench download points --release 1.0.0 --studies mini \
    --timescales 1h --splits train --layers ndvi,dem

movebench download rasters --release 1.0.0 --studies mini \
    --timescales 1h --splits test_temporal,test_individual --layers ndvi,dem
```

Omitted release means the package default. Omitted filters mean all applicable entries in the release. The trajectories command installs `trajectories.csv`, all saved `steps-*.csv` files, and study descriptions for the selected studies; its files are small enough that it does not need interval or layer filtering. Keep `--data-root`, `--paths-config`, existing selection parsing, and the existing named study groups. Accept `ndvi` as an alias for `landsat_ndvi` without creating a general alias system.

Each download command automatically installs the release definition and settings, then uses them to select the requested studies and files. Point and raster commands also install the study records they need, so users do not have to run the trajectories command first. Report known unavailable study/interval combinations using their saved reasons.

For the initial download, look for `trajectories.zip` at `https://data.csail.mit.edu/movebench/<version>/`. For v1.0.0, publish that file under `/archive/vision/beery/movebench/zips_v1.0/1.0.0/`. Once the release definition is installed, use its `publication_url` to resolve the remaining relative download addresses. The base URL excludes the version directory because the recorded relative addresses already include it.

For rasters, use the saved start observation IDs to select the requested training/test rows. Download the required chip groups and any input layers needed to calculate a requested derived layer. A chip is the existing raster image around an observation; a group may contain several bands in one TIFF. Download that TIFF intact. For tiles, download all TIFFs and index files for the selected study, interval, and required layers, including all available years. Training/test selection restricts chips; tiles may cover additional areas and years. Keeping all listed tiles also allows the existing GPU reader to open them. Do not change Google Earth Engine requests, tile numbering, or raster-generation code.

For point data, download only the requested layer arrays for the selected intervals and training/test groups. Also install their coordinate/movement array, `shared/shared.npy`, and the training statistics used to rescale environmental and movement values, called normalization. Include the training statistics JSON even when only test groups are requested. Keep the complete statistics file; do not rewrite it for each layer selection. Both iSSF and MoveFormer read the saved movement statistics through one shared function. An explicit movement-statistics argument still takes priority for iSSF. Existing unversioned data without saved movement statistics keeps the current calculation from training arrays.

Raster downloads also install the training statistics JSON for each selected interval, because the raster dataset readers use it to rescale environmental values. Each raster reader loads the shared HII/Bioclim directory paths when first needed and reuses those paths for subsequent reads.

Preserve the published point-store description locally as `published-manifest.json`. Write the existing reader-facing `manifest.json` to describe only the layers actually installed. When another layer arrives, extend that local description without losing earlier layers. This is necessary because the existing reader checks that the files named in its manifest exist.

Extend the existing download state so it retains each completed file's archive/member source across successive subset downloads. A change to one archive must not delete files supplied by another archive. Remember completed filenames in memory as extraction proceeds and save their source records once when extraction finishes or Ctrl+C interrupts it. Retrying skips those completed files and restarts the interrupted file. Preserve temporary `.part` files followed by final rename, the existing retry behavior, and ZIP's CRC32 corruption checks. Read sizes and checksums from ZIP metadata; do not scan downloaded rasters or arrays to calculate new hashes.

Use the existing HTTP range reader and ZIP transport. A range request fetches part of the remote ZIP, allowing selected files to be installed without downloading the full archive. Match entries using their recorded member names: the different archives do not all have the same directory prefix. Replace the old bare hosted-download command with the three subcommands above; keep `download gee` for existing research workflows.

## 6. Make datasets and benchmarks use the selected release

Saving the observation pairs is only useful if the code actually reads them. Update raster prediction datasets, benchmark input counts, and evaluation answers to use the saved rows and fitted limits. Existing point arrays remain unchanged. Preserve their recorded observation order and values. Keep MoveFormer using the stored 32-bit values as it does now.

Where the baseline or iSSF grid code currently repeats training-data preparation to recover the official sampler, restore the saved fitted sampler information instead. This does not change model training or model-specific fitting. Ordinary model training continues as before.

Keep raw movement-history calculations and the explicit raw-points mode of `ChipDataset` unchanged. Missing required release records should produce an error; they should not cause the software to silently select new observation pairs. Explicit unversioned use retains the existing preparation behavior.

Benchmark planning must resolve the release and data root once and pass them through local and queued jobs. Include them when identifying runs, grouping studies to train a model together, and caching resolved file locations. This prevents two releases from accidentally sharing results or reading each other's files. Preserve the preparation fingerprint in those job records. Do not change scoring, model numerics, or scheduling behavior.

Select benchmark data with `"release": "1.0.0"` and, optionally, `"data_root": "/path/to/data"` in the experiment's `EXPERIMENT` dictionary. Use `"release": None` for unversioned data. If omitted, planning uses the package default release and the normal data-root lookup. Saved jobs retain the chosen release and an absolute data-root path. The `bench plan`, `bench run`, `slurm bench run`, `bench status`, `bench summary`, and `bench report` commands accept `--release` and `--data-root`; `--unversioned` selects working data. An explicitly supplied option overrides that experiment setting. An omitted option leaves the experiment setting in place. Reports inspect the same release and data directory as the experiments they describe.

Carry that selection through results, reports, figures, and tables:

- Include `release` and `data_root` in every row returned by `bench/results.py`. Let standalone result loading accept the same optional overrides as benchmark commands. Omitted overrides preserve experiment settings.
- Use the release, data root, and study ID together when matching study records, finding test splits, joining baseline scores, and calculating figure averages. A score from one release must not be divided by a baseline score from another. Keep unversioned rows when grouping results; their `release` value is `None`.
- Update the existing benchmark report, `visualizations/plot_energy_scores_by_distance_group.py`, `visualizations/plot_covariate_ablation.py`, and `visualizations/generate_final_two_row_latex_table.py`. Thread the selection through the existing functions and command-line arguments. Use the selected release's named study sets, including `mini`, where applicable.
- Read trajectory files from the same release and data root as the corresponding result. Distinguish those selections when retaining already loaded trajectories or joining movement-group information to scores.
- Generate each report, figure, or table for one selected release and data directory, retaining the existing figure layouts.
- Record the resolved data selection in the existing plot-data cache. Rebuild cached plot data when that selection changes or the cached file lacks this information. A change of release must not silently reuse a figure calculated from another release.

Keep `pack` working on released data. It builds local training caches from downloaded files; this is different from creating new official environmental data. Pass the selected release, data root, and saved configurations through local packing and Slurm workers. Store caches under the selected study directory and preserve the existing cache formats.

Both `pack` and `slurm pack` accept `--release`, `--data-root`, and `--unversioned`. For example, `movebench pack --release 1.0.0 --studies mini --timescales 1h --splits train` uses that release's saved settings and observation pairs. Queued packing jobs carry the resolved release, data-root path, and layer-configuration path.

Existing ingestion continues to write unversioned data. Google Earth Engine generation and point extraction also default to unversioned data, even when the package default release changes, but allow selecting a draft explicitly. Add `--release` to `download gee`, `extract`, and `slurm extract`; support `--data-root` for each. Queued extraction jobs carry the selected draft and absolute data-root path. Calls through `Study` allow preparation and normalization writes in drafts and unversioned data, and reject final releases. Preparation methods keep their existing default configuration filenames; callers can explicitly supply the draft's layer and sampler files. Benchmark summaries continue to show raster-download failure reports for drafts. Do not add custom-sampler exceptions or a new research CLI. Normal cache creation and benchmark output remain allowed.

## 7. Keep enough information for later reuse

Complete the naming and directory changes in section 9 before publishing v1.0.0. After publication, keep archive URLs and contents unchanged so a later release can point directly to an existing ZIP member. The downloader already needs this ability for v1's mixture of existing raster ZIPs and new ZIPs.

Save copies of the layer and sampler YAML files. Also save the used layer definitions, including inputs to derived layers. These definitions describe the source collection, bands, and processing settings and can change when the code changes. Store them once per layer in `release.yaml` using the existing `LayerSpec` fields.

Record the recipe's revision numbers for raster preparation, point preparation, and shared environmental sources. A change to raster-generation behavior or an intentional source refresh changes `raster_revision`; a change to point extraction or normalization behavior changes `point_revision`. Each shared source has its own recorded revision. These are maintainer-recorded labels for changes to how data is made. They do not trigger rebuilding anything in v1.

Calculate `input_hash` from the saved observation-table fingerprint, fitted limits and sampler, used layer/raster settings and definitions, shared-source revisions, existing `LOCAL_GEOMETRY` setting, and raster/point revision numbers. Use SHA-256 over a consistent JSON representation. Exclude release names, absolute paths, and timestamps of file creation. This reads the saved table and preparation records, not raster pixels or point arrays.

The saved records explain the accepted data and give later software inputs for comparison. A matching fingerprint is not a new scientific validation of the supplied arrays.

Retain the release file lists and completed-download records on users' machines. A future installer can use them to identify which already downloaded file came from a particular archive member. v1 does not search other installed releases, copy their files, or share their disk storage. Those choices remain open for the release that implements them.

One small compatibility check is enough now: hand-write a test release definition and file list that select an unchanged file from an original archive and a changed file from a second archive. Verify that the downloader installs both using the same format. This tests the file format without building automatic release comparison or update staging.

## 8. Implementation order and checks

Use `/data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python` and follow `AGENTS.md`. Use small synthetic test datasets, called fixtures below, and the existing tests. The expected new maintained Python files are `movebench/release.py`, `stage_release.py`, and `finalize_release.py`; extend the existing readers and commands for the rest. No new dependencies or supporting service are needed.

The one-time benchmark result migration described below may use a separate maintainer script. It is not part of normal benchmark startup or release installation.

**Step 1: Write and read the saved observation pairs and preparation values.**

Work in `trajectories.py`, `features/points.py`, and only the sampler-restoration portion of `ssf_grid.py`. Check exact row IDs/order, coordinates, timestamps, text animal identifiers, and restored sampler behavior, including the case with one observed training length. Verify that saved steps can be read when the original trajectory CSV is absent. Preserve the existing regression starts `[20]` for train, `[30, 50]` for temporal test, and `[20, 10, 60, 30, 50]` for combined selection.

**Step 2: Resolve release directories and configurations.**

Add the small definition-loading functions in `release.py`; update `paths.py`, `Study`, and study-set lookup. Check two local fixture releases and explicit unversioned data, root overrides, unavailable releases, and study selection when the settings are installed but the study data is not. Keep the shipped default unversioned during implementation.

**Step 3: Add staging for a complete selected scope.**

Add `stage_release.py` and the v1 recipe. Check one study at two intervals, an explicitly unavailable interval, and a repeated staging run. Verify that original files and a sentinel raster/point file are untouched. Do not add earlier-release inheritance or progress tracking.

**Step 4: Package existing data and write file lists.**

Add `finalize_release.py`. Use an existing fixture raster ZIP containing deliberately old trajectory metadata, plus small point and shared-source fixtures. Verify that the raster ZIP is unchanged, the new ZIPs contain the expected files, and the file list selects the new trajectory metadata. Confirm that source arrays/JSONs are unchanged and no preparation or extraction function is called.

**Step 5: Connect the saved preparation records to dataset readers.**

Update `datasets/chips.py`, `datasets/deepssf_gpu.py`, the relevant point-dataset helpers, and baseline/iSSF sampler callers. Propagate release paths and saved settings through `Study`. In a released-data fixture, make the old preparation functions raise if called and verify that reading still succeeds. Run the existing geometry and sampler regressions relevant to these changes.

**Step 6: Implement the three download subcommands.**

Update `cli/download.py` and the selection/installation parts of `layers/download_zip.py`; change `LayerIO`, the environmental raster reader, only where shared-source paths must resolve within the release. Exercise study/interval/split/layer selection, a derived raster layer, a multi-band TIFF, and complete tile indexes across years. Verify that the GPU reader opens the downloaded tiles. Install one point layer, load it with the default iSSF settings, add another, and load both. Check that saved movement statistics match the existing calculation and that both iSSF and MoveFormer can read a test-only point download without training arrays. Verify that repeated HII/Bioclim reads return the expected raster values and load the shared directory settings only once per reader. Check the choice of new trajectory metadata, coexistence of several source archives, retained source records, retry after a connection failure and Ctrl+C, one state-file write per extraction, and the existing CRC failure behavior. Include the hand-written future-release fixture from section 7.

**Step 7: Connect benchmarks and packing jobs.**

Update `bench/config.py`, `bench/artifacts.py`, `bench/evaluation/runner.py`, and the planning/run/summary code where paths or job identities are resolved. Update `pack.py`, its CLI and Slurm worker arguments, and the existing cache helper's study-directory assumption. Check that two releases produce their own saved counts and evaluation answers; a queued job retains its release after the package default changes; and a small released study can be packed. Keep ingestion unversioned. Check that data-generation commands default to unversioned data, allow an explicitly selected draft, and reject final releases. Verify that benchmark command-line overrides work locally and through Slurm, omitted overrides preserve experiment settings, and summaries show failed draft raster downloads.

**Step 8: Connect results, reports, figures, and tables.**

Implement the result-loading and figure changes in section 6 before regenerating publication figures. Reuse the existing result loader and plotting functions. Check the same study with two releases and two data roots, one selection at a time, including omitted and explicit overrides and unversioned results. Verify that baseline comparisons and averages stay within the selected data, that each trajectory read uses the correct directory, and that the report uses the selected release's test splits. Exercise the existing plot cache with two selections to ensure the second selection cannot reuse the first selection's data. Run the existing results and figure tests and render small fixture plots; do not regenerate all publication outputs as a test.

**Step 9: Prepare and perform the one-time benchmark result migration.**

Follow section 9 after the benchmark run identifiers and destination data directories are settled. First produce the inventory and proposed old-to-new directory mapping for review. Test ordinary runs and a shared MoveFormer training run with its dependent prediction runs in a temporary results directory. Check that the normal results loader recognizes the migrated runs, scores and prediction files are unchanged, shared checkpoints still load, and model weights are unchanged. Verify that prediction files in the new run folders are symlinks, all original files stay unchanged, and later reruns replace links without overwriting their original files. Applying the mapping to existing results is a separate maintainer operation after the mapping is reviewed.

The one-time script is `migrate_bench_results.py`; commands and the initial inventory are described in `release_results_migration.md`. The maintainer confirmed that the existing results used `/archive/vision/beery/movebench` and represent `1.0.0`. Until the final release metadata exist, the inventory leaves new directory names pending. Generate the completed mapping while the original study directory and the final release metadata are both available, before adopting the local data directories.

**Step 10: Document and verify the installed package.**

Update the README and getting-started commands. Build/install the wheel into a temporary location and load a tiny release fixture with its settings in the selected data directory, outside the checkout and without repository configuration files or network access. Run the relevant existing CLI, dataset, packing, and benchmark checks once. Do not launch full preparation, Google Earth Engine, training, or upload jobs as verification.

## 9. Maintainer publication and existing local data

All hosted assets must live under `/archive/vision/beery/movebench/zips_v1.0/`. Organize the v1.0.0 release under its `1.0.0/` subdirectory, using the approved study names for ZIP filenames:

```text
/archive/vision/beery/movebench/zips_v1.0/
  1.0.0/
    trajectories.zip
    shared.zip
    release.yaml
    *.yaml                       saved layer and sampler settings
    rasters/
      archives.csv
      <study>.zip
    points/
      <study>.zip
    files/
      <study>.csv.gz
      shared.csv.gz
```

Use `https://data.csail.mit.edu/movebench/` as the public base URL. Release assets are served from `https://data.csail.mit.edu/movebench/1.0.0/`. For example, the raster ZIP for `acacio_967b7813` is served from `1.0.0/rasters/acacio_967b7813.zip` under that base URL. The `release_builds/1.0.0` directory in the packaging example is a temporary build directory. After checking its contents, publish them in the hosted release directory.

For this release candidate, move the 147 existing raster ZIPs and 147 existing point-data ZIPs into the directories above. These are filename and directory changes on the same filesystem; keep the ZIP contents intact. Replace the old raster archive CSV with `rasters/archives.csv`, recording the new filenames and public addresses. Update the hosted per-study file lists and their installed copies to use those addresses, retaining the actual filenames inside each ZIP. The old ZIP addresses will stop working. Keep a record of the moves and backups of the tables for this one-time operation. Website replacement is separate work.

The hosted directory layout does not change the installed data layout: both drafts and final releases use `releases/<version>/studies/<study>/points/` and `rasters/` for their extracted data. Corrected study and point-data descriptions already supplied by `trajectories.zip` continue to take precedence over older descriptions inside the reused ZIPs.

The maintainer prepares the full recipe, runs packaging, and publishes the new ZIPs, file lists, and definitions. Verify a real selected download that combines the original raster archives with the new files. Only then set `LATEST_RELEASE` to `"1.0.0"`. Python package versions and data release versions remain independent.

After packaging, the maintainer adopts the current local files through one-time directory moves. `data/rasters/` currently points to `/archive/vision/beery/movebench`. On that filesystem, move `studies/` to `releases/1.0.0/studies/`, `human_impact_index/` to `releases/1.0.0/shared/hii/`, and `bioclim/` to `releases/1.0.0/shared/bioclim/`. Keep these as directory renames on that filesystem, without copying file contents.

Install the final release settings, file lists, saved observation tables, and updated study/point/normalization JSONs into that location. Leave the existing raster and point-array files in place. Update configured HII/Bioclim paths. This local-data adoption is separate from reorganizing the hosted ZIPs above. Document this maintainer operation; do not build a general migration tool or make staging perform it.

Existing benchmark results need a separate one-time migration because the release, absolute data-root path, and preparation fingerprint now affect run directory names. Existing runs store their resolved settings in `resolved_run.json`; predictions, metrics, training histories, and model checkpoints are stored alongside that file. Reuse those outputs when the underlying experiment and data are unchanged.

The existing results also include records from before earlier benchmark refactors. Inspected examples use `executor` instead of the current implementation field, older MoveFormer method names, and completion summaries without the current `fit_completed` field. An inspected shared-model checkpoint stores weights and descriptions under `state_dict` and `meta`; the current reader expects `model_state`, `model_metadata`, and additional training fields. The one-time script must account for these observed formats as well as the new release fields. Confirm equivalent method mappings against the earlier code, retain the recorded model settings, and fill checkpoint training fields from the saved training summary. Check that converted checkpoints load with the current reader and contain exactly the original weight values. Add a successful-fitting marker only when the old completion record and required saved outputs establish success. Do not mark incomplete runs as completed to make them appear in a figure.

The migration proceeds as follows:

1. Inventory the existing run settings, completion records, and shared-model dependencies without changing them. Establish the data directory used by the old runs; records that omit it cannot establish that fact by themselves. Choose the intended destination release and root, and produce an old-to-new run-directory mapping. Report runs that cannot be matched, missing dependencies, destination collisions, and active jobs. Keep unrelated archived results outside this operation.
2. Match the saved experiment settings to `1.0.0` at the confirmed data root. Use the release's saved settings and preparation fingerprint. Compare relevant configuration contents and saved example records, not just filenames or example counts. A matching raster-directory name alone is insufficient. If equivalence cannot be established, retain the original result without relabeling it as a release result.
3. Calculate new run identifiers with the existing planning code. Process shared training runs before their dependent prediction runs. Write updated release/root/settings fields, per-study descriptions inside shared jobs, and references to shared training runs into the new run records. Shared training identifiers also occur in training summaries and inside model checkpoints; update those descriptive fields in the new copies while preserving all model weights and numeric training results.
4. Apply only the reviewed mapping to inactive runs. Create new run folders containing the updated JSON records and converted model files. Link each prediction file to its original file, and copy scores and histories so they can be updated independently. Keep the original run folders intact and retain the mapping; no separate backup directory is needed. Refuse to overwrite an existing destination. Mark each new run completed only after its converted files pass the checks. A later benchmark run must remove a prediction symlink before writing a replacement. This operation must not invoke training, prediction, or metric recomputation. Symlinks apply only to benchmark result files; the study-data directory moves described above remain the plan.
5. Load the migrated results through the normal benchmark code and check run counts, test splits, and scores against the inventory. Verify shared-checkpoint references, unchanged weights, and unchanged original files. Then rebuild report and figure caches from those results. Keep the original folders in place while their predictions are linked. To undo the migration or clear an interrupted attempt, remove the new destination folders; the originals require no restoration.

This migration preserves results; it does not make runs with different model settings, different examples, or missing outputs equivalent. Runs affected by those differences remain explicitly unmatched. Checking whether old runs qualify as `1.0.0` results is part of the migration review, not an assumption made by the installer. No automatic fallback to old run identifiers is needed in the normal benchmark code.

## 10. Work deferred and assumptions left for review

The following are outside v1:

- Choosing a previous release as a base and automatically retaining its unchanged studies or intervals.
- Automatically deciding whether chips, tiles, or point stores can be reused.
- Refactoring the tile-generation planner to match tiles across releases.
- Producing update-only archives by comparing releases. v1 only combines the explicitly supplied existing raster archives with the new archives it creates.
- Reusing another installed release to avoid downloads or deciding how several installed releases share disk space.
- Custom data preparation inside final release directories, including custom-sampler exceptions.
- Resume ledgers, automatic dependency analysis, new databases, separate validation systems, and new data formats for raster or point arrays.

v1 records file origins and preparation settings. Comparing those records across releases and automatically preparing updates will be implemented when a later release needs them.

The required saved observation pairs, all four download filters, and uncompressed ZIP packaging are settled requirements. They are not open review questions.

Two working assumptions remain explicit. First, a user may need a newer `movebench` package to use a future release and its new reuse features; their older downloaded data should remain usable. Second, the supplied rasters and point arrays are accepted as corresponding to the stated preparation inputs. This work does not re-audit that scientific relationship.

The hosting directory and URL layout are settled in section 9. Before publication, verify that the web server serves the `1.0.0/` subdirectory and the reorganized ZIPs at their stated URLs, that there is sufficient space for newly created ZIPs, and that the hosted files support HTTP range requests. These are deployment facts to verify, not reasons to expand the release software. The mechanism for future local storage savings remains deliberately undecided.

## 11. Known unavailable study/interval combinations

Put the following 21 entries in the recipe's `unsupported` mapping. They are accepted exclusions for v1, not unfinished preparation jobs. The reasons concern training observations from the same animal.

The existing selection rules accept intervals of 30–90 minutes for 1h, 6–18 hours for 12h, and 3.5–10.5 days for 7d. A usable starting observation also needs an earlier observation in the same continuous track segment to establish the animal's direction. Preserve these rules.

| Study | Interval | Reason to record |
|---|---|---|
| `bastillerousseau_9eaf99f2_chelonoidis_hoodensis` | 1h | Shortest separation between training observations is 11.97 hours; none fit 30–90 minutes. |
| `beck_0b812dab` | 1h | Shortest separation is 3.92 hours; none fit 30–90 minutes. |
| `boyce_3a171441` | 1h | Shortest separation is 1.96 hours; none fit 30–90 minutes. |
| `chynoweth_161b478c` | 1h | Shortest separation is 2 hours; none fit 30–90 minutes. |
| `eby_c5d8e38f` | 7d | Longest training track segment after applying the existing gap rule is 51.86 hours, below the required 84 hours. |
| `matthes_316cff40` | 1h | Shortest separation is 3 hours; none fit 30–90 minutes. |
| `pezzo_2f7d3d21` | 7d | Longest training track segment after applying the existing gap rule is 67.73 hours, below the required 84 hours. |
| `power_6360747f` | 1h | Shortest separation is 23.97 hours; none fit 30–90 minutes. |
| `power_6360747f` | 12h | Shortest separation is 23.97 hours; none fit 6–18 hours. |
| `power_b06f7d4d` | 1h | Shortest separation is 5.96 hours; none fit 30–90 minutes. |
| `prugh_e7808391_canis_latrans` | 1h | The sole pair within 30–90 minutes starts at the animal's first observation, so its incoming direction cannot be determined. No training examples remain. |
| `prugh_e7808391_lynx_rufus` | 1h | Shortest separation is 2.22 hours; none fit 30–90 minutes. |
| `scasta_2facc53d` | 1h | Shortest separation is 2 hours; none fit 30–90 minutes. |
| `wicks_d7a990d0` | 1h | Shortest separation is 4.96 hours; none fit 30–90 minutes. |
| `aikens2024_pronghorn` | 1h | Shortest separation is 2 hours; none fit 30–90 minutes. |
| `aikens2025_pronghorn` | 1h | Shortest separation is 2 hours; none fit 30–90 minutes. |
| `amtdeer_wgs84` | 1h | Shortest separation is 5.96 hours; none fit 30–90 minutes. |
| `cozzi2016_hyena` | 1h | Shortest separation is 1.95 hours; none fit 30–90 minutes. |
| `hooten2018_mountain_lion_am80` | 1h | Shortest separation is 2.96 hours; none fit 30–90 minutes. |
| `potts2022_pig` | 1h | Shortest separation is 1.95 hours; none fit 30–90 minutes. |
| `tsavo_lions` | 1h | Shortest separation is 4 hours; none fit 30–90 minutes. |

Old raster files exist for Pezzo at 7d and tsavo_lions at 1h. Their presence does not make those combinations available under the current trajectories and selection rules. Do not infer availability from files on disk or perform cleanup as part of this release work.
