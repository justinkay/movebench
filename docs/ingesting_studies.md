# Ingesting your own study

[Back to getting started](../README.md#advanced-options)

Use a source checkout for this workflow, since the configuration examples live
in the repository. Run the commands from the repository root and choose a data
directory:

```bash
pip install -e .
export MOVEBENCH_DATA_ROOT="$PWD/data"
```

## Prepare a Movebank CSV

The CSV needs `timestamp`, `location-long`, `location-lat`, and
`individual-local-identifier` columns. `individual-id` can supply the individual
identifier when `individual-local-identifier` is absent. Underscore variants of
the column names are also accepted.

If the CSV has a `set` column, ingestion preserves its split assignments,
normalizing names such as `train`, `test_temporal`, and `test_individual`.
If no split assignments are supplied, ingestion divides each individual's track
at the midpoint of its time span: the first half is training data and the second
half is `test_temporal`. It does not create an individual holdout automatically.

You can also start from the
[MoveBench CSV bundle](https://drive.google.com/file/d/1kh-6EcgCx_ds_RBK9tJfKw5cbTaD6m8Y/view?usp=sharing).
The prepared, versioned benchmark data are available through the download
commands in the [getting-started guide](../README.md#downloading-data).

## Ingest the observations

Ingest one CSV with an explicit study ID:

```bash
movebench ingest /path/to/study.csv --study-id my_study
```

Or ingest a directory of CSVs, using each filename's stem as its study ID:

```bash
movebench ingest /path/to/movebank_csvs
```

Ingestion writes `trajectories.csv` and `manifest.json` under
`<data_root>/studies/<study_id>/`. These are unversioned studies. Use
`Study("my_study", release=None)` in Python and `--unversioned` with benchmark
and packing commands to select them.

`--dry-run` previews ingestion. Existing study directories are protected unless
you pass `--force`, which replaces them. `--max-individuals`, `--max-points`, and
`--random-seed` control individual subsampling; the defaults retain up to 1,000
individuals and stop selecting individuals after their cumulative observations
exceed 100 million.

## Prepare environmental features

Follow the [Google Earth Engine guide](gee.md) to obtain rasters. For example,
after authentication, use the existing 12-hour NDVI/DEM configuration:

```bash
movebench download gee --studies my_study \
  --layers-config configs/layers/lite_12h_12h.yaml

movebench extract --studies my_study \
  --layers-config configs/layers/lite_12h_12h.yaml \
  --sampler-config configs/samplers/issf_defaults.yaml
```

Extraction prepares candidate locations, point features, and training
normalization statistics. Use the same forecast horizon and raster settings
throughout preparation and evaluation. You can repeat `--layers-config` to
extract several configurations. Both commands use unversioned data by default.

For deepSSF, also follow the [WebDataset packing instructions](deepssf.md#webdataset).
For a custom layer configuration, copy an example in [configs/layers](../configs/layers/)
and pass the same configuration to download, extraction, and packing.

## Run an experiment

Save this as `my_study_experiment.py`:

```python
EXPERIMENT = {
    "name": "my_study",
    "release": None,
    "studies": ["my_study"],
    "timescales": ["12h"],
    "covariate_sets": ["lite"],
    "methods": ["baseline_randomwalk", "issf_linear"],
}
```

```bash
movebench bench plan my_study_experiment.py --unversioned
movebench bench run my_study_experiment.py --unversioned
```

This example uses the existing `lite` covariate selection and 12-hour settings.
Custom covariate selections belong in
[movebench/layers/selection.py](../movebench/layers/selection.py), and benchmark
forecast settings are defined in [movebench/bench/config.py](../movebench/bench/config.py).
Use the same data directory and unversioned selection when inspecting results.
