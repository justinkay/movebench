# Downloading environmental data with Google Earth Engine

[Back to getting started](../README.md#advanced-options)

Use this workflow to prepare environmental data for your own observations.
Published MoveBench releases already contain prepared covariates and can be
downloaded without an Earth Engine account.

Run these commands from a source checkout. First
[ingest your study](ingesting_studies.md), then install the optional Earth Engine
dependency:

```bash
pip install -e '.[gee]'
```

## Authenticate

Use an Earth Engine-enabled Google Cloud project that you have permission to
access. Authenticate and set its project ID:

```bash
earthengine authenticate --auth_mode=notebook
earthengine set_project YOUR_PROJECT_ID
```

Replace `YOUR_PROJECT_ID` with your project ID. The `notebook` authentication mode
can be used from a remote machine with a browser on your local computer.
MoveBench initializes Earth Engine using the saved credentials and default
project. See Google's [authentication guide](https://developers.google.com/earth-engine/guides/auth)
for project setup and other authentication modes.

## Select layers and download

Set the data directory containing the ingested study. For the same 12-hour NDVI
and DEM selection used in the getting-started guide:

```bash
export MOVEBENCH_DATA_ROOT=/path/to/data

movebench download gee \
  --studies my_study \
  --layers-config configs/layers/lite_12h_12h.yaml
```

To define a different selection, copy a YAML from [configs/layers](../configs/layers/)
and edit its `raster_params`, `layers`, and `chip_groups` sections. The
`raster_params.buffer.step_time` setting determines the forecast horizon.
[lite_12h_12h.yaml](../configs/layers/lite_12h_12h.yaml) is a small starting example;
[all.yaml](../configs/layers/all.yaml) selects a broader set of layers.

```bash
movebench download gee \
  --studies my_study \
  --layers-config configs/layers/my_layers.yaml
```

Existing successful downloads are skipped by default. `--n-workers` controls
download concurrency, and `--splits` restricts the observation groups.

## Local environmental layers

HII and Bioclim come from local TIFFs rather than Earth Engine. If your layer
configuration selects them, provide their directories in a paths configuration:

```yaml
data_root: /path/to/data
hii: /path/to/hii
bioclim: /path/to/bioclim
```

Set `MOVEBENCH_PATHS_CONFIG` to this file, or pass `--paths-config` to the download
command. HII files are named `hii_<year>-01-01.tif` for 2015–2020; Bioclim files are
named `wc2.1_30s_bio_<band>.tif` for bands 1–19. These local datasets are not needed
for the NDVI/DEM example above.

## Extract point features

After downloading rasters, use the same layer configuration to prepare point
stores and training statistics:

```bash
movebench extract \
  --studies my_study \
  --layers-config configs/layers/my_layers.yaml \
  --sampler-config configs/samplers/issf_defaults.yaml
```

`movebench download gee` and `movebench extract` use unversioned studies by
default. To work on an existing draft release, pass `--release <draft-version>`
to both commands. Its `release.yaml` must have `status: draft`; preparation
commands reject final releases.
