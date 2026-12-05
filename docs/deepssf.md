# deepSSF with WebDataset and GPU caching

[Back to getting started](../README.md#advanced-options)

The [getting-started guide](../README.md#using-baseline-models) demonstrates a
forward pass with `DeepSSFDataset`. 

For benchmark training, this is very slow because the data loader must open many small files per batch. We include two two
data backends for deepSSF that can be used to speed this up. Select which to usewith the `deepssf_data` entry in the experiment dictionary. The options are:

| Setting | Data preparation | Covariates | Hardware |
| --- | --- | --- | --- |
| `"wds"` (default) | WebDataset (WDS). This "packs" normalized raster samples into tar shards on disk, with many batches included in one tar file, reducing i/o | Any supported selection | Uses CUDA when available; can run on CPU |
| `"gpu"` | Load source AlphaEarth tiles into GPU memory and sample grids directly on the GPU during training. In theory, this could also work for other tiled layers, but we only implemented it for AlphaEarth (PRs welcome!). | AlphaEarth only | Requires CUDA and enough GPU memory for the tiles and model |

Both backends use the release's saved movement steps. The backend choice controls
data loading; choosing `"wds"` still allows the model to train on a GPU.

Run the examples from a source checkout, with `MOVEBENCH_DATA_ROOT` pointing to
your data directory. The layer YAML used for packing lives in the repository.

## WebDataset

For the 12-hour stork example, download NDVI and DEM point stores and rasters:

```bash
movebench download points --release 1.0.0 \
  --studies acacio_967b7813 --timescales 12h --layers ndvi dem
movebench download rasters --release 1.0.0 \
  --studies acacio_967b7813 --timescales 12h --layers ndvi dem
```

The point download supplies the training statistics used to normalize rasters.
Pack all available splits into WebDataset shards with the matching layer configuration:

```bash
movebench pack --release 1.0.0 \
  --studies acacio_967b7813 --timescales 12h \
  --layers-config configs/layers/lite_12h_12h.yaml
```

Packing writes caches beneath the study's `cache/` directory. Completed caches
are skipped and interrupted packing resumes by default. `--build-workers`
controls packing concurrency; `--splits` can restrict which splits are packed.
Training and evaluation need caches for their respective splits.

Save this as `deepssf_wds_experiment.py`:

```python
EXPERIMENT = {
    "name": "deepssf_storks_wds",
    "release": "1.0.0",
    "studies": ["acacio_967b7813"],
    "timescales": ["12h"],
    "covariate_sets": ["lite"],
    "methods": ["deepssf"],
    "deepssf_data": "wds",
}
```

```bash
movebench bench plan deepssf_wds_experiment.py
movebench bench run deepssf_wds_experiment.py
```

The packed channels must include the experiment's selected covariates, and the
grid dimensions must match the model's `image_dim` (101 by default). The default
packing settings already match the default benchmark model.

To pack every layer for a release, download all required point and raster data
first, then omit `--layers-config` so packing uses the release's saved settings:

```bash
movebench pack --release 1.0.0 --studies mini --timescales 1h 12h 1d 7d
```

For an [ingested study](ingesting_studies.md), select unversioned data and the
configuration used to download and extract its features:

```bash
movebench pack --unversioned --studies my_study --timescales 12h \
  --layers-config configs/layers/my_layers.yaml
```

## GPU caching

The GPU backend reads AlphaEarth tiles directly and does not require WebDataset
packing or point stores. Download the tiles for the study and forecast horizon:

```bash
movebench download rasters --release 1.0.0 \
  --studies acacio_967b7813 --timescales 12h --layers alphaearth_embeddings
```

Save this as `deepssf_gpu_experiment.py`:

```python
EXPERIMENT = {
    "name": "deepssf_storks_gpu",
    "release": "1.0.0",
    "studies": ["acacio_967b7813"],
    "timescales": ["12h"],
    "covariate_sets": ["alphaearth_only"],
    "methods": ["deepssf"],
    "deepssf_data": "gpu",
}
```

Run with a CUDA-enabled PyTorch installation on a GPU machine:

```bash
movebench bench plan deepssf_gpu_experiment.py
movebench bench run deepssf_gpu_experiment.py
```

The cache loads the study's AlphaEarth tiles into GPU memory at startup, storing
their 64 channels in float16 along with validity masks. It also needs memory for
the model, batches, and training state. Reducing batch size does not reduce the
tile cache itself. For studies whose tiles do not fit, use the WebDataset backend
and pack AlphaEarth samples instead. Selections containing NDVI, DEM, or other
non-AlphaEarth layers must also use WebDataset.

To submit either experiment to a cluster, use `movebench slurm bench run` with
the same experiment file and your [Slurm configuration](slurm.md). The registered
deepSSF method requests one GPU by default.
