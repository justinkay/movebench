<img width="1920" height="1080" alt="movebench-map-loading-stats-poster" src="https://github.com/user-attachments/assets/e8a9f6bc-d9aa-4aa1-851d-8a4b0a548640" />

<p align="center">
  <a href="https://data.csail.mit.edu/movebench/">[Website]</a>
  <a href="https://arxiv.org/abs/2609.15780">[Paper]</a>
</p>

<p align="center">
  <strong>NeurIPS 2026 Evaluations &amp; Datasets Best Paper</strong>
</p>


# Getting started

Follow this guide in the [getting-started notebook](https://github.com/justinkay/movebench/blob/main/notebooks/getting_started.ipynb).

On this page:

1. [Installation](#installation)
2. [Downloading data](#downloading-data)
3. [Using MoveBench (Python)](#using-movebench-python)
4. [Using MoveBench (CLI)](#using-movebench-cli)
5. [Advanced options](#advanced-options)

## Installation

Install MoveBench via `pip`:

```bash
pip install movebench
```

If you have already installed it, please check that you have the latest version:

```bash
python -c "import movebench; print(movebench.__version__)"
# To update the installed package:
pip install -U movebench
```

If you plan to edit or contribute to MoveBench, you should install from source:

```bash
git clone git@github.com:justinkay/movebench.git
cd movebench
pip install -e .
```

## Downloading data

MoveBench contains trajectory data from 147 different movement studies. Trajectories are also preprocessed into _steps_ at four time horizons: 1 hour, 12 hours, 1 day, and 7 days. A step is a pair of observations of an individual animal separated by approximately this temporal duration. The task in MoveBench is to predict the end location of each step, given its starting location and environmental conditions.

As an illustrative example, throughout this guide we will use the white stork data from [this study](https://link.springer.com/article/10.1186/s40462-022-00328-3), identified as `acacio_967b7813`. We will forecast their locations 12 hours ahead using two environmental covariates: vegetation greenness (NDVI) and elevation (DEM).

Use `movebench download` from the command line to download data. Three data types can be downloaded: `trajectories`, `points`, and `rasters`, described below.

Use the following options to select downloads. `--timescales` and `--splits` apply to point and raster downloads; trajectory downloads include all saved steps for the selected studies:

| Option | Selects | Example |
| --- | --- | --- |
| `--studies` | Study IDs from the [study table](https://data.csail.mit.edu/movebench/data.html#studies) | `--studies acacio_967b7813` |
| `--timescales` | Forecast horizons: `1h`, `12h`, `1d`, or `7d` | `--timescales 12h` |
| `--splits` | Data subsets: `train`, `test_temporal`, or `test_individual` | `--splits train test_temporal` |

Multiple values can be separated by spaces or commas. Omitting these selections downloads all available splits, studies, and timescales for the chosen data type. Most users will want to start with a subset.

By default, data are stored in `data/`. You can also provide an alternate destination with `--data-root path/to/data/` or by setting the `MOVEBENCH_DATA_ROOT` environment variable.

```bash
export MOVEBENCH_DATA_ROOT="$PWD/data"
```

### Trajectory and step download

To download the stork trajectories and saved forecast steps:

```bash
movebench download trajectories --studies acacio_967b7813
```

Within your data directory, trajectories are organized as follows:

```text
releases/1.0.0/studies/
    {study_name}/
        trajectories.csv      # raw trajectories included in the benchmark
        manifest.json         # step preparation metadata
        steps-1h.csv          # official 1 hour forecast pairs
        steps-12h.csv         # official 12 hour forecast pairs
        steps-1d.csv          # official 1 day forecast pairs
        steps-7d.csv          # official 7 day forecast pairs
```

Note that some studies do not have valid steps at every horizon.

`trajectories.csv` and each step file contain three subsets: `train`, `test_temporal`, and `test_individual`. The test sets are the official versioned test sets at each time horizon. Forecast-horizon-specific training sets are provided for convenience, since many movement methods train on steps as well; however, algorithms are free to use whichever training data they like, including the unthinned data in `trajectories.csv`.

### Covariate download

MoveBench provides up to 160 prepared covariates for each GPS observation, at each of the four officially supported timescales (1h, 12h, 1d, 7d). Covariates can be downloaded in two forms: _rasters_ and _point stores_.

Rasters are dense spatial grids of covariate values nearby an animal's observation. The spatial extent of each raster is scaled to match the training movement statistics of each study at the chosen forecast horizon; at any point, they cover the nearby region the animal is likely to move within during the forecast horizon.

Point stores are sets of covariate vectors at subsampled points within a raster's spatial extent. These points can be used as _candidate_ movement locations by [step selection](https://besjournals.onlinelibrary.wiley.com/doi/10.1111/2041-210X.12528) style methods. They are sampled from parametric step-length and turn-angle distributions fit to each study's training movements at a given forecast horizon. The provided point stores include covariates for observed locations as well as 100 additional candidate locations per observation.

For the stork example, download NDVI and DEM point stores and rasters for the 12-hour horizon:

```bash
movebench download points --studies acacio_967b7813 --timescales 12h --layers ndvi dem
```

```bash
movebench download rasters --studies acacio_967b7813 --timescales 12h --layers ndvi dem
```

Point and raster downloads also include the required trajectory files and release settings. Repeating a download skips unchanged files.

Covariate data are stored alongside each study's trajectories in directories named `points` and `rasters`. Candidate selection metadata (_e.g._, fitted parametric distribution parameters) is also downloaded alongside `points`. See the [covariate catalog](https://data.csail.mit.edu/movebench/data.html#covariates) for available covariates, their IDs, and their storage requirements.

### Other selections

Use `mini` to select the 10 studies in MoveBench-Mini, or `all` to select every study:

```bash
movebench download trajectories --studies mini
movebench download trajectories --studies all
```

The same study selections work with point and raster downloads.

Alternatively, download all v1.0.0 trajectories as a [zip file](https://data.csail.mit.edu/movebench/1.0.0/trajectories.zip) (2.6 GB). Extract it into `releases/1.0.0/` within your data directory.

## Using MoveBench (Python)

### Data loading

We provide PyTorch data loaders for steps, point stores, and rasters. Create a `Study` for the stork data and reuse these settings throughout the examples:

```python
from movebench import Study

STUDY_ID = 'acacio_967b7813'
TIMESCALE = '12h'
LAYERS = ['ndvi', 'dem']
split = 'train'

study = Study(STUDY_ID, release='1.0.0')
study
```

The loaders below use the training split. In the shape comments, `B` is batch size, `C` is the number of environmental channels, `P` is the number of candidate locations, and `H` and `W` are raster height and width.

**Steps:** `study.step_loader()` returns forecast starts and observed endpoints.

```python
step_loader = study.step_loader(TIMESCALE, split=split)

# get the first batch
batch = next(iter(step_loader))

point_ids = batch['point_id_start']      # [B], unique IDs for each step
x = batch['start_lonlat']                # [B, 2], longitude/latitude degrees
bearing = batch['start_bearing_rad']     # [B], incoming direction in radians
y = batch['truth_xy_m']                  # [B, 2], east/north meters
print(point_ids.shape, x.shape, bearing.shape, y.shape)
```

**Point stores:** `study.step_candidate_loader()` adds environmental and movement features at candidate locations. Here we select NDVI and DEM for the stork study.

```python
point_loader = study.step_candidate_loader(TIMESCALE, layers=LAYERS, split=split)
batch = next(iter(point_loader))

x = batch['env']                         # [B, C, P]
valid = batch['valid']                   # Boolean [B, C, P]
movement = batch['move']                 # [B, 3, P], step length, log step length, and turn angle to reach each candidate
candidates = batch['candidate_xy_m']     # [B, P, 2], east/north meters
y = batch['truth_xy_m']                  # [B, 2], observed endpoint
print(x.shape, valid.shape, movement.shape, candidates.shape, y.shape)
```

**Rasters:** `study.step_raster_loader()` returns environmental grids and observed endpoint targets for the same forecast steps.

```python
raster_loader = study.step_raster_loader(TIMESCALE, layers=LAYERS, split=split)
batch = next(iter(raster_loader))

x = batch['env']                         # [B, C, H, W]
valid = batch['valid']                   # Boolean [B, C, H, W]
y = batch['target_hw']                   # [B, H, W], endpoint cell mask
truth = batch['truth_xy_m']              # [B, 2], continuous east/north meters
print(x.shape, valid.shape, y.shape, truth.shape)
```

### Evaluation

MoveBench exposes an evaluation API that accepts three types of predictions: a single point (`deterministic`), a weighted set of points (`discrete`), or a spatial grid (`grid`).

Every prediction format uses one dictionary with `prediction_kind`, `geometry`, and `point_id_start`, plus these fields:

| `prediction_kind` | Fields and shapes |
| --- | --- |
| `deterministic` | `dx_m` and `dy_m`: `[N]` each, east/north offsets in meters |
| `discrete` | `coords_m`: `[N, P, 2]`, east/north offsets in meters; `probs`: `[N, P]`, probabilities summing to 1 per step |
| `grid` | `scores`: `[N, H, W]`, unnormalized log weights; `pixel_size_m`: scalar from the loader's dataset. Use the dataset's `output_hw` for `H, W`; evaluation normalizes across cells. |

As an illustrative example, we will generate random predictions for the stork study's temporal test split. Keep the `study`, `TIMESCALE`, and `LAYERS` settings from above, run this shared setup, and then choose any of the three snippets below:

```python
from collections import defaultdict
import torch
from movebench.geometry import LOCAL_GEOMETRY

split = 'test_temporal'
```

Each snippet collects predictions over the complete split and uses `point_id_start` to associate them with the correct ground-truth observations. `N` is the total number of predictions after concatenating batches.

**Deterministic (point) predictions:** pick a random location relative to each forecast start. Predict that point.

```python
loader = study.step_loader(TIMESCALE, split=split, shuffle=False)

# one 'chunk' of predictions per batch, to be concatenated later
chunks = defaultdict(list)

with torch.no_grad():
    for batch in loader:
        B = len(batch['point_id_start'])
        xy_m = 100 * torch.randn(B, 2)   # [B, 2], east/north offsets in meters

        # append point IDs and predicted locations to chunks
        chunks['point_id_start'].append(batch['point_id_start'])
        chunks['dx_m'].append(xy_m[:, 0])  # [B]
        chunks['dy_m'].append(xy_m[:, 1])  # [B]

# concatenate all predictions into long tensors
predictions = {key: torch.cat(values, dim=0) for key, values in chunks.items()}
predictions.update(prediction_kind='deterministic', geometry=LOCAL_GEOMETRY)

# call the evaluate API
per_step, metrics = study.evaluate(predictions, timescale=TIMESCALE, split=split)
print(metrics)
```

**Discrete predictions:** assign random probabilities to the stored candidate locations. Exclude the observed endpoint from the forecast candidates with `include_observed_endpoint=False`.

```python
# note we only include sampled candidate points, NOT the observed endpoint itself, which a deployed model would not have access to
loader = study.step_candidate_loader(
    TIMESCALE, layers=LAYERS, split=split, shuffle=False,
    include_observed_endpoint=False,
)
chunks = defaultdict(list)

with torch.no_grad():
    for batch in loader:
        xy_m = batch['candidate_xy_m']   # [B, P, 2], stored candidate locations
        B, P, _ = xy_m.shape
        probs = torch.randn(B, P).softmax(dim=-1)  # [B, P], sums to 1 per step

        chunks['point_id_start'].append(batch['point_id_start'])
        chunks['coords_m'].append(xy_m)
        chunks['probs'].append(probs)

predictions = {key: torch.cat(values, dim=0) for key, values in chunks.items()}
predictions.update(prediction_kind='discrete', geometry=LOCAL_GEOMETRY)

per_step, metrics = study.evaluate(predictions, timescale=TIMESCALE, split=split)
print(metrics)
```

**Grid predictions:** assign random probabilities to the cells of each raster, then pass their logarithms as grid scores.

```python
from tqdm import tqdm # progress bar


loader = study.step_raster_loader(TIMESCALE, layers=LAYERS, split=split, shuffle=False)
chunks = defaultdict(list)

with torch.no_grad():
    for batch in tqdm(loader, desc="Batch"):
        B, _, H, W = batch['env'].shape
        probs = torch.randn(B, H * W).softmax(dim=-1).reshape(B, H, W)

        chunks['point_id_start'].append(batch['point_id_start'])
        chunks['scores'].append(probs.log())  # [B, H, W], log probabilities

predictions = {key: torch.cat(values, dim=0) for key, values in chunks.items()}
predictions.update(prediction_kind='grid', geometry=LOCAL_GEOMETRY)
predictions['pixel_size_m'] = loader.dataset.pixel_size_m  # scalar, meters per cell

per_step, metrics = study.evaluate(predictions, timescale=TIMESCALE, split=split)
print(metrics)
```

`per_step` is a list of dictionaries containing `point_id_start`, `step_index`, `energy_score`, `accuracy`, and `calibration`. `metrics` is a dictionary with mean scores and total, scored, and excluded step counts. Energy scores are in meters.

### Using baseline models

Instantiate the baseline models from the benchmark (iSSF, deepSSF, and MoveFormer) as follows. Here we show a simple example of a forward pass on one batch for use in a PyTorch training loop. These examples use the training loaders created in the data-loading section.

**iSSF** scores the candidates in a point-loader batch:

```python
from movebench.models.ssf import LinearStepSelect

issf = LinearStepSelect(c_env=point_loader.dataset.c_env)
batch = next(iter(point_loader))
scores = issf(batch)                         # [B, P], candidate log weights
```

**deepSSF** uses a custom Dataset that wraps a raster dataset to add time and bearing inputs:

```python
from torch.utils.data import DataLoader

from movebench.datasets.deepssf import DeepSSFDataset
from movebench.models.deepssf import DeepSSF

raster_data = raster_loader.dataset
loader = DataLoader(DeepSSFDataset(raster_data.rasters), batch_size=32, shuffle=True)
deepssf = DeepSSF(
    env_channels=len(raster_data.band_ids), image_dim=raster_data.output_hw[0],
    pixel_size_m=raster_data.pixel_size_m,
)
spatial, time, bearing, target = next(iter(loader))
scores = deepssf((spatial, time, bearing)).sum(dim=-1)  # [B, H, W], grid log weights
```

**MoveFormer** uses sequences of observations. It also has additional dependencies; install them with `pip install 'movebench[moveformer]'`:

```bash
pip install 'movebench[moveformer]'
```

```python
from movebench.datasets.moveformer import sequence_loader
from movebench.models.moveformer import build_moveformer

dataset = study.moveformer_dataset(
    timescale=TIMESCALE, split='train', max_len=64, min_len=1,
    subset_band_ids=point_loader.dataset.band_ids,
)
loader = sequence_loader(dataset, batch_size=8, shuffle=True, seed=0, num_workers=0)
moveformer = build_moveformer(cov_dim=dataset.cov_dim, max_len=64)
batch = next(iter(loader))
scores, loss, metrics = moveformer(batch)     # scores [B, L, P]; L = sequence length
```

## Using MoveBench (CLI)

Benchmarking can also be run through the command line interface. This is useful for launching and tracking a large number of experiments. Our benchmark runner will track experiment completion and only launch jobs that are still incomplete.

Experiments are defined through Python configuration files containing a dictionary named `EXPERIMENT`. As an example, save the following as `baseline_experiment.py` to find and evaluate a correlated random walk and iSSF model on the same stork study and 12-hour forecast horizon:

```python
EXPERIMENT = {
    'name': 'baseline_comparison',
    'release': '1.0.0',
    'studies': ['acacio_967b7813'],
    'timescales': ['12h'],
    'covariate_sets': ['lite'],
    'methods': [
        'baseline_randomwalk',   # CRW
        'issf_linear',           # iSSF
    ],
}
```

For this study, `lite` selects the NDVI and DEM covariates downloaded above. Use `bench plan` to inspect runnable and blocked runs before launching:

```bash
# Inspect the number of runnable and blocked runs.
movebench bench plan baseline_experiment.py
```

```bash
# Train and evaluate the selected studies, timescales, covariates, and methods.
movebench bench run baseline_experiment.py
```

```python
# inspect results
from movebench.bench.results import load_results

results = load_results(experiment_module_path="baseline_experiment.py")

results[
    [
        "method",
        "split_key",
        "energy_score",
        "accuracy",
        "calibration",
        "n_steps_scored",
    ]
].sort_values(["split_key", "energy_score"])
```

Edit `studies`, `timescales`, `covariate_sets`, and `methods` in the experiment file to define a larger experiment. `--studies` also accepts `all` or individual study IDs, and `--methods` accepts multiple method names separated by spaces. Use `--data-root` if your downloads are in a different directory. Already-completed runs will be skipped and can be repeated by supplying `--rerun`.

By default, benchmark results are stored in `results/` under the package root. Use `--results-root path/to/results/` or set `MOVEBENCH_RESULTS_ROOT` to select another directory.

You can also [implement your own method](https://github.com/justinkay/movebench/blob/main/docs/implementing_methods.md) and use the benchmark runner to evaluate it across studies.

## Advanced options

- [Ingest your own study](https://github.com/justinkay/movebench/blob/main/docs/ingesting_studies.md)
- [Implement your own benchmark method](https://github.com/justinkay/movebench/blob/main/docs/implementing_methods.md)
- [Download environmental data with Google Earth Engine](https://github.com/justinkay/movebench/blob/main/docs/gee.md)
- [Run jobs with Slurm](https://github.com/justinkay/movebench/blob/main/docs/slurm.md)
- [Use deepSSF with WebDataset or GPU caching](https://github.com/justinkay/movebench/blob/main/docs/deepssf.md)
- [Reproduce benchmarks and visualizations](https://github.com/justinkay/movebench/blob/main/docs/visualizations.md)
