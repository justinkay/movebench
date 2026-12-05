# Using Slurm

[Back to getting started](../README.md#advanced-options)

`movebench ingest` and the download commands run locally. The heavier downstream steps have Slurm launchers that accept shared defaults via `--slurm-config`.

Run the commands from a source checkout with MoveBench installed in the active
Python environment. The launcher uses that Python executable on worker nodes,
so the environment, checkout, experiment files, and data directory must be
accessible there. Set `MOVEBENCH_DATA_ROOT` to an absolute path on shared storage.

## Configure cluster resources

Create a Slurm configuration for your cluster, using
[configs/slurm](../configs/slurm/) as examples. For example, save the following
as `slurm.yaml` and replace the partition and account values:

```yaml
defaults:
  partition: YOUR_PARTITION
  account: YOUR_ACCOUNT
  time: 1-00:00:00
  mem: 64GB
  cpus_per_task: 16
commands:
  bench:
    max_cpu_jobs: 8
    max_gpu_jobs: 4
    log_dir: results/slurm/bench
  extract:
    max_concurrent_jobs: 8
    log_dir: results/slurm/extract
  pack:
    max_concurrent_jobs: 8
    log_dir: results/slurm/pack
```

Command-specific settings override `defaults`, and explicit CLI flags override
the YAML. Benchmark GPU requests come from each method's registration unless
overridden with `--gpus-per-node`. Use an appropriate partition for the selected
methods. `--max-cpu-jobs` and `--max-gpu-jobs` limit concurrent tasks within each
resource group.

## Prepare data and run experiments

Extraction prepares [your own studies](ingesting_studies.md); published releases
already contain extracted point data. For an ingested study with downloaded
12-hour NDVI and DEM rasters:

```bash
movebench slurm extract \
  --layers-config configs/layers/lite_12h_12h.yaml \
  --sampler-config configs/samplers/issf_defaults.yaml \
  --studies my_study \
  --slurm-config slurm.yaml
```

For the published stork data downloaded in the getting-started guide, pack
[deepSSF WebDataset caches](deepssf.md#webdataset) with:

```bash
movebench slurm pack \
  --release 1.0.0 \
  --studies acacio_967b7813 \
  --timescales 12h \
  --layers-config configs/layers/lite_12h_12h.yaml \
  --slurm-config slurm.yaml
```

Run the `baseline_experiment.py` from the getting-started guide on Slurm:

```bash
movebench slurm bench run \
  baseline_experiment.py \
  --release 1.0.0 \
  --slurm-config slurm.yaml
```

Add `--dry-run` to preview submission without launching jobs. Use
`movebench bench plan baseline_experiment.py` to inspect missing data before
submitting. The launcher waits for the submitted arrays to finish and reports
their status. Logs are written under the configured `log_dir`.

## MoveFormer

Prepare the AlphaEarth point stores, install the MoveFormer extra, and select the
training study set as described in the
[reproduction guide](visualizations.md#shared-moveformer).

MoveFormer also needs two separate commands on Slurm because it trains on multiple studies at one time. Submit training first (this will launch one job):

```bash
movebench slurm bench run experiments/moveformer_full_trainonly.py \
  --release 1.0.0 \
  --studies mini \
  --slurm-config slurm.yaml
```

Wait for the training job to finish, then submit prediction, which will launch one prediction job per study:

```bash
movebench slurm bench run experiments/main_results.py --methods moveformer_full_predictonly \
  --release 1.0.0 \
  --studies mini \
  --slurm-config slurm.yaml
```

Submitting both methods together will not make prediction wait for training. Once the model is ready, predictions for different studies can run in parallel.
