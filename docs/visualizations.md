# Reproducing benchmarks and visualizations

[Back to getting started](../README.md#advanced-options)

Use a source checkout for the experiment definitions and visualization scripts.
Run the commands from the repository root and set the same data directory used
for downloads:

```bash
pip install -e '.[plotting]'
export MOVEBENCH_DATA_ROOT=/path/to/data
```

To reproduce the main figure from published scores, skip to
[official baseline scores and figures](#official-baseline-scores-and-figures).
You do not need to train the models again.

## Running the benchmark

Experiment definitions live in [experiments](../experiments/).
The full benchmark needs data for all its selected intervals and layers; the
getting-started guide downloads only a subset. The main experiment uses
AlphaEarth at all four horizons, including the deepSSF GPU backend and shared
MoveFormer. Install MoveFormer's dependencies and download the inputs for a
smaller run on MoveBench-Mini:

```bash
pip install -e '.[moveformer]'
movebench download points --release 1.0.0 --studies mini \
  --timescales 1h 12h 1d 7d --layers alphaearth_embeddings
movebench download rasters --release 1.0.0 --studies mini \
  --timescales 1h 12h 1d 7d --layers alphaearth_embeddings

movebench bench run experiments/moveformer_full_trainonly.py --release 1.0.0 --studies mini
movebench bench run experiments/main_results.py --release 1.0.0 --studies mini
```

Run the second benchmark command after shared training finishes. deepSSF's GPU
backend requires CUDA and enough GPU memory for the selected study's AlphaEarth
tiles; see [deepSSF data backends](deepssf.md). Replace `mini` with `all` in the
download and training/evaluation commands for the full benchmark. A shared model
trained on `mini` is a different model from one trained on all studies.

Set `release` and optionally `data_root` in the experiment file, or override them
with `--release` and `--data-root`. Use `--unversioned` for studies you ingested
outside a release. Use the same selection when running reports or figures so they
read the matching data and results.

The [covariate comparison experiment](../experiments/covariate_comparison.py)
uses additional environmental layers and the WebDataset backend for deepSSF.
Download those layers and [pack the raster caches](deepssf.md#webdataset) before
running it.

### Shared MoveFormer

Shared MoveFormer uses one model trained on several studies. Train that model first, then use the second command to make predictions and calculate benchmark scores:

```bash
movebench bench run experiments/moveformer_full_trainonly.py --release 1.0.0 --studies mini
movebench bench run experiments/main_results.py --release 1.0.0 --studies mini --methods moveformer_full_predictonly
```

Wait for training to finish before running prediction. The prediction command only loads an already trained model; it cannot start training for you. The shared MoveFormer results in `main_results.py` also need this training step.

Use `--studies mini` to train on MoveBench-Mini, or `--studies all` to train on all available studies.

If you want results for only some studies, use `trained_on_studies` in the prediction experiment to say which studies the saved model was trained on. For example, `studies="mini"` with `trained_on_studies="all"` generates results for MoveBench-Mini using the model trained on all studies. This is also useful when rerunning predictions for a few studies that failed.

If you leave out `trained_on_studies`, MoveBench looks for a model trained on the studies selected for prediction. Keep this setting fixed when adding more prediction studies so MoveBench can use the same model and skip finished results. Each study you predict for must be in the model's training study list.

To repeat work, add `--rerun` to the command you want to repeat:

- On the prediction command, it replaces results for the studies you requested.
- On the training command, it trains a new shared model and deletes the study results made with the old model. Run prediction again afterward. MoveBench will refuse to replace a model while a prediction job is using it.

If training stopped after saving the model but before writing its summary, repeat the training command without `--rerun`. It will load the saved model and finish the summary, keeping existing predictions. If the saved model is missing, it must train again and clear the old predictions.

**Inspect benchmark state (Optional):**

```bash
movebench bench plan experiments/main_results.py --release 1.0.0 --studies mini
movebench bench summary --release 1.0.0 --studies mini
movebench bench status --release 1.0.0 --studies mini
movebench bench report --release 1.0.0
```

## Official baseline scores and figures

Each release's `baseline_scores.csv` contains the saved `main_results` scores,
animal counts, and study grouping metadata. Release downloads install it beside
`release.yaml` under `<data_root>/releases/<release>/`.

If you followed the getting-started guide, these files are already installed.
Otherwise, a trajectory download for a single study also installs them:

```bash
movebench download trajectories --release 1.0.0 --studies acacio_967b7813
```

The main figure and appendix table use this published CSV by default:

```bash
python -m visualizations.plot_energy_scores_by_distance_group \
  --release 1.0.0 --scores-source release \
  --output-stem results/figures/main_results
python -m visualizations.generate_final_two_row_latex_table \
  --release 1.0.0 --scores-source release \
  --output results/figures/main_results.tex
```

The figure command writes PNG, PDF, and aggregated CSV files. The table command
writes LaTeX. Parent output directories are created automatically.

With `--scores-source release`, the distance-group figure uses each study's saved
species, taxonomic group, median maximum displacement (km), distance bin, and panel.
It needs only `release.yaml` and `baseline_scores.csv`, so its scores and groups
do not depend on which trajectories are installed locally.

## Plot local results

Select `--scores-source local` to use saved benchmark runs in your checkout:

```bash
python -m visualizations.plot_energy_scores_by_distance_group \
  --release 1.0.0 --scores-source local --refresh-cache \
  --output-stem results/figures/local_main_results
python -m visualizations.generate_final_two_row_latex_table \
  --release 1.0.0 --scores-source local \
  --output results/figures/local_main_results.tex
```

With `--scores-source local`, grouping is calculated from the selected data's
trajectories, [study_citations.csv](../visualizations/study_citations.csv), and
[movebench_traits.csv](../visualizations/movebench_traits.csv). Override those CSVs
with `--citations-csv` and `--traits-csv`. Use `--scores-source local --unversioned`
for unversioned data. Plot caches record the selected release, data directory,
and score source; `--refresh-cache` refreshes results after additional local runs.

The covariate-ablation figure uses completed local runs from
`experiments/covariate_comparison.py`, together with the no-movement and random-walk
baselines from `experiments/main_results.py`:

```bash
python -m visualizations.plot_covariate_ablation --release 1.0.0 \
  --output-stem results/figures/covariate_ablation
```

The fixed paper figures select the benchmark's named experiments and methods.
For a custom experiment, use `load_results(experiment_module_path=...)` as shown
in the [CLI guide](../README.md#using-movebench-cli), or use `movebench bench report`
to inspect the runner's reports.

## Export baseline scores as a maintainer

Maintainers can export the table after finalizing the data and completing the
official runs. Run this command from the repository root:

```bash
python -m scripts.export_baseline_scores --release 1.0.0 \
  --data-root /path/to/data \
  --output /path/to/publication/1.0.0/baseline_scores.csv
```

The exporter calculates grouping metadata once from the release trajectories and
the checked-in citation and traits CSVs, and repeats it on each study's score rows.
It rejects scored plot studies without grouping metadata. The exporter reads
saved scores without rerunning models. It includes completed results only, so
review benchmark coverage before publishing. Publish the CSV
beside the release's `release.yaml` before distributing code that downloads it;
the exporter refuses to overwrite an existing file.

`n_individuals` is the number of distinct eligible animals per study and test
split for the main figure, across its methods and timescales. It follows the
figure's no-movement-baseline exclusions and repeats across the study/split's
score rows. Deduplicate by `study_id` and `split_key` before summing counts. These
counts describe the full published comparison, not arbitrary method/timescale
subsets. Study counts are calculated from participating studies with positive
animal counts.
