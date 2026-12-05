# Implementing a benchmark method

[Back to getting started](../README.md#advanced-options)

To add a method, write a Python class that can fit a model and make predictions, then list it in `METHODS` in [bench/config.py](../movebench/bench/config.py). MoveBench will save its predictions, calculate Energy Scores, and include the results in reports.

## Start with an existing method

Work in a source checkout installed with `pip install -e .`. Two existing methods
show the main interfaces:

- `NoMove` in [models/baselines.py](../movebench/models/baselines.py) predicts that
  the animal stays where it is. It needs no training and shows a deterministic
  prediction dictionary.
- `ISSFMethod` in [models/ssf.py](../movebench/models/ssf.py) trains a model on
  candidate locations, saves and restores its weights, and predicts over a grid.

Put your class in `movebench/models/my_method.py` and add its entry to `METHODS`
in [bench/config.py](../movebench/bench/config.py). This makes the method available
to the local runner and separately launched Slurm jobs.

## Write the fitting and prediction code

Your class needs three methods:

```python
class MyMethod:
    def __init__(self, *, model_config, hparams, seed):
        self.model_config = dict(model_config)
        self.hparams = dict(hparams)
        self.seed = int(seed)

    def fit(self, train, validation, *, work_dir, restore_from=None):
        # Build the model and train it, or load the saved model in restore_from.
        # Keep it on this object, for example as self.model_.
        return self

    def predict(self, data):
        # Use the fitted model to predict for every point in data.
        # Return a dictionary in one of the formats described below.
        ...
```

Use `__init__` to remember settings. Build the model and load its data in `fit`. MoveBench sets the Python, NumPy, and PyTorch random seeds before creating your object.

For each run that needs work, MoveBench calls `fit` once, then calls `predict` for each test dataset that needs predictions. `fit` should return `self`. Even a method that needs no training has a `fit` method, as `NoMove` shows. If your method only trains a model for later use, set `evaluates=False` in its registration and omit `predict`.

If you use PyTorch, keep the network on your method object, such as `self.model_`. PyTorch's `model.train()` switches the network into training mode; your method's `fit` still needs to perform the training itself.

## Load the data your method needs

For a method trained on one study, `train`, `validation`, and `data` are [DataSplit](../movebench/datasets/types.py) objects. A split is one part of a study's data, such as its training observations or its temporal test set. `validation` can be `None` if the method does not need it.

Each object tells you which split it describes (`split_key`), the study and environmental variables it uses (`metadata`), and where to find the prepared data (`inputs`). It does not load all the observations into memory. Use these helpers to read the data in the form your model needs:

| What you need | Helper |
| --- | --- |
| Forecast starts and observed endpoints | `steps.step_dataset(data)` and `steps.step_loader(...)` |
| Observation IDs in point-store order | `step_candidates.load_point_ids(data)` |
| Movement steps from the training data | `steps.training_steps(train)` |
| The fitted training movement sampler | `steps.training_sampler(train)` |
| Features at possible next locations, including the observed location | `step_candidates.step_candidate_dataset(data)` and `step_candidate_loader(...)` |
| Environmental features on a grid around each observation | `rasters.grid_dataset(data, ...)` |
| Prepared images for deepSSF | `models.deepssf.PreparedRasters(train, ...)` |
| Sequences of observations for MoveFormer | `moveformer.sequence_dataset(data, ...)` and `sequence_loader(...)` |

The `steps`, `step_candidates`, `rasters`, and `moveformer` modules are under
`movebench.datasets`. `ISSFMethod` shows how to use these helpers together. During
training, the candidate loader reads and normalizes environmental features, then
calls `make_model_batch` to assemble the model's inputs. With the default
`include_observed_endpoint=True`, the observed next location is the last
candidate. When forecasting directly over candidate locations, set
`include_observed_endpoint=False` so the answer is not included among the choices.
During grid prediction, `build_ssf_grid_artifact` uses the training dataset's
`make_model_batch` function for grid cells, keeping the environmental, movement,
and optional time features consistent.

If you call `make_model_batch` directly, pass environmental features that have already been normalized. For a batch with `N` observations, `C` environmental variables, and `P` possible locations, `env` and its validity mask have shape `[N, C, P]`; distances and angles have shape `[N, P]`. The function assembles the features without normalizing them again. See [step_candidates.py](../movebench/datasets/step_candidates.py) for the `timestamp_ns` argument used when `include_time=True`.

## Return predictions

Return a dictionary containing CPU tensors. Include `point_id_start`, with one unique 64-bit integer ID for every requested observation, and copy `geometry` from `data.metadata["geometry"]`. MoveBench uses the IDs to match each prediction to the observed movement. Return all requested predictions; MoveBench decides afterward which observations can be scored.

Choose one of these formats. Here, `N` is the number of observations, `P` is the number of possible locations, and `H` and `W` are the height and width of a grid:

| Prediction | `prediction_kind` | Fields to return |
| --- | --- | --- |
| One displacement per observation | `deterministic` | `dx_m[N]` and `dy_m[N]`, in meters |
| Probabilities for a list of locations | `discrete` | `coords_m[N, P, 2]` in meters and `probs[N, P]` |
| A log weight for each grid cell | `grid` | `scores[N, H, W]` and the cell width in meters, `pixel_size_m` |
| A probability for each grid cell | `grid` | `probs_hw[N, H, W]` and the cell coordinates, `x_coords_m[W]` and `y_coords_m[H]`, in meters |

Coordinates are east/north offsets from the forecast start. For a list of
locations, return nonnegative probabilities summing to one for each observation.
For a probability grid, each grid must sum to one. `NoMove` and `ISSFMethod`
return the first and third formats, respectively. See the
[evaluation examples](../README.md#evaluation) for complete prediction dictionaries.

## Tell MoveBench how to run your method

Add an entry to `METHODS` in [bench/config.py](../movebench/bench/config.py). For
example, this registers a method that reads point stores and training statistics:

```python
METHODS["my_method"] = {
    "key": "my_method",
    "implementation": "movebench.models.my_method:MyMethod",
    "artifact_requirement": "points",
    "requires_normalization_stats": True,
    "gpus": 0,
    "model": {},
    "hparams": {},
}
```

The main settings are:

- `implementation`: the Python module and class to import, such as `movebench.models.my_method:MyMethod`.
- `model` and `hparams`: the default model and training settings passed to your constructor.
- `artifact_requirement`: the kind of prepared data your method needs: `steps`
  for movement-only inputs, `points` for point stores, or `deepssf_cache` for the
  prepared deepSSF backends.
- `requires_normalization_stats`: whether the prepared data must include training means and standard deviations.

You can also set `gpus` to the number of GPUs a Slurm job should request. Your method must still choose its own PyTorch device. Reports will include a newly registered method without changes to the plotting code.

After implementing the class, save an experiment as `my_method_experiment.py`:

```python
EXPERIMENT = {
    "name": "my_method_comparison",
    "release": "1.0.0",
    "studies": ["acacio_967b7813"],
    "timescales": ["12h"],
    "covariate_sets": ["lite"],
    "methods": ["baseline_randomwalk", "my_method"],
}
```

With the [getting-started downloads](../README.md#downloading-data) in place:

```bash
movebench bench plan my_method_experiment.py
movebench bench run my_method_experiment.py
```

Use the [results and visualization guide](visualizations.md) to inspect scores
or the [Slurm guide](slurm.md) to launch the same experiment on a cluster.

## Save and load trained models

A checkpoint is a file containing a trained model and its training results. When `restore_from` is `None`, `fit` should train a new model. Otherwise, it must load the model specified by `restore_from`. If loading fails, let the error stop the run. Starting training instead would produce a different model from the one MoveBench expects to reuse.

Use `save_checkpoint` and `read_checkpoint` from [training.py](../movebench/training.py). They save the model weights, training step counts, and training and validation scores. The `restore_from` dictionary contains the file path as `checkpoint_path`; its `training_run_key` and `training_signature` fields identify a shared training run and are `None` for an ordinary model. Keep the saved training results when loading a model rather than calculating them again.

Once your method can load a saved model this way, add `fit_reuse="checkpoint"` to its registration. This lets MoveBench keep predictions already made with that model when retrying a run. Methods that can recreate exactly the same fitted state from unchanged data and settings can use `fit_reuse="rebuild"` instead. Without either setting, MoveBench removes old predictions before calling `fit` again. Rerun affected experiments when you change a method or its input data.

To include training results in the run summary, set `self.training_summary_` in `fit`. `ISSFMethod` shows the fields for step counts and training and validation scores. MoveBench saves this information before prediction, so a later prediction failure does not erase the training record.

You can write your own training loop, use another library, or use MoveBench's `fit_or_restore` helper. For the helper, supply an object that holds the model and defines how to perform one training step and evaluate it. `TrainerConfig` sets the training limit and when to evaluate; the helper saves the training history in `work_dir/history.json`. See `ISSFMethod` in [models/ssf.py](../movebench/models/ssf.py) for a complete example.

## Train one model on several studies

A shared method receives a `SharedTrainingData` object as `train` and `None` as `validation`. Each item in `train.studies` contains one study's training data and its validation splits. Keep these together when building datasets. For example, a shared MoveFormer method can create sequences like this:

```python
from movebench.bench.moveformer_taxa import moveformer_taxon_for_study
from movebench.datasets.moveformer import sequence_dataset

for study in train.studies:
    taxon, _ = moveformer_taxon_for_study(study.train.metadata["study_id"])
    train_sequences = sequence_dataset(
        study.train, max_len=16, min_len=1, candidate_subset_size=16,
        taxon_embedding=taxon, lazy_rows=True,
    )
    validation_sequences = [
        sequence_dataset(
            split, max_len=16, min_len=1,
            context_splits=["train", split.split_key],
            taxon_embedding=taxon, lazy_rows=True,
        )
        for split in study.validation
    ]
```

Here, `moveformer_taxon_for_study` supplies the study's species information. `context_splits` lets each validation sequence include earlier observations from the training split, and `lazy_rows=True` reads features as they are needed. Some studies have no validation data, or too few observations to form a usable sequence; your method needs to account for that while keeping their training data.

When predicting for a split, include its earlier observations as well. With `min_len=1`, prediction sequences can include a single observation even when there is no preceding observation for calculating a training loss:

```python
prediction_sequences = sequence_dataset(
    data, max_len=16, min_len=1,
    context_splits=["train", data.split_key],
    taxon_embedding=taxon, lazy_rows=False,
)
```

The shared input also records the full requested study list and any studies with
no usable training steps. These records let MoveBench identify which shared model
a prediction should use. See [datasets/types.py](../movebench/datasets/types.py)
for the complete fields. Shared trainers register `run_scope="shared"` and
`evaluates=False`; their prediction methods identify the trainer with
`shared_training_method`. The MoveFormer entries in
[bench/config.py](../movebench/bench/config.py) provide an example, and the
[reproduction guide](visualizations.md#shared-moveformer) shows the separate
training and prediction commands.

## Current limits

The built-in checkpoint helpers restore completed models for prediction; they do
not resume an interrupted training loop. A method returns all predictions for
one split at a time, and predictions describe a single movement horizon rather
than a chain of future movements. Shared training and prediction use separate
commands. There is no automatic conversion of checkpoints or results from older
versions.
