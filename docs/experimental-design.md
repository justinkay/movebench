# MoveBench experimental design

MoveBench tests probabilistic wildlife movement forecasts: given an animal’s current GPS fix, available movement history, and environmental covariates, where might it be at a specified forecast horizon?

[Paper](https://arxiv.org/html/2609.15780v2) · [Reproduce the experiments and figures](visualizations.md)

## 1. Turn GPS tracks into forecast tests

```mermaid
flowchart TD
    accTitle: How MoveBench turns GPS tracks into forecast tests
    GPS["147 studies · 2.6 million GPS fixes · 110 species"]
    GPS --> Split["Within each study, choose time cutoffs<br/>and hold out roughly one-third of the animals"]

    Split --> Seen["Animals retained for training"]
    Split --> Unseen["Animals held out of fitting"]
    Seen --> Train["Earlier fixes<br/>train"]
    Seen --> Temporal["Later fixes<br/>test_temporal"]
    Unseen --> Unused["Earlier fixes<br/>not used"]
    Unseen --> Individual["Later fixes<br/>test_individual"]

    Train --> Steps
    Temporal --> Steps
    Individual --> Steps
    Steps["Build start–endpoint pairs for each split<br/>Horizons: 1 hour · 12 hours · 1 day · 7 days<br/>Find the closest later fix in the same track segment,<br/>within half a horizon of the target time"]
```

The **temporal test** asks whether a fitted model predicts later movements of animals it trained on. The **individual test** asks whether it predicts movements of other animals from the same study population. An animal held out of fitting can still provide its observed track up to the forecast start. Some studies lack a temporal test or usable steps at a particular horizon.

See the paper’s split design (Appendix B.3) and the repository’s [forecast step code](../movebench/trajectories.py).

## 2. Run two comparisons on the same protocol

```mermaid
flowchart TD
    accTitle: Covariate and method comparison experiments
    Setup["Keep the four horizons and split rules fixed"]
    Setup --> Tune["Tune each learned method<br/>Small hyperparameter sweeps on MoveBench-Mini"]
    Tune --> Mini["Experiment 1 · Which inputs help?<br/>10 Mini studies × 4 learned methods × 4 covariate sets<br/>Lite environment · All environment<br/>AlphaEarth · AlphaEarth + All environment"]
    Mini -->|AlphaEarth performed best on average| Full["Experiment 2 · Which methods generalize?<br/>147 studies · AlphaEarth fixed for methods using covariates<br/>Compare 4 learned methods and 2 movement-only baselines"]
```

| Method | How it forecasts |
| --- | --- |
| Linear iSSF / MLP iSSF | Learn to distinguish the observed endpoint from sampled alternatives, using a linear score or a neural network. |
| deepSSF | Learns from the full environmental raster around the starting fix. |
| MoveFormer | Uses candidate locations and a longer movement history. It fits per study on Mini and pools training studies into one model per horizon for the full comparison. |
| Correlated random walk / Don’t move | The random walk fits step lengths and turn angles from training tracks. Don’t move predicts the starting location. Neither uses environmental covariates. |

Training tracks set the physical extent of the search area for each study and horizon. The raster has **101 × 101 cells**, but the distance it covers can differ substantially between, for example, a 1-hour and a 7-day forecast.

Experiment definitions: [Mini sweeps](../experiments/sweeps), [covariate comparison](../experiments/covariate_comparison.py), [main results](../experiments/main_results.py), and [shared MoveFormer training](../experiments/moveformer_full_trainonly.py).

## 3. Score each test split separately

```mermaid
flowchart TD
    accTitle: From a held-out forecast to a reported energy score
    Input["Test start + available movement history + covariates"]
    Input --> Pred["Forecast endpoint probabilities on the common grid<br/>Don't move predicts a single point at the start"]
    Truth["Observed GPS endpoint<br/>Not given to the model at prediction time"] --> Score
    Pred --> Score["Compute an energy score per test step<br/>Lower is better"]
    Score --> Mean["Average steps within each study × horizon × split"]
    Mean --> Norm["Divide by the matching don't-move mean<br/>Below 1 means better than staying put"]
    Norm --> Report["Give each study equal weight<br/>Report each horizon and test split separately<br/>Also group full results by taxonomy and movement range"]
```

**Energy score** evaluates the whole forecast, not just its center. It is the mean distance from forecast draws to the observed endpoint minus half the mean distance between two forecast draws. The [evaluator](../movebench/evaluation.py) matches forecasts to observed endpoints and excludes endpoints outside the evaluation area. [Report aggregation](../movebench/bench/results.py) normalizes by the matching don’t-move score before averaging across studies.

**Checkpoint selection:** The [runner](../movebench/bench/artifacts.py) prefers `test_temporal` for early stopping and can fall back to `test_individual` when temporal data is unavailable. The split used to select a checkpoint is therefore not an untouched test set.
