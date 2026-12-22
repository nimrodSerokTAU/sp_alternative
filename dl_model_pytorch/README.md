# dl_model_pytorch

PyTorch rewrite of `dl_model` (TensorFlow). It covers the same workflow:
training, prediction with a saved model, pick-best analysis, SHAP feature
importance, Optuna tuning, subsampling and data-size saturation. The default
configuration is **model2**. The four models of the paper each have a config file
(see [The paper's four models](#the-papers-four-models-one-config-file-each)):

| | model2 (`configs/model2.yaml`, `model2_simulated.yaml`) | model1 (`configs/model1.yaml`, `model1_simulated.yaml`) |
|---|---|---|
| features | rank percentile **within each MSA group** (`code1`) | global z-score |
| labels | rank percentile within each MSA group | raw |
| batches | `per_msa`: each batch from one MSA group | `random` |
| loss | `custom_mse` = MSE + `ranking_weight` · MSE on the true top-k | `mse` |

All losses of the old `losses.py`, the `zscore` scalers and every batching
option (`repeats`, `mixed_portion`, `per_aligner`, `only_intra_msa`) are
available through the config.

## Installation

```bash
pip install -r dl_model_pytorch/requirements.txt
```

All commands below run from the repository root.

## Running in PyCharm

1. Interpreter: one with torch, shap and optuna installed (for example the system
   `/Library/Frameworks/Python.framework/Versions/3.10/bin/python3`).
2. Run → Edit Configurations → **+** → Python.
   * Script path: `dl_model_pytorch/scripts/train.py` (or any other script). Alternatively switch
     to "Module name" and enter `dl_model_pytorch.scripts.train`.
   * Parameters: the arguments shown in the examples below, e.g.
     `--features-file dl_model/out/clean_data/orthomam_NEW_features_080426.csv --run-id orthomam_m2`.
   * Working directory: the repository root.
3. Run. The console shows a progress bar inside each epoch, then one line per epoch:
   loss, val_loss, learning rate, and validation per-MSA Spearman/Kendall.

## Features: any column set

With `features.include: null` (the default), **every numeric column** of the
input is a feature, except the ids (`code`, `code1`, and the derived `aligner`)
and the label columns (`ssp_from_true`, `dseq_from_true`, `dpos_from_true`,
`RF_phangorn_norm`, `class_label`). New feature columns are picked up
automatically. Non-numeric columns are skipped with a warning. To narrow the set:

```yaml
features:
  exclude: [taxa_num, msa_length]        # drop some columns
  include: [feat_a, feat_b]              # or use exactly these (or the preset "small")
```

The checkpoint stores the exact feature list, so prediction files may carry
extra columns. Missing features raise a clear error.

## Scoring a set of MSAs with a trained model

A trained model is one file, `model.pt`, in its run folder (e.g.
`dl_model_pytorch/out/mafft_pop_listnet_top/model.pt`). It holds the weights, the
exact feature list, the scaling and the training config, so nothing else is needed.
Run folders (`out/`) are not in git: copy `model.pt` to whoever runs the predictions.
An **ensemble** is just several such files (e.g. the same configuration trained with
5 seeds) given together; see [Ensembles](#ensembles-several-models-as-one).

### 1. Compute the features of your MSAs

Compute the features of every candidate MSA with the repository's feature code
(`multi_msa_service.py`, see the root README) and put them in one table (`.csv` or
`.parquet`) with **one row per MSA**.

### 2. Check which columns the model needs

The feature set can change from model to model: a model needs exactly the features
it was trained on, no more and no fewer. Ask the model:

```bash
python -m dl_model_pytorch.scripts.predict --model path/to/model.pt --list-features
```

It prints the required feature columns, the aligner filter (if the model is
aligner-specific), the feature scaling and the target it predicts.

### 3. Required columns of the features file

| column | required | meaning |
|---|---|---|
| `code` | **yes** | identifier of the MSA (file name, path id, ...); unique within its group |
| `code1` | **yes** | identifier of the **group**: the set of alternative MSAs of the same sequences that compete with each other. The model ranks MSAs *within* each `code1` |
| every column listed by `--list-features` | **yes** | the features, with exactly these names; numeric; column order does not matter |
| `aligner` | only for aligner-specific models (see below) | `mafft`, `prank`, `muscle`, `baliphy`, or `true` for a reference MSA |
| `dseq_from_true` (the model's target) | no | if present, accuracy metrics are computed as well |
| anything else | no | ignored |

Rules that follow from how the model works:
* **Scores are relative within a group.** Features are rank-scaled within each
  `code1` (model2), so a score only means something compared with the other MSAs
  of the same `code1`. Put exactly the candidates you want to choose among in one
  group, at least 2 of them. Several groups can share one file.
* **Lower `predicted_score` = better MSA** (predicted closer to the true alignment).
* Rows with a missing value in a required feature are dropped and logged (see
  `predict_<run_id>.log`). Every other row is kept: no deduplication or balancing at inference.
* **Aligner-specific models** (`--list-features` shows e.g. `"aligner_filter": ["mafft"]`)
  score only rows of that aligner. With an `aligner` column the filter uses it.
  Without one the aligner is inferred from `code`: a row whose `code` equals its
  `code1` counts as the true MSA, and a `code` containing `muscle`, `prank`,
  `baliphy`/`bali_phy`, `original` or `_true.fas` counts as another aligner, and
  such rows are **silently left out**. For MSAs from your own pipeline, either add
  `aligner = mafft` or pass `--all-aligners` to score every row.

Minimal example (columns abbreviated):

```
code,code1,sp_BLOSUM62_GO_-10_GE_-0.5,entropy_sum,...,aligner
gen3_path1,geneA,-10234.5,812.3,...,mafft
gen3_path2,geneA,-10301.0,815.9,...,mafft
gen3_path1,geneB,-5521.2,402.1,...,mafft
```

### 4. Predict

```bash
python -m dl_model_pytorch.scripts.predict \
    --model path/to/model.pt \
    --features-file my_msas_features.csv \
    --out-dir my_predictions --run-id gen3 \
    --top-k 3
```

Outputs in `--out-dir`:

| file | content |
|---|---|
| `predictions_<run_id>.csv` | `code1`, `code`, `predicted_score`, `aligner`, `rank_in_group` (1 = best in its group); plus the true and scaled-true score if the target column was given |
| `selected_top<k>_<run_id>.csv` | with `--top-k k`: the k best-predicted MSAs of each group |
| `metrics_<run_id>.json` | only if the target column is present |
| `predict_<run_id>.log` | log, including dropped rows and the aligner filter |

Other options: `--all-aligners` (score every row even for an aligner-specific
model), `--no-metrics`, `--device cuda|mps`, `--quiet`. `--model` also accepts a run
folder instead of its `model.pt`.

### Ensembles (several models as one)

Give `--model` several checkpoints (or run folders). With 20 candidates, a 5-seed
ensemble picked better MSAs than any single model (see `out/pop20_seed_comparison/`):

```bash
python -m dl_model_pytorch.scripts.predict \
    --model models/D_s42.pt models/D_s1.pt models/D_s2.pt models/D_s3.pt models/D_s4.pt \
    --features-file my_msas_features.csv --out-dir my_predictions --run-id gen3 --top-k 3
```

* Every member scores the MSAs and ranks them within each `code1`. `predicted_score`
  is the **mean rank percentile** across members: rank / group size, between 1/n
  (all members put the MSA first) and 1. Lower = better, as for a single model.
* `predictions_<run_id>.csv` and `selected_top<k>_<run_id>.csv` also hold each
  member's own score in `score_0`, `score_1`, ... (in `--model` order).
* The features file needs the **union** of the members' features. `--list-features`
  with all the models prints that union and the member paths.
* All members must predict the same target. The aligner filter of the first member
  is used, with a warning if the members disagree.

### From Python (e.g. inside a search loop)

```python
import pandas as pd
from dl_model_pytorch.pipeline.predictor import Predictor, load_predictor

predictor = Predictor("path/to/model.pt")           # load once
# or an ensemble (same interface): load_predictor(["m1.pt", "m2.pt", ...]) / EnsemblePredictor([...])
print(predictor.feature_names)                      # required feature columns

df = pd.read_csv("population_features.csv", dtype={"code": str, "code1": str})
df["aligner"] = "mafft"                             # for a MAFFT-specific model
preds = predictor.predict_table(df, compute_metrics=False).predictions
top3 = preds.sort_values("predicted_score").groupby("code1").head(3)   # lower = better
```

`predict_table` takes an in-memory DataFrame and does not filter rows: pass only
the candidates to score (no missing feature values, no true/reference MSA).
`predict_file` reads a file and applies the same cleaning as the command line.

## Configuration

A run is described by one YAML file (`configs/model2.yaml` is the default). It
has these sections: `data`, `features`, `model`, `train`, `output`, `shap`,
`optuna`. Every field is documented in `config/config.py`. Unknown keys are
rejected, so typos never pass silently.

Change a value in three ways:
* edit a copy of the YAML and pass `--config my.yaml`;
* override on the command line: `--set train.batch_size=32 --set model.hidden_units=[256,128]`;
* shortcuts: `--features-file`, `--out-dir`, `--run-id`.

Each run writes its fully resolved config to `<out_dir>/<run_id>/config.yaml`.
Passing that file to `--config` reproduces the run.

### The paper's four models: one config file each

| paper column | config file | layers (units) | dropout | regularization (L1, L2) | initial LR | batch | ranking weight, top-k |
|---|---|---|---|---|---|---|---|
| Simulated Model 1 | `configs/model1_simulated.yaml` | 256, 16, 128, 64 | 0.34 | L2: 6.77e-5 | 0.0001 | 128 | – |
| Simulated Model 2 | `configs/model2_simulated.yaml` | 64, 128, 64, 512 | 0.24 | L2: 1.65e-5 | 0.0022 | 32 | 1.33, 8 |
| Empirical Model 1 | `configs/model1.yaml` | 64, 64, 512, 128 | 0.10 | 2.77e-6, 1.03e-5 | 0.00009 | 64 | – |
| Empirical Model 2 | `configs/model2.yaml` (the default) | 190, 180, 256 | 0.32 | 2.83e-5, 4.16e-7 | 0.0022 | 64 | 0.28, 8 |

All four share what the code fixes: PReLU activations, a linear output, batch
normalization, Adam, the learning-rate scheduler and early stopping (on the validation
loss), at most 50 epochs. Model 1 files use standardized features, raw labels, shuffled
batches and plain MSE; Model 2 files use within-group ranks, per-MSA batches and
`custom_mse`. `tests/test_paper_configs.py` checks every value above.

**Using one: name the file, set nothing else.** Every script takes `--config`; all values
come from the file, and anything the file does not mention takes the `config/config.py`
default (which equals the empirical Model 2 values):

```bash
F=path/to/features.csv
# Simulated Model 1
python -m dl_model_pytorch.scripts.train --config dl_model_pytorch/configs/model1_simulated.yaml --features-file $F
# Simulated Model 2
python -m dl_model_pytorch.scripts.train --config dl_model_pytorch/configs/model2_simulated.yaml --features-file $F
# Empirical Model 1
python -m dl_model_pytorch.scripts.train --config dl_model_pytorch/configs/model1.yaml --features-file $F
# Empirical Model 2 (no --config needed: it is the default)
python -m dl_model_pytorch.scripts.train --features-file $F
```

* The run folder defaults to the file's `run_id` (`model1_simulated`, ...); pass
  `--run-id` to keep several runs.
* Change one value for one run without editing the file:
  `--config .../model2_simulated.yaml --set train.seed=7 --set data.aligners=[mafft]`.
  `--set` wins over the file, and the file wins over the defaults.
* The same `--config` works for `tune.py`, `data_size_saturation.py` and
  `summarize_data.py`. Tuning starts from the file's values and also scores them as the
  baseline. Scripts that work on a trained model (`predict.py`, `explain.py`,
  `subsample_predict.py`) or on prediction files (`pick_best.py`) need no config.
* For a new set of values, copy a file (e.g. `configs/my_model.yaml`), edit it, and
  pass `--config` with that file. You can also reuse any finished run: its
  `<out_dir>/<run_id>/config.yaml` holds every value it used.
* Prediction needs no config: `model.pt` already stores the architecture, the
  feature list and the scaling (`predict.py --model .../model.pt`).

From Python:

```python
from dl_model_pytorch.config.config import ExperimentConfig
from dl_model_pytorch.pipeline.experiment import Experiment

cfg = ExperimentConfig.from_yaml("dl_model_pytorch/configs/model2_simulated.yaml")
cfg = cfg.replace(data={"features_file": "path/to/features.csv"}, output={"run_id": "sim_m2"})
result = Experiment(cfg).run()
```

### Default model2 parameters, and where they come from

The architecture, optimiser and loss values in `configs/model2.yaml` are the
ones in `dl_model/scripts/run_experiment_main.py` (working-tree version of
April 2026). The training-control values reproduce what the TF code hard-coded.

| parameter | value | source |
|---|---|---|
| `data.random_state` (train/test split) | 12345 | `run_experiment_main.py` |
| `data.test_size` | 0.2 | `run_experiment_main.py` |
| `features.scaler_features` / `scaler_labels` | rank / rank | `run_experiment_main.py` |
| `model.hidden_units` | [190, 180, 256] | `neurons=(0, 190, 180, 256)` |
| `model.dropout` | 0.32 | `run_experiment_main.py` |
| `train.epochs` | 50 | `run_experiment_main.py` |
| `train.batch_size` | 64 | `run_experiment_main.py` |
| `train.learning_rate` | 0.0022 | `run_experiment_main.py` |
| `train.l1`, `train.l2` | 2.83e-5, 4.16e-7 | `regularizer_name="l1_l2"` values |
| `train.loss_fn` | custom_mse | `run_experiment_main.py` |
| `train.top_k`, `ranking_weight`, `mse_weight` | 8, 0.28, 1.0 | `run_experiment_main.py` (mse_weight: TrainConfig default) |
| `train.batch_generation` | per_msa | `batch_generation="custom"` |
| `train.repeats`, `mixed_portion`, `per_aligner` | 1, 0.0, false | `run_experiment_main.py` |
| `data.val_size`, `data.val_random_state` | 0.2, 42 | hard-coded in TF `model_train.py` |
| `train.early_stopping_patience` | 5 (restore best) | hard-coded TF callback |
| `train.lr_patience`, `lr_factor`, `min_lr` | 3, 0.5, 1e-6 | hard-coded TF callback |
| Adam epsilon | 1e-7 | Keras default |
| `train.seed` | 42 | new: makes runs reproducible |

## Loss functions

Set `train.loss_fn`. Each loss reads only the `train.*` parameters listed for it.
Convention: a smaller target is better, so "top-k" means the k smallest targets.

| `loss_fn` | what it optimises | parameters (defaults) |
|---|---|---|
| `mse` | mean squared error (model1) | — |
| `custom_mse` | `mse_weight`·MSE + `ranking_weight`·MSE on the true top-k (model2) | `top_k` (8), `mse_weight` (1.0), `ranking_weight` (0.28) |
| `mse_with_topk_rank_loss` | MSE + `ranking_weight`·hinge pushing the true top-k below all other rows by `margin` | `top_k`, `ranking_weight`, `margin` (0.0) |
| `ranknet_loss` | pairwise RankNet: every pair in the batch ordered correctly | `margin` (0.0), `eps` (1e-6) |
| `hybrid_mse_ranknet_loss` | `alpha`·MSE + (1−`alpha`)·RankNet | `alpha` (0.5), `margin`, `eps` |
| `hybrid_mse_ranknet_dynamic` | as above; the MSE weight adapts each batch, clipped to [0.9, 0.995] | `alpha` (= base weight), `margin`, `eps` |
| `weighted_ranknet_loss` | RankNet where pairs involving top-ranked MSAs weigh more (`exp(-decay·rank)`) | `topk_weight_decay` (0.3), `eps` |
| `hybrid_weighted_ranknet_loss` | weighted RankNet + `alpha`·"best MSA scores low" + `beta`·margin to the best | `topk_weight_decay`, `alpha`, `beta` (0.2), `margin`, `eps` |
| `kendall_loss` | 1 − smooth Kendall's τ (tanh of prediction differences) | — |
| `listnet_loss` | ListNet: cross-entropy between softmax(−target) and softmax(−prediction) | — |
| `approx_ndcg_loss` | 1 − differentiable NDCG; the best (smallest) target has the highest gain, the lowest prediction ranks first | `eps` |
| `hybrid_mse_approx_ndcg_loss` | `alpha`·MSE + (1−`alpha`)·(1 − approx NDCG) | `alpha`, `eps` |
| `listnet_top` | **selection loss**: ListNet with temperature `T`, i.e. cross-entropy between softmax(−target/T) and softmax(−prediction/T). With small T almost all weight sits on the few best MSAs of the batch, so it trains "put the best first" and barely cares about the order of poor MSAs | `listnet_temperature` (0.05) |
| `hybrid_mse_listnet_top` | `alpha`·MSE + (1−`alpha`)·`listnet_top`; keeps predictions on the label scale | `alpha`, `listnet_temperature` |

Notes on the ranking losses:
* Keep `batch_generation: per_msa`. Pairwise and listwise losses compare rows
  within a batch, and only rows of the same MSA group are meaningful to compare.
* Pure ranking losses (`ranknet_loss`, `kendall_loss`, `listnet_loss`, ...)
  only fix the order of predictions, not their scale. MSE and overall Pearson are
  then not meaningful. Compare runs by per-MSA Spearman/Kendall, `top1_percentage`,
  `top50_percentage` and pick-best.
* `val_loss` is measured with the run's own loss, so it cannot be compared across losses.
* The RankNet direction was fixed in December 2026, in both this package and
  `dl_model`. Earlier `ranknet_loss` / `hybrid_mse_ranknet_*` models were trained
  on the reversed order.
* `listnet_loss` and `approx_ndcg_loss` (and its hybrid) were fixed the same month,
  in both packages. Before, they treated the *largest* dseq as most relevant, so
  their emphasis was on the worst MSAs. Their overall order was already right.
  With rank labels in [0, 1] plain ListNet is nearly flat (every MSA gets similar
  weight); use `listnet_top` when the top of the list is what matters.
* `listnet_top` with T = 0.05 on rank labels: within a population of 400 the best
  ~5 % carry nearly all the weight; within a population of 20, the best 1–2.

## Examples

```bash
F=dl_model/out/clean_data/orthomam_NEW_features_080426.csv

# model2 with the defaults of configs/model2.yaml (+ SHAP)
python -m dl_model_pytorch.scripts.train --features-file $F --run-id m2

# model2 without SHAP, different architecture and batch size
python -m dl_model_pytorch.scripts.train --features-file $F --run-id m2_small --no-shap \
    --set model.hidden_units=[256,128,64] --set train.batch_size=32

# model2 with a stronger top-k term
python -m dl_model_pytorch.scripts.train --features-file $F --run-id m2_top5 \
    --set train.top_k=5 --set train.ranking_weight=1.0

# RankNet (pure pairwise ranking)
python -m dl_model_pytorch.scripts.train --features-file $F --run-id ranknet \
    --set train.loss_fn=ranknet_loss

# RankNet with a margin
python -m dl_model_pytorch.scripts.train --features-file $F --run-id ranknet_m01 \
    --set train.loss_fn=ranknet_loss --set train.margin=0.1

# MSE + RankNet hybrid (95% MSE)
python -m dl_model_pytorch.scripts.train --features-file $F --run-id hybrid_ranknet \
    --set train.loss_fn=hybrid_mse_ranknet_loss --set train.alpha=0.95

# top-weighted RankNet
python -m dl_model_pytorch.scripts.train --features-file $F --run-id wranknet \
    --set train.loss_fn=weighted_ranknet_loss --set train.topk_weight_decay=0.2

# Kendall / ListNet / approximate NDCG
python -m dl_model_pytorch.scripts.train --features-file $F --run-id kendall --set train.loss_fn=kendall_loss
python -m dl_model_pytorch.scripts.train --features-file $F --run-id listnet --set train.loss_fn=listnet_loss
python -m dl_model_pytorch.scripts.train --features-file $F --run-id ndcg --set train.loss_fn=approx_ndcg_loss --set train.eps=1e-10

# batches restricted to one aligner (works with per_msa and random)
python -m dl_model_pytorch.scripts.train --features-file $F --run-id m2_per_aligner --set train.per_aligner=true

# model1: standardised features, raw labels, shuffled batches, MSE
python -m dl_model_pytorch.scripts.train --config dl_model_pytorch/configs/model1.yaml --features-file $F

# model1 batches, but each batch from a single aligner
python -m dl_model_pytorch.scripts.train --config dl_model_pytorch/configs/model1.yaml --features-file $F \
    --run-id m1_per_aligner --set train.per_aligner=true

# empirical dataset (no taxa balancing) and a different label
python -m dl_model_pytorch.scripts.train --features-file other.csv --run-id emp \
    --set data.empirical=true --set data.true_score_name=dpos_from_true

# only some features
python -m dl_model_pytorch.scripts.train --features-file $F --run-id no_sop \
    --set "features.exclude=[sp_BLOSUM62_GO_-10_GE_-0.5, sp_BLOSUM62_GO_-6_GE_-0.2]"

# aligner-specific model: train (and later predict) on MAFFT rows only.
# Uses the file's `aligner` column if present, otherwise infers the aligner from `code`.
python -m dl_model_pytorch.scripts.train --features-file orthomam_features_w_aligner_090426.csv \
    --run-id mafft_m2 --set "data.aligners=[mafft]"

# rank labels within each (MSA group, aligner): trains within-aligner ranking
python -m dl_model_pytorch.scripts.train --features-file $F --run-id m2_rank_by_aligner \
    --set features.label_rank_by=msa_aligner

# per-aligner batches: use LayerNorm. BatchNorm removes the per-batch (= per-aligner)
# mean in training but not at inference, which breaks this setup.
python -m dl_model_pytorch.scripts.train --features-file $F --run-id m2_per_aligner \
    --set train.per_aligner=true --set model.norm=layer
```

Compare runs that share the same test MSA groups (same file and `data.random_state`).
The first run is the reference:

```bash
python -m dl_model_pytorch.scripts.compare_runs dl_model_pytorch/out/m2 dl_model_pytorch/out/ranknet \
    --out dl_model_pytorch/out/comparison_m2_vs_ranknet
```

It prints test metrics, including the within-aligner ranking metrics, and
pick-best win counts. Then, for each MSA group, it compares the true score of
the MSA each run picks, with a Wilcoxon signed-rank test. It runs pick-best
for any run that lacks it.

### Choosing the best k MSAs from a population (selection models)

For an evolutionary search that repeatedly scores a fresh set of candidate MSAs
and keeps the top 1–3, three options (all off by default) train and select the
model for exactly that:

| option | what it does |
|---|---|
| `train.batch_generation: population` | each batch is a random sub-population of one MSA group's candidates, size drawn uniformly from [`population_min` (20), `population_max` (0 = whole group)], `population_repeats` (4) populations per group per epoch. The true MSA is never included. With `population_rescale: true` (default) features and labels are re-ranked within the population, as they are at inference when the model scores a population. Respects `per_aligner`. |
| `train.loss_fn: listnet_top` | top-focused listwise loss (see the loss table) |
| `train.early_stopping_metric` | what early stopping, best-epoch restore and the LR schedule watch: `val_loss` (default), `val_top1_regret`, `val_top3_regret`, `val_kendall`, `val_spearman`. Regret uses the raw true score of the validation candidates. |

Whatever the setting, every epoch logs `val_top1_regret` / `val_top3_regret`
(also in `history.csv` and the third panel of `loss_curve.png`).

```bash
# MAFFT-only selection model
python -m dl_model_pytorch.scripts.train --features-file $F --run-id mafft_selector --no-shap \
    --set "data.aligners=[mafft]" --set train.batch_generation=population \
    --set train.loss_fn=listnet_top --set train.early_stopping_metric=val_top3_regret

# tune it for top-3 selection
python -m dl_model_pytorch.scripts.tune --features-file $F --n-trials 40 --epochs 15 \
    --study-mode minimize_val_top3_regret \
    --set "data.aligners=[mafft]" --set train.batch_generation=population --set train.loss_fn=listnet_top
```

**Simulated generations (`population_eval`).** Pick-best scores a model on whole
MSA groups against a default MSA. A search has neither: it hands the model a
population of N candidates. `population_eval` draws such populations from the
test groups (true MSA excluded, scaled within the population, `--draws` per
group and size) and records, for every model and baseline, the best true score
among its top k:

```bash
python -m dl_model_pytorch.scripts.population_eval \
    dl_model_pytorch/out/orthomam_mafft_model2 dl_model_pytorch/out/mafft_selector \
    --names current selector --sizes 10 20 50 100 400 --draws 20 --ks 1 3 \
    --feature-selector "max:sp_HENIKOFF_with_gaps_BLOSUM62_GO_-6_GE_-0.2"
```

Baselines: `oracle` (always 0 regret), `random` (k random candidates), the SoP
score (added automatically) and any `--feature-selector` column. Only groups in
every run's test set are used. Outputs, in `<first run>/population_eval/` or `--out`:

| file | content |
|---|---|
| `population_summary.csv` | hit % and mean / median regret per population size, k and selector |
| `population_paired_vs_<first>.csv` | each selector vs the first run on the same populations: populations better / worse, MSA groups better / worse, Wilcoxon p-value over groups (draws from one group are not independent) |
| `population_records.csv` | one row per population, selector and k |
| `population_regret.png` | mean regret vs population size |

### Within-aligner metrics

The overall per-MSA correlations can be high simply because the model separates
aligners (on OrthoMaM, 91 % of the best-quarter alternatives are BAli-Phy).
`metrics.json` therefore also reports `within_<aligner>_spearman` and
`within_<aligner>_top1_percentage`: how well the model orders alternatives of
*the same aligner* inside each MSA group. Their mean is `within_aligner_spearman`.

### Logs

Every script logs to the console and to its output folder: `train.log` in the
run folder, `tune.log`, `saturation.log`, `pick_best.log`, `predict_<run_id>.log`,
`explain.log`, `subsample_predict.log`.

After training, use the run's outputs:

```bash
R=dl_model_pytorch/out/m2

# predict with the trained model on any features file
python -m dl_model_pytorch.scripts.predict --model $R/model.pt --features-file new.csv \
    --out-dir $R/predictions --run-id new

# pick-best: model choice vs default aligners vs SoP
python -m dl_model_pytorch.scripts.pick_best --features-file $R/test_features.csv \
    --predictions $R/predictions.csv --out-dir $R/pick_best
#   nucleotides: --sop-score sp_NucleotidesPAM250_GO_-1.5_GE_0

# SHAP on any file (permutation = closer to exact Shapley values, gradient = faster)
python -m dl_model_pytorch.scripts.explain --model $R/model.pt --features-file $R/test_features.csv \
    --out-dir $R/shap_test --method permutation --sample-n 2000

# pick-best quality vs number of alternatives per group
python -m dl_model_pytorch.scripts.subsample_predict --model $R/model.pt \
    --test-file $R/test_features.csv --out-dir $R/subsampling

# performance vs amount of training data
python -m dl_model_pytorch.scripts.data_size_saturation --features-file $F \
    --fractions 0.1 0.25 0.5 0.75 1.0 --repeats 3

# dataset summary + the feature columns that would be used
python -m dl_model_pytorch.scripts.summarize_data --features-file $F

# tests
python -m pytest dl_model_pytorch/tests -q
```

## Hyperparameter tuning (Optuna)

```bash
python -m dl_model_pytorch.scripts.tune --features-file $F \
    --study-mode maximize_val_corr --n-trials 40 --epochs 15
```

What happens:
1. The data are read, split and scaled **once**. Every trial uses the same
   train / validation / test MSA groups as `train.py` (`data.random_state`).
2. **Baseline:** your config's own parameters are trained first, with the same
   objective and epoch budget. The score goes to `baseline.json`, so you can
   see whether the parameters you chose are competitive.
3. Each trial samples parameters, trains, and is scored on the **validation**
   MSA groups. Test metrics are logged too, but never optimised.
4. `optuna_trials_<mode>_<loss>.csv` is rewritten after every trial (one row
   per trial: parameters, objective, all validation and test metrics). At the
   end you get `best_config.yaml` and interactive `optuna_*.html` plots
   (history, parameter importance, slices, contours).

Outputs go to `<out_dir>/optuna_<study_mode>/` (or `--run-id`). Then train the winner:

```bash
python -m dl_model_pytorch.scripts.train --config dl_model_pytorch/out/optuna_maximize_val_corr/best_config.yaml
```

### Study modes (`--study-mode`)

The study mode is the number Optuna tries to improve. Every mode is computed on
the **validation** MSA groups, which are held out from training and separate
from the test groups, after the trial's model finishes training (best epoch
restored). Pick the mode that matches how you will use the model. Each trial
still logs *all* validation and test metrics to `optuna_trials_*.csv`, so you
can judge trials by other criteria afterwards.

"Candidates" below means the alternative MSAs of a group. The true/reference MSA
(`aligner == "true"`) is excluded because it is never a real choice. "Regret"
is the true dseq of the chosen MSA minus the best dseq among that group's
candidates (0 = the model found a best MSA).

**Selection quality: use these when the model's job is to choose MSAs**

| mode | objective | direction | when to use |
|---|---|---|---|
| `minimize_val_top1_regret` | mean over groups of the top-1 pick's regret (raw dseq) | lower | you take the single top-ranked MSA; directly measures how much worse that choice is than the best available |
| `minimize_val_top3_regret` | mean over groups of the regret of the best MSA among the model's top 3 | lower | evolutionary search that keeps the top 3 each generation |
| `minimize_val_top4_regret` | mean over groups of the regret of the best MSA among the model's top 4 | lower | you shortlist the top 4 and pick from them, e.g. with a slower method; rewards getting a good MSA *into* the shortlist |
| `maximize_val_top4_hit` | % of groups where the model's top 4 contains a best MSA (ties count) | higher | as above, but counts only exact hits; coarser than regret, since a near-best MSA counts as a miss |

**Ranking quality: use these when the whole order matters**

| mode | objective | direction | when to use |
|---|---|---|---|
| `maximize_val_kendall` | average per-MSA Kendall's τ | higher | the full within-MSA order matters; robust to outliers, works for any loss (including pure ranking losses whose outputs are not on the label scale) |
| `maximize_val_corr` | average per-MSA Pearson between predictions and (scaled) labels | higher | general agreement within each MSA; for model2 the labels are ranks, so it is close to Spearman |
| `maximize_val_topk_corr` | per-MSA Pearson among the `train.top_k` rows with the lowest predictions | higher | quality of the order *at the top* of each group; noisy, because each group contributes only a few rows |
| `maximize_val_corr_and_top50` | 0.5 · per-MSA Pearson + (top-50 hit %) / 100 | higher | the old TF combined objective: overall ranking plus "is the top-1 pick within the true top 50 of its group" |

**Loss value**

| mode | objective | direction | when to use |
|---|---|---|---|
| `minimize_val_loss` | the run's own loss on the validation batches (best epoch) | lower | the default; fine for tuning one loss function, but **not comparable across losses** (`train.loss_fn` is fixed during a study) |

Guidance:
* Your end goal is choosing MSAs, so prefer `minimize_val_top1_regret` or
  `minimize_val_top4_regret`. Regret uses the raw dseq, so a near miss costs
  little and a bad pick costs a lot. Hit rates treat every miss the same.
* Selection objectives rest on few numbers (one pick per validation group, about
  70 groups on OrthoMaM), so they are noisier than correlations. With few
  validation groups, optimise `maximize_val_kendall` and use the regret / hit
  columns in `optuna_trials_*.csv` to choose among the top trials.
* To compare loss functions, run a study per loss with the *same*
  selection or ranking mode. `val_loss` values of different losses are not
  comparable.
* Tune with fewer epochs (`--epochs 10–15`) for speed, then retrain the best
  configuration with the full epoch budget using `best_config.yaml`.
* `baseline.json` holds the score of your current configuration under the same
  mode, so you can see whether tuning improved on it.

Search space (`pipeline/tuning.py`, function `suggest`):
* `optuna.tune_architecture: true` tunes layer sizes (2 layers from {8…512} and
  2 optional layers from {0, 8…512}), dropout 0.1–0.4, learning rate 1e-5–1e-2
  (log), batch size {8, 32, 64, 128, 256}, regularizer l1 / l2 / l1_l2 with
  strengths 1e-7–1e-4.
* `optuna.tune_loss: true` tunes the parameters of the configured `train.loss_fn`,
  e.g. `top_k` 2–10 and `ranking_weight` 0.1–10 for `custom_mse`; `alpha`/`eps`
  for the hybrids; `margin`/`eps` for RankNet.
* Set one of them to `false` to keep that part fixed at your config's values.

Tuning recipes:

```bash
# check only the loss parameters of model2, keep the architecture fixed
python -m dl_model_pytorch.scripts.tune --features-file $F --n-trials 25 --epochs 15 \
    --study-mode maximize_val_corr --set optuna.tune_architecture=false

# tune architecture + loss for RankNet, optimising per-MSA Kendall
python -m dl_model_pytorch.scripts.tune --features-file $F --n-trials 40 --epochs 15 \
    --set train.loss_fn=ranknet_loss --study-mode maximize_val_kendall --run-id optuna_ranknet

# optimise what you use the model for: the best MSA among the top-4 picks
python -m dl_model_pytorch.scripts.tune --features-file $F --n-trials 40 --epochs 15 \
    --study-mode minimize_val_top4_regret --run-id optuna_top4

# faster exploration on half of the training MSAs
python -m dl_model_pytorch.scripts.tune --features-file $F --n-trials 60 --epochs 10 \
    --set data.train_fraction=0.5
```

Run time: on the OrthoMaM file (≈ 420k training rows) one epoch takes about
40 s on CPU, so a 15-epoch trial takes up to about 10 min (early stopping often
ends it sooner). Keep `n_jobs: 1`: each trial already uses all CPU cores, so
parallel trials only compete for them.

## Layout

```
config/        config.py (dataclasses <-> YAML), constants.py (column names, presets)
configs/       model2.yaml, model1.yaml (empirical), model2_simulated.yaml, model1_simulated.yaml
data/          io, preprocess (aligner tags, dedup, taxa balancing),
               features (column selection), scaling (rank / zscore / standard),
               dataset (group-wise train/val/test splits), embeddings (ProtT5, optional)
training/      model (MLP), losses, batching (per-MSA / random / population samplers),
               trainer (loop + validation feedback), checkpoint (single .pt file)
evaluation/    metrics, plots, shap_explain, pick_best, population (simulated generations), summary
pipeline/      experiment (train+eval+save), predictor (inference), tuning (Optuna)
scripts/       command-line entry points
tests/         pytest suite on synthetic data
```

## Outputs of a training run: `<out_dir>/<run_id>/`

| file | content |
|---|---|
| `config.yaml` | the resolved config; rerun with `--config` to reproduce |
| `model.pt` | weights, architecture, feature list, scaler and config in one file (no separate scaler .pkl) |
| `metrics.json` | test and validation metrics: mse, pearson, per-MSA pearson/spearman/kendall, top-k corr, top1/top50 %, top-1/3/4/10 hit % and regret (true MSA excluded), the early-stopping metric and its best value |
| `history.csv`, `loss_curve.png` | per-epoch loss, val_loss, lr, validation per-MSA Spearman/Kendall, validation top-1/top-3 regret |
| `predictions.csv` | code1, code, predicted_score, true and scaled-true score for the test MSAs |
| `test_features.csv` | raw test rows, ready for pick-best / subsampling / explain |
| `pred_vs_true*.png` | scatter and density plots |
| `shap/` | summary, bar and waterfall plots, `shap_importance.csv`, `shap_raw.csv`, `shap_values.pkl` |

## Training feedback loop

Each epoch is evaluated on validation MSA groups held out from training
(`data.val_size`). That drives early stopping, which restores the best weights,
and ReduceLROnPlateau. By default they watch the validation loss;
`train.early_stopping_metric` switches them to top-1 / top-3 regret, Kendall or Spearman. With `train.track_val_ranking` it also logs per-MSA
Spearman/Kendall each epoch.

## Deliberate differences from `dl_model`

* **Validation split** is always by MSA group. Keras `validation_split` took the
  last 20 % of rows, which could split an MSA between train and validation.
* **Optuna objectives use validation metrics.** The old script optimised test-set
  metrics, which leaked the test set into model selection. Data are loaded once
  for all trials, and your own config is scored as a baseline.
* **Correlated-feature removal** is decided on the training split and applied to
  all splits. Before, it ran separately on train and test and could pick different columns.
* Reported `val_loss` is the best epoch's (whose weights are kept), not the last epoch's.
* Test loss covers every test row (per-MSA chunks). Training batches skip MSA
  groups with ≤ `batch_size` rows, as before.
* `per_aligner` works with both `per_msa` and `random` batch generation.
  Combine it with `model.norm: layer`; see the note under Examples.
* `model.norm` chooses the normalisation layer: `batch` (as in TF), `layer` or `none`.
* `data.aligners` trains an aligner-specific model. `features.label_rank_by: msa_aligner`
  ranks labels within each aligner of a group.
* Training is seeded (`train.seed`) and reproducible on CPU.
* Pick-best matches the old rules (per aligner: predicted vs default; overall:
  predicted vs SoP). `--compare-sop-per-aligner` and
  `--include-defaults-in-overall` switch the other comparisons on. It also writes
  a per-group score table, `pick_best_scores_*.csv`.
