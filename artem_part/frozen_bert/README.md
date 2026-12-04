# Frozen and fine-tuned BERT (participant 2)

Code and results for the BERT part of the project (SemEval-2025 Task 11, Track A, English):
text -> BERT -> vector -> 5 emotion probabilities (anger, fear, joy, sadness, surprise).

Two ways of using BERT are compared:

| Approach | What is trained | Where |
| --- | --- | --- |
| **Frozen BERT**: vectors are computed once, a separate classifier is trained on them | only the classifier (participant 3) | `encoder.py`, `extract_features.py` |
| **Fine-tuned BERT**: the top N layers (or all 12) are trained together with a new output layer | BERT layers + output layer | `finetune.py` |

The fine-tuned model **replaces** the logistic regression, it is not an input to it
(BERT -> mean pooling -> one linear layer with 5 outputs).

## Main results (English test set, 2762 texts, mean over 3 seeds)

Macro-F1 with a fixed threshold of 0.5 is the primary comparison. "Dev thresholds" are per-emotion
thresholds tuned on the small dev set (115 texts), so they are noisy and shown only for reference.
All numbers were produced with the shared `evaluation.py` of participant 1.

| Model | Macro-F1 at 0.5 | Macro-F1, dev thresholds | Micro-F1 at 0.5 | Exact match at 0.5 |
| --- | --- | --- | --- | --- |
| Frozen BERT + logistic regression (baseline, participant 3) | 0.657 | 0.662 | 0.689 | 0.334 |
| Output layer only (0 layers trained), control run | 0.632 | 0.635 | 0.667 | 0.295 |
| Top 4 layers fine-tuned | 0.692 | 0.696 | 0.722 | 0.394 |
| All 12 layers fine-tuned | 0.705 | 0.702 | 0.735 | 0.420 |
| Top 4 layers, extended training data (EN + translated DE/ES) | 0.687 | 0.684 | 0.724 | 0.373 |

The baseline value with dev thresholds (0.662) comes from the evaluation of participant 1; the other rows
are in `reports/final_evaluation/summary.csv`.

Paired bootstrap on the test set (1000 resamples, threshold 0.5, 95% interval of the difference A - B):

| Comparison | A - B | 95% interval | Conclusion |
| --- | --- | --- | --- |
| 4 layers vs frozen baseline | +0.035 | [+0.028, +0.043] | real difference |
| 12 layers vs frozen baseline | +0.048 | [+0.039, +0.056] | real difference |
| 12 layers vs 4 layers | +0.013 | [+0.007, +0.019] | small but real |
| 4 layers: English only vs extended data | +0.006 | [-0.003, +0.015] | not distinguishable from zero |

Findings: fine-tuning clearly beats frozen features; training only the top 4 layers gives about 73% of the 12-layer
gain (0.035 of 0.048) in about 56% of the time (approximately 76 s vs 136 s per seed on a Colab GPU, see `train_seconds`
in each `metrics.json`); the translated German and Spanish data gave no measurable improvement.

## Files in this folder

| File | Purpose |
| --- | --- |
| `encoder.py` | `FrozenBertEncoder`: text -> vectors (`encode(list_of_texts)` returns an N x 768 matrix). Frozen weights, padding with attention mask, truncation to 128 tokens, mean or CLS pooling. The same function is used for training and in the app. |
| `extract_features.py` | Computes features for train/dev/test and stores `X.npy`, `ids.json` (same row order) and `config.json` (model revision, settings, data hashes, time, truncated share). |
| `finetune.py` | Fine-tunes the top N layers (`--unfreeze-layers N`, 0..12). Best epoch and thresholds are chosen on dev; test only with `--eval-test`. Runs several seeds and saves metrics and probabilities. With `--save-model` it also saves the trained model of the first seed (see below). |
| `emotion_model.py` | `FineTunedEmotionModel`: loads a model saved by `finetune.py --save-model` and predicts (`predict_proba`, `predict`, `explain`). Standalone, for the app. |
| `evaluate_runs.py` | Evaluates all runs in `reports/finetune` with the shared `evaluation.py` (two modes: dev thresholds and fixed 0.5), writes `reports/final_evaluation`. |
| `bootstrap_compare.py` | Paired bootstrap on the test set: difference of two runs and its 95% interval. |
| `export_baseline_proba.py` | Exports the test probabilities of participant 3's logistic regression in the same format as the fine-tuning runs. |
| `test_encoder.py`, `test_finetune.py` | Automated tests (18 + 10). |
| `make_tiny_bert.py` | Tiny random BERT for offline tests of the code logic (not for real results). |

Outputs outside this folder:

```
features/bert-base-uncased_len128/{mean,cls}/        precomputed frozen features (committed)
features/bert-base-uncased_len128_ext/{mean,cls}/    features for the extended train set (NOT committed, ~100 MB; recompute, see below)
reports/finetune/<tag>/seed_<s>/                     test_proba.npy, dev_proba.npy, metrics.json (thresholds inside)
reports/finetune/<tag>/summary.json                  mean and std over seeds
reports/finetune/baseline_logreg_mean/seed_0/        baseline test probabilities
reports/final_evaluation/{tuned,fixed}/<tag>/seed_<s>/   metrics.json, classification_report.csv (shared evaluation)
reports/final_evaluation/summary.csv                 one table with all models
```

Run tags: `ft<N>_<data>_<pooling>`, e.g. `ft4_processed_mean` = top 4 layers, `data/processed`, mean pooling.

## Setup

```bash
python -m pip install -r frozen_bert/requirements.txt
pytest -q frozen_bert/test_encoder.py frozen_bert/test_finetune.py     # downloads bert-base-uncased (~440 MB)
```

The data of participant 1 is not on this branch (`data/` is ignored). Get it with:

```bash
git fetch origin
git archive origin/Data_preparation,model_evaluation data | tar -x
```

## Reproduce

**Frozen features** (about one minute on CPU). Model version is pinned to a commit hash:

```bash
python frozen_bert/extract_features.py --data-dir data/processed --out-dir features \
    --model bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594 \
    --max-length 128 --batch-size 32

# extended training set: use a separate tag so the existing features are not overwritten
python frozen_bert/extract_features.py --data-dir data/extended --out-dir features \
    --model bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594 \
    --max-length 128 --batch-size 32 --tag bert-base-uncased_len128_ext
```

Row `i` of `X` belongs to `ids[i]`. Always match features and labels by id:

```python
import json, numpy as np, pandas as pd
F = "features/bert-base-uncased_len128/mean"
EMOTIONS = ["anger", "fear", "joy", "sadness", "surprise"]    # fixed label order
def load(split):
    X = np.load(f"{F}/{split}_X.npy")
    ids = json.load(open(f"{F}/{split}_ids.json"))
    df = pd.read_csv(f"data/processed/{split}.csv", dtype={"id": str})
    assert df["id"].tolist() == ids
    return X, df[EMOTIONS].to_numpy()
```

**Fine-tuning** needs a GPU (Google Colab T4 is enough). Example for the top 4 layers, three seeds, test evaluated once:

```bash
python frozen_bert/finetune.py --data-dir data/processed --unfreeze-layers 4 \
    --seeds 42,43,44 --eval-test --revision 86b5e0934494bd15c9632b12f734a8a67f723594
```

Use `--data-dir data/extended` for the extended training set and `--unfreeze-layers 0|4|12` for the other
configurations. Defaults: learning rate 2e-5 (BERT) and 1e-3 (output layer), 4 epochs, batch 32, mean pooling,
class-weighted loss. Results are written to `runs/<tag>/`; copy them to `reports/finetune/`.

**Evaluation** (the file `evaluation.py` of participant 1 must be in the repository root):

```bash
git show "origin/Data_preparation,model_evaluation:evaluation.py" > evaluation.py
python frozen_bert/evaluate_runs.py --runs-dir reports/finetune --out reports/final_evaluation

# baseline probabilities for the comparison with participant 3's model
python frozen_bert/export_baseline_proba.py models/logreg_mean.joblib \
    features/bert-base-uncased_len128/mean reports/finetune/baseline_logreg_mean

# is the difference between two runs real?
python frozen_bert/bootstrap_compare.py reports/finetune/ft4_processed_mean data/processed \
    reports/finetune/baseline_logreg_mean data/processed
```

(`models/` comes from the branch of participant 3: `git archive origin/participant3-classifiers models | tar -x`.
Do not commit `evaluation.py` or `models/` to this branch.)

## Save and use a fine-tuned model

```bash
# in Colab: train ONE seed and save the model (about 2-3 minutes for 12 layers on a T4)
python frozen_bert/finetune.py --data-dir data/processed --unfreeze-layers 12 \
    --seeds 42 --save-model --eval-test --revision 86b5e0934494bd15c9632b12f734a8a67f723594
```

The model of the **first** seed is saved to `runs/<tag>/seed_42/model/` in a standard format:

```
model.safetensors      BERT weights (Hugging Face format)
config.json            BERT configuration
tokenizer.json, tokenizer_config.json
head.safetensors       the trained output layer (5 emotions)
emotion_config.json    emotion order, pooling, max length, thresholds (tuned on dev), base model
```

Use it anywhere (only torch, transformers, safetensors needed):

```python
import sys; sys.path.insert(0, "frozen_bert")
from emotion_model import FineTunedEmotionModel
model = FineTunedEmotionModel.load("path/to/seed_42/model")
model.predict_proba(["I am so scared of what happens next."])   # (1, 5)
model.explain("I am so scared of what happens next.")           # {"fear": {"probability": ..., "present": ...}, ...}
```

The loaded model reproduces the probabilities saved during training (checked by a test). Retraining with the same seed
should give almost the same numbers; verify them with `--eval-test`, since GPU training is not bit-for-bit deterministic.

## Rules of the experiments

- train is used for learning, dev for the best epoch and thresholds, test only for the final comparison.
- The same `encode` function and the same data split are used everywhere. One variable is changed per experiment.
- Report seeds or intervals, not single numbers. Dev has only 115 texts, so differences of one or two points
  on dev mean nothing.

## Known limitations and open items

- **Saved model.** The runs in `reports/finetune/` contain only predictions and metrics (they were made before
  `--save-model` existed). To get a usable model, retrain the chosen configuration with `--save-model` (see "Save and use
  a fine-tuned model"). The weights are about 440 MB, too large for a normal git repository: share them via Google Drive
  or the Hugging Face Hub, not via git.
- Hyper-parameters of fine-tuning were not tuned (default values only); three seeds per configuration.
- The "0 layers" run is a control (a neural output layer on frozen BERT) and is probably under-trained;
  the baseline is the logistic regression of participant 3.
- Extended data: the German part has 30.7% texts without any emotion (English 8.6%, Spanish 8.8%), and the label
  *disgust* of the source data is not handled by the data preparation code. A possible effect has not been verified.
  Fear is much rarer in the translated texts (9-14%) than in the English test set (56%).
- The data are cleaned versions of the official splits, so scores are not comparable to the official leaderboard.
- GPU results are not bit-for-bit reproducible; CPU and GPU feature values differ around the 5th-6th decimal.

## Use in the app (participant 4)

```python
import sys; sys.path.insert(0, "frozen_bert")
from encoder import FrozenBertEncoder, EncoderConfig
enc = FrozenBertEncoder(EncoderConfig(
    revision="86b5e0934494bd15c9632b12f734a8a67f723594", pooling="mean", max_length=128))
X = enc.encode(["I am so happy!"])      # shape (1, 768); pass a LIST of texts, not a single string
```
