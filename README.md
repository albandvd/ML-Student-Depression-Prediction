# Student Depression Prediction

Predicting whether a student reports depression from survey answers (tabular data, binary classification). This project has two parts: a first look at the dataset (Part A) and a first baseline model (Part B).

## What is in this folder

| Path                                       | What it is                                                            |
| ------------------------------------------ | --------------------------------------------------------------------- |
| `01_dataset_exploration.ipynb`           | Part A: description, exploration, preprocessing, train/val/test split |
| `02_baseline_experiment.ipynb`           | Part B: majority-class reference + MLP baseline + feature-group importance (bonus)                |
| `dataset/student-depression-dataset.csv` | Raw data (see below)                                                  |
| `results/`                               | Metrics, figures and the splits produced by Part A                    |

Inside `results/`:

- `baseline_mlp_metrics.json` holds the MLP configuration, training info and val/test metrics.
- `baseline_mlp_summary.csv`, `bonus_feature_groups.csv` and `split_summary.csv` are the summary tables.
- `figures/` contains fig1-fig4 (Part A: target, numeric and categorical distributions, correlations) and fig5-fig7 (Part B: training curves, test confusion matrix, feature-group importance).
- `splits/` contains `train.csv`, `val.csv` and `test.csv`, already preprocessed.

## Getting the data

The data is the Kaggle [Student Depression Dataset](https://www.kaggle.com/datasets/hopesb/student-depression-dataset). If `dataset/student-depression-dataset.csv` is missing, download it from that page and put it at that path.

## Reproducing the results

You need Python 3 with `pandas`, `numpy`, `scikit-learn`, `torch`, `matplotlib`, `seaborn` and Jupyter.

1. Run `01_dataset_exploration.ipynb`. It writes the splits to `results/splits/` and the Part A figures to `results/figures/`.
2. Run `02_baseline_experiment.ipynb`. It reads those splits and writes the metrics and figures of Part B (about 15 minutes, mostly the bonus section).

Run both notebooks from the project root (the paths are relative), in this order, because Part B depends on the files written by Part A. Everything uses `random_state=42`, so the numbers should be the same on a rerun.

---

## Short experimental report

### What data did we use?

The Student Depression Dataset: 27,901 rows and 18 columns, one row per student, with survey answers such as age, gender, city, academic pressure, CGPA, study satisfaction, sleep, diet, financial stress, suicidal thoughts and family history. The label is `Depression` (0/1), and about 58.5% of students are labelled 1, so the classes are a bit imbalanced.

Preprocessing (details and reasons are in notebook 01):

- Dropped `id`, `Work Pressure` and `Job Satisfaction`.
- Kept only rows where `Profession` is "Student" (27,870 rows left, 31 removed), then dropped `Profession` (constant).
- Grouped the 32 least frequent cities, plus the noisy entries like `"3.0"` or `"M.Tech"`, into `Other`.
- Turned `Sleep Duration` into an ordered number.
- Filled the 3 missing `Financial Stress` values and the 9 `CGPA = 0` values with the training median.
- Scaled the numeric columns and one-hot encoded the other categorical columns, which gives 66 input features.

Split: one random 70/15/15 split, stratified on `Depression` (19,509 train, 4,180 validation, 4,181 test). The median, the scaler and the one-hot columns are all fitted on the training set only, then applied to validation and test, so no information leaks from them into training.

### What baseline did we implement?

Two things:

1. A majority-class classifier (always predicts "depressed"). It is only a sanity check: it shows what accuracy you get for free.
2. A small MLP written in PyTorch (`nn.Module`, `BCEWithLogitsLoss`): 2 hidden layers of 16 and 8 units, ReLU, Adam, L2 penalty `alpha=1e-2`, batch size 64, learning rate `1e-4`, early stopping on 10% of the training data with patience 15 (max 300 epochs), best weights restored.

### What was the initial performance?

| Model          | Split      | Accuracy | Macro-F1 | ROC-AUC |
| -------------- | ---------- | -------- | -------- | ------- |
| Majority class | test       | 0.585    | 0.369    | -       |
| MLP            | validation | 0.844    | 0.838    | 0.915   |
| MLP            | test       | 0.852    | 0.847    | 0.924   |

The MLP is far above the trivial reference, so the features clearly carry signal. Training stopped after 34 epochs (best epoch: 18, about 12 seconds). These are single-run results (seed 42): the mean validation macro-F1 over 5 seeds is 0.832.

### Which features matter?

Section 8 of notebook 02 trains the same MLP on groups of features (validation split, mean over 5 seeds). Mental-health history (suicidal thoughts, family history) matters most: alone it reaches a macro-F1 of 0.77, and removing it costs 0.05. Academic features (-0.04), financial stress and lifestyle (-0.01 each) follow. Demographics and city add nothing.

### What problems did we run into?

- **Overfitting right away.** With our first configuration (32 and 16 units, `alpha=1e-4`, batch size 32, learning rate `1e-3`), the validation loss was lowest after roughly one epoch and then went up while the training loss kept going down. We moved to a smaller and more regularised network (16 and 8 units, `alpha=1e-2`, batch size 64, learning rate `1e-4`); the train and validation losses now stay close (fig5). We changed several settings at once, so we can't say which one mattered. This was a quick manual adjustment, not a proper search.
- **No class weights.** The 58.5/41.5 imbalance isn't corrected during training (`pos_weight=None`). We report macro-F1 next to accuracy for that reason.
- **Sparse input.** Many one-hot columns come from `Degree` (28 values) and `City`, and some of them are very rare.
- **Dirty `City` column.** It contains values that are not cities (names, `"3.0"`, degrees). Only 26 rows are affected, and we grouped them into `Other`.

### What is the next experiment?

- Compare against classical models on the same splits (logistic regression, gradient-boosted trees).
- Handle the class imbalance explicitly (`pos_weight` in the loss).
