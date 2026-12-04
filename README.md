# Student Depression Prediction

Predicting whether a student reports depression from survey answers (tabular data, binary classification). This project has two parts: a first look at the dataset (Part A) and a first baseline model (Part B).

## What is in this folder

| Path                                       | What it is                                                            |
| ------------------------------------------ | --------------------------------------------------------------------- |
| `01_dataset_exploration.ipynb`           | Part A: description, exploration, preprocessing, train/val/test split |
| `02_baseline_experiment.ipynb`           | Part B: majority-class reference + simple MLP baseline                |
| `dataset/student-depression-dataset.csv` | Raw data (see below)                                                  |
| `results/`                               | Metrics, figures and the splits produced by Part A                    |

Inside `results/`:

- `baseline_mlp_metrics.json` holds the MLP configuration, training info and val/test metrics.
- `baseline_mlp_summary.csv` and `split_summary.csv` are the summary tables.
- `figures/` contains fig1-fig4 (Part A: target, numeric and categorical distributions, correlations) and fig5-fig6 (Part B: training curves, test confusion matrix).
- `splits/` contains `train.csv`, `val.csv` and `test.csv`, already preprocessed.

## Getting the data

The data is the Kaggle [Student Depression Dataset](https://www.kaggle.com/datasets/hopesb/student-depression-dataset). If `dataset/student-depression-dataset.csv` is missing, download it from that page and put it at that path.

## Reproducing the results

You need Python 3 with `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn` and Jupyter.

1. Run `01_dataset_exploration.ipynb`. It writes the splits to `results/splits/` and the Part A figures to `results/figures/`.
2. Run `02_baseline_experiment.ipynb`. It reads those splits and writes the metrics and figures of Part B.

Run both notebooks from the project root (the paths are relative), in this order, because Part B depends on the files written by Part A. Everything uses `random_state=42`, so the numbers should be the same on a rerun.

---

## Short experimental report

### What data did we use?

The Student Depression Dataset: 27,901 rows and 18 columns, one row per student, with survey answers such as age, gender, city, academic pressure, CGPA, study satisfaction, sleep, diet, financial stress, suicidal thoughts and family history. The label is `Depression` (0/1), and about 58.5% of students are labelled 1, so the classes are a bit imbalanced.

Preprocessing (details and reasons are in notebook 01):

- Dropped `id`, `Work Pressure` and `Job Satisfaction`.
- Kept only rows where `Profession` is "Student" (27,870 rows left, 31 removed).
- Grouped the 32 least frequent cities, plus the noisy entries like `"3.0"` or `"M.Tech"`, into `Other`.
- Turned `Sleep Duration` into an ordered number.
- Filled the 3 missing `Financial Stress` values with the training median.
- Scaled the numeric columns and one-hot encoded the other categorical columns, which gives 67 input features.

Split: one random 70/15/15 split, stratified on `Depression` (19,509 train, 4,180 validation, 4,181 test). The median, the scaler and the one-hot columns are all fitted on the training set only, then applied to validation and test, so no information leaks from them into training.

### What baseline did we implement?

Two things:

1. A majority-class classifier (always predicts "depressed"). It is only a sanity check: it shows what accuracy you get for free.
2. A small MLP (`sklearn.neural_network.MLPClassifier`): 2 hidden layers of 16 and 8 units, ReLU, Adam, `alpha=1e-2`, batch size 64, learning rate `1e-4`, early stopping on 10% of the training data with patience 15 (max 300 epochs).

### What was the initial performance?

| Model          | Split      | Accuracy | Macro-F1 | ROC-AUC |
| -------------- | ---------- | -------- | -------- | ------- |
| Majority class | test       | 0.585    | 0.369    | -       |
| MLP            | validation | 0.839    | 0.832    | 0.913   |
| MLP            | test       | 0.855    | 0.849    | 0.924   |

The MLP is far above the trivial reference, so the features clearly carry signal. Training stopped after 25 epochs (about 2 seconds).

### What problems did we run into?

- **Overfitting right away.** With our first configuration (32 and 16 units, `alpha=1e-4`, batch size 32, learning rate `1e-3`), the validation loss was lowest after roughly one epoch and then went up while the training loss kept going down. We moved to a smaller and more regularised network, which helped only a little (test accuracy 0.852 to 0.855). We changed several settings at once, so we can't say which one mattered. This was a quick manual adjustment, not a proper search.
- **No class weights.** `MLPClassifier` has no `class_weight`, so the 58.5/41.5 imbalance isn't corrected during training. We report macro-F1 next to accuracy for that reason.
- **Sparse input.** Many one-hot columns come from `Degree` (28 values) and `City`, and some of them are very rare.
- **Dirty `City` column.** It contains values that are not cities (names, `"3.0"`, degrees). Only 26 rows are affected, and we grouped them into `Other`.

### What is the next experiment?

- Compare against classical models on the same splits (logistic regression, gradient-boosted trees).
- Handle the class imbalance explicitly (resampling or a model that supports class weights).
- Check which features influence the most the result.
