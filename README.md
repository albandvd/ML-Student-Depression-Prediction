# Student Depression Prediction

Predicting whether a student reports depression from survey answers (tabular data, binary classification). The project explores the dataset, then compares five models — an MLP, Logistic Regression, Random Forest, and two in-context tabular foundation models (TabPFN v1 and Kumo-Tabular) — on the same held-out splits.

## What is in this folder

| Path                                         | What it is                                                                          |
| --------------------------------------------- | ------------------------------------------------------------------------------------ |
| `01_dataset_exploration.ipynb`                | Description, exploration, preprocessing, train/val/test split                        |
| `02_baseline_experiment.ipynb`                | Majority-class reference + MLP baseline + feature-group importance (bonus)            |
| `03_kumo_tabular_experiment.ipynb`            | Kumo-Tabular (in-context foundation model, no training) — needs Linux/Colab, PyTorch ≥2.7 |
| `04_tabpfn_experiment.ipynb`                  | TabPFN v1 (in-context foundation model, no training) — runs locally (`.venv-tabpfn`)  |
| `05_logistic_regression_experiment.ipynb`     | Logistic Regression baseline                                                           |
| `06_random_forest_experiment.ipynb`           | Random Forest baseline                                                                 |
| `07_models_comparison.ipynb`                  | Final side-by-side comparison of all five models                                       |
| `dataset/student-depression-dataset.csv`      | Raw data (see below)                                                                   |
| `results/`                                    | Metrics, figures and the splits produced by notebook 01                                |

Inside `results/`:

- `split_summary.csv` — row counts and class balance of the three splits.
- Per-model metrics and comparison files: `baseline_mlp_metrics.json` / `baseline_mlp_summary.csv`, `logreg_metrics.json` / `logreg_comparison.csv`, `rf_metrics.json` / `rf_comparison.csv`, `tabpfn_metrics.json` / `tabpfn_vs_mlp_comparison.csv`, `kumo_tabular_metrics.json` / `kumo_vs_mlp_comparison.csv`.
- `bonus_feature_groups.csv` — feature-group ablation (notebook 02).
- `all_models_comparison.csv` — the single consolidated table built by notebook 07 (one row per model × split).
- `figures/` —
  - `fig1`-`fig4`: dataset exploration (target distribution, numeric/categorical distributions, correlation heatmap).
  - `fig5`-`fig7`: MLP baseline (training curves, test confusion matrix) and feature-group importance.
  - `fig8`-`fig9`: Logistic Regression (test confusion matrix, coefficients).
  - `fig10`-`fig11`: Random Forest (test confusion matrix, feature importances).
  - `fig12`-`fig17`: all-models comparison (macro-F1 overview, zoomed metrics, validation→test gap, cost comparison, confusion-matrix grid, feature-importance recap).
  - `fig18`: Kumo-Tabular test confusion matrix.
  - `fig19`: TabPFN v1 test confusion matrix.
- `splits/` contains `train.csv`, `val.csv` and `test.csv` (19,509 / 4,180 / 4,181 rows), already preprocessed and one-hot encoded for the MLP/Logistic Regression/Random Forest. Notebooks 03 and 04 re-derive the *same rows*, but keep categoricals unencoded (or ordinal-encoded for TabPFN), since the foundation models need raw categorical structure instead of one-hot columns — see each notebook's section 1-2.

## Getting the data

The data is the Kaggle [Student Depression Dataset](https://www.kaggle.com/datasets/hopesb/student-depression-dataset). If `dataset/student-depression-dataset.csv` is missing, download it from that page and put it at that path.

## Reproducing the results

Two environments are used:

- The main environment (`requirements.txt`: `pandas`, `numpy`, `scikit-learn`, `torch`, `matplotlib`, `seaborn`, `jupyter`) runs notebooks 01, 02, 03, 05, 06, 07.
- A separate environment (`requirements-tabpfn.txt`, Python 3.12 + `torch==2.2.2` + `tabpfn==0.1.11`) runs notebook 04 only — TabPFN needs an older PyTorch than the rest of the project.

Reproduction order:

1. `01_dataset_exploration.ipynb` — writes `results/splits/` and figures 1-4. Everything downstream depends on this.
2. `02_baseline_experiment.ipynb`, `05_logistic_regression_experiment.ipynb`, `06_random_forest_experiment.ipynb` — independent of each other, each reads `results/splits/` and writes its own metrics/figures. (02's bonus section takes about 15 minutes; 05 and 06 are fast.)
3. `04_tabpfn_experiment.ipynb` — run in `.venv-tabpfn`; re-derives the same rows as `results/splits/` (unencoded) and checks that against them before fitting; takes 1-2 minutes.
4. `03_kumo_tabular_experiment.ipynb` — **requires Linux or Colab with PyTorch ≥2.7**; there is no compatible wheel for Intel macOS, so it cannot be executed on this project's development machine. It is kept as a ready-to-run artifact: the cleaning/split code matches notebook 01 exactly (with the same `results/splits/` sanity check as notebook 04), but the cached outputs and `results/kumo_tabular_metrics.json` in this repo are **stale**, from an older run on a slightly different (unfiltered) split. Re-run it on a compatible machine to refresh those numbers; it takes roughly 50 minutes on CPU.
5. `07_models_comparison.ipynb` — reads every `results/*.json` and rebuilds `results/all_models_comparison.csv` and figures 12-17; takes a few seconds.

Run everything from the project root (paths are relative). Everything uses `random_state=42`, so the numbers should be the same on a rerun (except Kumo-Tabular/notebook 03, pending a re-run on a compatible machine).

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

Split: one random 70/15/15 split, stratified on `Depression` (19,509 train, 4,180 validation, 4,181 test). The median, the scaler and the one-hot columns are all fitted on the training set only, then applied to validation and test, so no information leaks from them into training. Notebooks 03 and 04 (the foundation models) reproduce this same cleaning and split — row for row, verified with an assertion against `results/splits/` — but skip the scaling/one-hot step, since those models expect raw or ordinal-encoded categoricals instead.

### What models did we implement?

1. **Majority-class classifier** (always predicts "depressed") — a sanity check, shows the accuracy you get for free.
2. **MLP** (PyTorch, notebook 02): 2 hidden layers of 16 and 8 units, ReLU, Adam, L2 penalty `alpha=1e-2`, batch size 64, learning rate `1e-4`, early stopping (patience 15, max 300 epochs).
3. **Logistic Regression** (scikit-learn, notebook 05).
4. **Random Forest** (scikit-learn, notebook 06).
5. **TabPFN v1** (notebook 04) — an in-context tabular foundation model: no gradient training, conditions on a labeled context set (capped at 1,000 rows out of the 19,509-row training pool, ≈5.1%) and predicts directly.
6. **Kumo-Tabular** (notebook 03) — same in-context idea as TabPFN, using the full training pool as context; needs PyTorch ≥2.7, so it could only be run previously on Colab (see the caveat above — its numbers predate the `Profession` filter fix).

### Final comparison (notebook 07, test set)

| Model                 | Accuracy | Macro-F1 | ROC-AUC |
| ---------------------- | -------- | -------- | ------- |
| Majority class          | 0.585    | 0.369    | —       |
| Random Forest           | 0.854    | 0.849    | 0.922   |
| Logistic Regression     | 0.853    | 0.848    | 0.926   |
| MLP                     | 0.852    | 0.847    | 0.924   |
| TabPFN v1                | 0.850    | 0.845    | 0.922   |
| Kumo-Tabular *(stale)*  | 0.850    | 0.844    | 0.921   |

All five real models clear the majority-class floor by a wide margin, but the full spread between the best and worst of them is only about 0.007 macro-F1 — the same order of magnitude as the sampling noise you'd expect from resampling a ~4,180-row test split. They are **statistically tied**; the table is not a ranking. `class_weight="balanced"` was tried on Logistic Regression and Random Forest and moved accuracy/macro-F1 by at most ~0.002 in either direction — not worth adopting given the mild 58.5/41.5 imbalance. Kumo-Tabular and TabPFN pay orders of magnitude more time per prediction than any trained model (seconds-to-minutes of in-context inference vs. a training run of well under a second), since they never train and instead pay their full cost again at every call. Given the tie on accuracy, Logistic Regression is the practical choice here: fastest to train (0.05s) and directly interpretable via its signed coefficients.

### Which features matter?

Section 8 of notebook 02 trains the same MLP on groups of features (validation split, mean over 5 seeds). Mental-health history (suicidal thoughts, family history) matters most: alone it reaches a macro-F1 of 0.77, and removing it costs 0.05. Academic features (-0.04), financial stress and lifestyle (-0.01 each) follow. Demographics and city add nothing. Logistic Regression's coefficients and Random Forest's impurity-based importances (notebooks 05-06, recapped in notebook 07 section 9) agree: suicidal-thoughts history, academic pressure and financial stress dominate in both.

### What problems did we run into?

- **Overfitting right away** on the MLP's first configuration (32/16 units, `alpha=1e-4`, batch 32, lr `1e-3`): validation loss bottomed out after about one epoch. Moving to a smaller, more regularised network (16/8 units, `alpha=1e-2`, batch 64, lr `1e-4`) fixed it (fig5). Several settings changed at once, so we can't attribute the fix to one of them specifically.
- **No class weights** by default — the 58.5/41.5 imbalance isn't corrected during training. Macro-F1 is reported next to accuracy for that reason; `class_weight="balanced"` was tried later on Logistic Regression/Random Forest and didn't help (see above).
- **Sparse input** — many one-hot columns come from `Degree` (28 values) and `City`, some of them very rare.
- **Dirty `City` column** — values that aren't cities (names, `"3.0"`, degrees); 26 rows affected, grouped into `Other`.
- **Kumo-Tabular can't run locally.** It requires PyTorch ≥2.7, for which there is no Intel-macOS wheel; it could only be executed on Colab, and a cleaning bug (missing `Profession` filter, found later) means those cached results predate the fix. TabPFN v1 was added as a locally-runnable substitute from the same model family, but it caps the context set at 1,000 rows.
- **A cleaning inconsistency between notebooks**, found during a later review: notebooks 03 and 04 initially did *not* filter `Profession == "Student"` the way notebook 01 does, so their train/val/test rows (19,530 train) didn't match `results/splits/` (19,509 train) even though they used the same `random_state` and split proportions. Both notebooks now replicate notebook 01's cleaning exactly and assert their splits match `results/splits/` row-for-row; notebook 04 has been re-run against the fix, notebook 03 is pending a re-run on a compatible machine.

### What is the next experiment?

- Re-run `03_kumo_tabular_experiment.ipynb` on Colab/Linux to replace its stale, pre-fix numbers, and fold the corrected result into `07_models_comparison.ipynb`.
- Quantify the "statistical tie" with a bootstrap confidence interval on macro-F1 per model (resample the test set, ~1000 draws), rather than reading single point estimates off `results/all_models_comparison.csv`.
- Given that `class_weight="balanced"`, Logistic Regression, Random Forest, TabPFN and Kumo-Tabular have all now been tried with no model pulling clearly ahead, further gains most likely require new features or a fundamentally different modeling approach rather than more classical/foundation-model baselines on this feature set.
