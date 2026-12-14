# Reproducing "Comparative Analysis of Machine Learning Models for Credit Card Fraud Detection Using SMOTE for Class Imbalance"

Course project, AIC354 Machine Learning Fundamentals.

**Original paper:** Andrade-Arenas, L., & Yactayo-Arias, C. (2025). *International Journal of Safety and
Security Engineering, 15*(5), 893-901. DOI: https://doi.org/10.18280/ijsse.150504
(open access, CC BY 4.0, PDF: https://www.iieta.org/download/file/fid/172943)

**Goal:** reproduce the paper's main results (accuracy, recall, F1, AUC-ROC, AUPRC of seven models) with the
same dataset, the same 80/20 protocol and SMOTE, then compare "reported vs reproduced" and measure the
variation over repeated runs. This is a reproduction study, not a new model.

---

## 1. Project structure

```
ml_credit_card_fraud/
├── README.md              <- this file
├── requirements.txt       <- libraries to install
├── config.py              <- ALL settings (seed, split, SMOTE, scaling, repeats)
├── paper_results.py       <- the numbers reported in the paper (Table 2, Figures 4-5)
├── utils.py               <- logging, saving the run configuration, markdown tables
├── data_utils.py          <- load + check data, split, scale, SMOTE
├── models.py              <- the seven models (library defaults)
├── metrics_utils.py       <- accuracy, recall, F1, AUC, AUPRC, bootstrap confidence intervals
├── plots.py               <- all figures
├── run_experiment.py      <- ONE full experiment (seed 42) + Reported-vs-Reproduced table
├── run_repeated.py        <- repeated experiments over many seeds (mean +/- std)
├── data/                  <- put creditcard.csv here (not included, see Section 3)
├── results/               <- tables (csv/md), run_config.json, figures/
└── logs/                  <- one log file per run (evidence of execution)
```

No custom classes are needed: each file is a small set of functions with one job.

## 2. Setup

Python 3.10 or newer is required.

```
# Windows (PowerShell) or Linux/macOS: run these inside the project folder
python -m venv .venv
.venv\Scripts\activate            # Windows        |  source .venv/bin/activate  (Linux/macOS)
pip install -r requirements.txt
```

## 3. Dataset (not redistributed)

Download `creditcard.csv` from Kaggle (free account needed):
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
(mirror without Kaggle login: https://www.openml.org/d/1597 )

Licence on Kaggle: Open Database License (database) and Database Contents License (contents).
Put the file here: `data/creditcard.csv`. The program checks that it has 284,807 rows, 31 columns and
492 frauds, exactly as stated in the paper.

(The paper's own reference [16] prints the link as `mlgulb`; the correct owner name is `mlg-ulb`.)

## 4. How to run

```
python run_experiment.py --quick              # 1) fast test on 25% of the data (a few minutes)
python run_experiment.py                      # 2) the full reproduction, seed 42
python run_repeated.py --n-seeds 5            # 3) repeated runs (mean +/- std)
```

Useful options:

* `--models NB LR DT RF XGBoost AdaBoost` runs only some models (KNN is the slowest, so skip it for repeats).
* `--seed 7` uses another seed. `--no-bootstrap` skips the confidence intervals.
* `--data path/to/creditcard.csv` uses a different file location.

Rough running time on a normal laptop for the full data: 15 to 45 minutes for one complete run, because after
SMOTE the training set has about 455,000 rows (k-NN, Random Forest and AdaBoost are the slowest).
Repeated runs multiply this by the number of seeds, so use Google Colab or fewer seeds (5) or leave out k-NN.

Google Colab: open `fraud_reproduction_colab.ipynb`, run the cells from top to bottom, and upload
`creditcard.csv` when asked. It recreates all files and runs the experiments.

## 5. What the program does (the protocol)

1. Load `creditcard.csv`, check shape, missing values and class counts.
2. Stratified split: 80% train / 20% test (seed fixed in `config.py`).
3. Standardise `Time` and `Amount` (scaler fitted on the training part only).
4. SMOTE on the training part only. The test part stays imbalanced.
5. Train NB, LR, k-NN, DT, RF, XGBoost, AdaBoost.
6. Metrics on the test set, with fraud as the positive class: accuracy, precision, recall, F1,
   AUC-ROC, AUPRC, plus 95% bootstrap confidence intervals (1,000 resamples) for accuracy, recall and F1.
7. Save tables, figures, the run configuration and a log file.

## 6. Output files

| File | Content |
|---|---|
| `results/metrics_seed42.csv` | all metrics, confusion-matrix counts and timing per model |
| `results/comparison_table.csv` / `.md` | **Reported vs Reproduced** table (paper, ours, difference, notes) |
| `results/repeated_runs_all.csv` | every model and every seed |
| `results/repeated_runs_summary.csv` / `.md` | mean +/- std per model/metric and "paper inside mean +/- 2 std?" |
| `results/run_config.json` | seed, split, SMOTE settings, library versions |
| `results/figures/` | class distribution, ROC and PR curves, paper-vs-ours bars, repeated-run box plots |
| `logs/` | one log file per execution |

## 7. Assumptions and deviations (write these in the report)

The paper does not report the following, so we had to choose:

* **Hyper-parameters:** none are given, so library defaults are used (LR `max_iter=1000`, RF 100 trees).
* **Random seed and stratification:** not given. We use seed 42 and a stratified split.
* **Normalisation:** the paper only says variables were normalised "when needed". We standardise `Time` and `Amount`.
* **SMOTE:** settings not given. We use the defaults (5 neighbours, balance to 1:1) on the training part only.
* **Software versions:** not given. Ours are saved in `results/run_config.json`.
* **Paper's own inconsistencies:** in Table 2 the point estimate lies outside its own confidence interval for
  XGBoost F1 (0.837 vs [0.705, 0.823]), AdaBoost accuracy (0.975 vs [0.962, 0.965]) and AdaBoost F1
  (0.116 vs [0.068, 0.095]). These are marked in `comparison_table`.
* The paper's AUC-ROC and AUPRC values are read from its text and Figures 4 and 5 (no table), so small
  differences from rounding are possible.

Because the test set contains only about 98 fraud cases, one run is noisy; this is why the repeated runs
(mean +/- std) matter. Report whether the model ranking (RF and XGBoost best) is reproduced even if exact values
differ, and say clearly whether your result is an exact reproduction or an approximation.

## 8. Citation and disclosure

* Paper: see the DOI above. Dataset: Machine Learning Group, ULB, Kaggle (link above).
* Libraries: scikit-learn, imbalanced-learn, XGBoost, pandas, NumPy, Matplotlib.
* AI disclosure: an AI assistant (Claude, Anthropic) helped to plan and draft this code; the group members
  ran, checked and are responsible for all results.
