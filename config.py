"""
config.py  -  every setting of the project lives here.

If your supervisor asks "which seed / split / SMOTE settings did you use?",
the answer is in this one file (and it is also saved in results/run_config.json
every time you run an experiment).
"""
from pathlib import Path

# ----------------------------------------------------------------- folders
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"     # put the Kaggle file here
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
LOGS_DIR = PROJECT_ROOT / "logs"

# ----------------------------------------------------------------- dataset
TARGET = "Class"                 # 1 = fraud, 0 = genuine
EXPECTED_ROWS = 284_807          # numbers stated in the paper (Section 3.3.1)
EXPECTED_COLUMNS = 31
EXPECTED_FRAUDS = 492

# ------------------------------------------------- protocol (paper Sec. 3.3)
TEST_SIZE = 0.20                 # paper: 80% train / 20% test
DEFAULT_SEED = 42                # paper does NOT report a seed -> our choice
STRATIFY = True                  # not stated in the paper -> our assumption

# The paper only says "normalizing the variables when needed" (Sec. 3.1).
# Assumption: only Time and Amount are standardised (V1..V28 are already PCA
# outputs). The scaler is fitted on the TRAIN part only (no leakage).
SCALE_COLUMNS = ["Time", "Amount"]

# SMOTE is applied to the TRAIN part only (the paper's low F1 for NB/LR with
# high accuracy shows that its test set was still imbalanced).
SMOTE_PARAMS = {"k_neighbors": 5, "sampling_strategy": "auto"}

# ------------------------------------------------------------- evaluation
BOOTSTRAP_RESAMPLES = 1000       # paper Sec. 3.5.7: 1,000 resamples, 95% CI
CI_ALPHA = 0.05

# ---------------------------------------------------- repeated experiments
N_REPEAT_SEEDS = 10              # Task D: repeat with different seeds
REPEAT_SEED_START = 42           # seeds 42, 43, ..., 51

# ------------------------------------------------------------------ models
MODEL_ORDER = ["NB", "LR", "KNN", "DT", "RF", "XGBoost", "AdaBoost"]

# ------------------------------------------------------------- quick mode
QUICK_FRACTION = 0.25            # --quick uses a stratified 25% of the data
