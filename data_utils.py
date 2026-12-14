"""data_utils.py  -  load the dataset, check it, split it, scale it, apply SMOTE."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config


def load_data(path, quick=False, seed=42, logger=None):
    """Read creditcard.csv. With quick=True a stratified 25% subset is used (for testing)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Download creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and place it in the 'data' folder (see README.md)."
        )
    df = pd.read_csv(path)
    if quick:
        df, _ = train_test_split(df, train_size=config.QUICK_FRACTION,
                                 stratify=df[config.TARGET], random_state=seed)
        df = df.reset_index(drop=True)
        if logger:
            logger.info("QUICK MODE: using a stratified %.0f%% subset (%d rows). "
                        "Results are NOT final.", config.QUICK_FRACTION * 100, len(df))
    return df


def check_data(df, logger, quick=False):
    """Compare the loaded data with what the paper says (Section 3.3.1 and Table 1)."""
    n_rows, n_cols = df.shape
    n_missing = int(df.isna().sum().sum())
    n_fraud = int((df[config.TARGET] == 1).sum())
    logger.info("Dataset shape: %d rows x %d columns", n_rows, n_cols)
    logger.info("Missing values: %d", n_missing)
    logger.info("Fraud: %d (%.3f%%) | Genuine: %d", n_fraud, 100 * n_fraud / n_rows, n_rows - n_fraud)
    logger.info("Duplicate rows: %d", int(df.duplicated().sum()))

    if not quick:
        if (n_rows, n_cols, n_fraud) != (config.EXPECTED_ROWS, config.EXPECTED_COLUMNS, config.EXPECTED_FRAUDS):
            logger.warning("The data does NOT match the paper (expected %d rows, %d columns, %d frauds). "
                           "Check that you downloaded the right file.",
                           config.EXPECTED_ROWS, config.EXPECTED_COLUMNS, config.EXPECTED_FRAUDS)
        else:
            logger.info("OK: the data matches the numbers stated in the paper.")
    return {"rows": n_rows, "columns": n_cols, "missing": n_missing, "frauds": n_fraud}


def split_and_prepare(df, seed, logger=None):
    """
    1) stratified 80/20 split        (paper: 80% train, 20% test)
    2) scale Time and Amount          (scaler fitted on the TRAIN part only)
    3) SMOTE on the TRAIN part only   (the test part stays imbalanced, like real life)
    """
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        stratify=y if config.STRATIFY else None,
        random_state=seed,
    )
    X_train = X_train.copy()
    X_test = X_test.copy()

    if config.SCALE_COLUMNS:
        scaler = StandardScaler()
        X_train[config.SCALE_COLUMNS] = scaler.fit_transform(X_train[config.SCALE_COLUMNS])
        X_test[config.SCALE_COLUMNS] = scaler.transform(X_test[config.SCALE_COLUMNS])

    smote = SMOTE(random_state=seed, **config.SMOTE_PARAMS)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    info = {
        "seed": seed,
        "train_rows_before_smote": int(len(y_train)),
        "train_frauds_before_smote": int(y_train.sum()),
        "train_rows_after_smote": int(len(y_res)),
        "train_frauds_after_smote": int(y_res.sum()),
        "test_rows": int(len(y_test)),
        "test_frauds": int(y_test.sum()),
    }
    if logger:
        logger.info("Split (seed=%d): train %d rows (%d fraud) -> after SMOTE %d rows (%d fraud) | "
                    "test %d rows (%d fraud, untouched)",
                    seed, info["train_rows_before_smote"], info["train_frauds_before_smote"],
                    info["train_rows_after_smote"], info["train_frauds_after_smote"],
                    info["test_rows"], info["test_frauds"])
    return X_res, y_res, X_test, y_test, info
