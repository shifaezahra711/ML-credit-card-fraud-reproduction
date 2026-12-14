"""metrics_utils.py  -  accuracy, recall, F1, AUC-ROC, AUPRC and bootstrap confidence intervals."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

import config


def compute_metrics(y_true, y_pred, y_score):
    """The fraud class (Class = 1) is the positive class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "auprc": average_precision_score(y_true, y_score),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def bootstrap_ci(y_true, y_pred, n_resamples=None, seed=42, alpha=None):
    """
    95% bootstrap confidence intervals for accuracy, recall and F1, as in the paper
    (Section 3.5.7: 1,000 resamples of the test-set predictions, with replacement).
    """
    n_resamples = n_resamples or config.BOOTSTRAP_RESAMPLES
    alpha = alpha or config.CI_ALPHA
    rng = np.random.default_rng(seed)
    t_all = np.asarray(y_true).astype(bool)
    p_all = np.asarray(y_pred).astype(bool)
    n = len(t_all)

    acc = np.empty(n_resamples)
    rec = np.empty(n_resamples)
    f1 = np.empty(n_resamples)
    for b in range(n_resamples):
        idx = rng.integers(0, n, n)
        t, p = t_all[idx], p_all[idx]
        tp = np.sum(t & p)
        fp = np.sum(~t & p)
        fn = np.sum(t & ~p)
        tn = n - tp - fp - fn
        acc[b] = (tp + tn) / n
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec[b] = r
        f1[b] = 2 * pr * r / (pr + r) if (pr + r) > 0 else 0.0

    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    out = {}
    for name, arr in (("accuracy", acc), ("recall", rec), ("f1", f1)):
        out[f"{name}_ci_low"] = float(np.percentile(arr, lo))
        out[f"{name}_ci_high"] = float(np.percentile(arr, hi))
    return out
