"""
paper_results.py  -  the numbers REPORTED by the original paper.

Paper: Andrade-Arenas, L., & Yactayo-Arias, C. (2025). Comparative analysis of machine
learning models for credit card fraud detection using SMOTE for class imbalance.
International Journal of Safety and Security Engineering, 15(5), 893-901.
DOI: 10.18280/ijsse.150504

Accuracy, recall and F1 come from Table 2 (page 899); AUC-ROC and AUPRC come from the
text of Section 4 / Figures 4 and 5 (page 898).  Please re-check these numbers against
the PDF once before you submit.
"""

PAPER_RESULTS = {
    #            accuracy  recall   f1     roc_auc  auprc
    "NB":       dict(accuracy=0.976, recall=0.867, f1=0.112, roc_auc=0.965, auprc=0.087),
    "LR":       dict(accuracy=0.974, recall=0.918, f1=0.110, roc_auc=0.971, auprc=0.724),
    "KNN":      dict(accuracy=0.998, recall=0.867, f1=0.618, roc_auc=0.948, auprc=0.585),
    "DT":       dict(accuracy=0.997, recall=0.795, f1=0.536, roc_auc=0.920, auprc=0.311),
    "RF":       dict(accuracy=0.999, recall=0.836, f1=0.872, roc_auc=0.978, auprc=0.871),
    "XGBoost":  dict(accuracy=0.999, recall=0.867, f1=0.837, roc_auc=0.983, auprc=0.867),
    "AdaBoost": dict(accuracy=0.975, recall=0.938, f1=0.116, roc_auc=0.927, auprc=0.808),
}

# 95% bootstrap confidence intervals printed in Table 2 (accuracy, recall, f1)
PAPER_CI = {
    "NB":       dict(accuracy=(0.973, 0.976), recall=(0.814, 0.930), f1=(0.091, 0.125)),
    "LR":       dict(accuracy=(0.973, 0.976), recall=(0.871, 0.961), f1=(0.095, 0.133)),
    "KNN":      dict(accuracy=(0.997, 0.998), recall=(0.817, 0.927), f1=(0.525, 0.647)),
    "DT":       dict(accuracy=(0.997, 0.998), recall=(0.693, 0.854), f1=(0.454, 0.595)),
    "RF":       dict(accuracy=(0.999, 0.999), recall=(0.745, 0.888), f1=(0.788, 0.892)),
    "XGBoost":  dict(accuracy=(0.999, 0.999), recall=(0.782, 0.914), f1=(0.705, 0.823)),
    "AdaBoost": dict(accuracy=(0.962, 0.965), recall=(0.849, 0.957), f1=(0.068, 0.095)),
}

# Entries where the paper's own point estimate lies OUTSIDE its own confidence interval.
# (Mention these in the report under "threats to reproducibility".)
PAPER_INCONSISTENT = {
    ("XGBoost", "f1"): "paper: F1 0.837 but its CI is [0.705, 0.823]",
    ("AdaBoost", "accuracy"): "paper: accuracy 0.975 but its CI is [0.962, 0.965]",
    ("AdaBoost", "f1"): "paper: F1 0.116 but its CI is [0.068, 0.095]",
}

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "AUC-ROC",
    "auprc": "AUPRC",
}
