"""plots.py  -  all figures are saved as PNG files in results/figures/."""
import matplotlib
matplotlib.use("Agg")                       # no window needed (works on servers / Colab)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

import config
from paper_results import PAPER_RESULTS


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_class_distribution(info, filename="class_distribution.png"):
    """Fraud vs genuine in the training data before/after SMOTE, and in the test data."""
    labels = ["Train (before SMOTE)", "Train (after SMOTE)", "Test (untouched)"]
    fraud = [info["train_frauds_before_smote"], info["train_frauds_after_smote"], info["test_frauds"]]
    total = [info["train_rows_before_smote"], info["train_rows_after_smote"], info["test_rows"]]
    genuine = [t - f for t, f in zip(total, fraud)]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, genuine, 0.4, label="Genuine (0)")
    ax.bar(x + 0.2, fraud, 0.4, label="Fraud (1)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_yscale("log")
    ax.set_ylabel("Number of transactions (log scale)")
    ax.set_title("Class distribution")
    ax.legend()
    return _save(fig, filename)


def plot_roc(curve_data, filename="roc_curves.png"):
    """curve_data: {model: (y_true, y_score, auc)}"""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y_true, y_score, auc) in curve_data.items():
        fpr, tpr, _ = roc_curve(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (reproduction)")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, filename)


def plot_pr(curve_data, filename="pr_curves.png"):
    """curve_data: {model: (y_true, y_score, auprc)}"""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y_true, y_score, ap) in curve_data.items():
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        ax.plot(rec, prec, label=f"{name} (AUPRC = {ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves (reproduction)")
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, filename)


def plot_paper_vs_ours(metrics_df, metric, filename):
    """Bar chart: paper value next to our reproduced value for one metric."""
    models = list(metrics_df["model"])
    ours = list(metrics_df[metric])
    paper = [PAPER_RESULTS[m][metric] for m in models]
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, paper, 0.4, label="Paper (reported)")
    ax.bar(x + 0.2, ours, 0.4, label="Ours (reproduced)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(metric.upper())
    ax.set_title(f"{metric.upper()}: paper vs reproduction")
    ax.legend()
    return _save(fig, filename)


def plot_repeated_boxplots(all_df, metric, filename):
    """Spread of one metric over many seeds, one box per model."""
    models = [m for m in config.MODEL_ORDER if m in set(all_df["model"])]
    data = [all_df.loc[all_df["model"] == m, metric].values for m in models]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(data)
    ax.set_xticks(range(1, len(models) + 1))
    ax.set_xticklabels(models)
    paper_vals = [PAPER_RESULTS[m][metric] for m in models]
    ax.scatter(range(1, len(models) + 1), paper_vals, marker="D", color="red", zorder=3,
               label="Paper (reported)")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"{metric.upper()} over repeated runs (different seeds)")
    ax.legend()
    return _save(fig, filename)
