"""
run_experiment.py  -  ONE complete experiment (one seed).

What it does
    1. loads and checks the dataset
    2. stratified 80/20 split, scales Time/Amount, SMOTE on the training part
    3. trains the 7 models
    4. computes accuracy, precision, recall, F1, AUC-ROC, AUPRC (+ 95% bootstrap CIs)
    5. saves tables, figures, the Reported-vs-Reproduced table and the run configuration

Examples
    python run_experiment.py                 # full run, seed 42
    python run_experiment.py --quick         # 25% of the data, for a fast test
    python run_experiment.py --models NB LR DT RF XGBoost    # skip the slow models
    python run_experiment.py --seed 7
"""
import argparse
import time
from pathlib import Path

import pandas as pd

import config
import data_utils
import metrics_utils
import plots
import utils
from models import build_models
from paper_results import METRIC_LABELS, PAPER_INCONSISTENT, PAPER_RESULTS


def closeness_note(diff):
    d = abs(diff)
    if d <= 0.02:
        return "close (abs. difference <= 0.02)"
    if d <= 0.10:
        return "moderate difference (0.02 to 0.10)"
    return "large difference (more than 0.10)"


def build_comparison_table(metrics_df):
    """Reported vs Reproduced table required by the project brief (Section 5)."""
    rows = []
    for _, r in metrics_df.iterrows():
        model = r["model"]
        for key, label in METRIC_LABELS.items():
            paper = PAPER_RESULTS[model][key]
            ours = float(r[key])
            note = closeness_note(ours - paper)
            if (model, key) in PAPER_INCONSISTENT:
                note += "; " + PAPER_INCONSISTENT[(model, key)]
            rows.append({
                "Model": model,
                "Metric": label,
                "Paper result": paper,
                "Our result": round(ours, 3),
                "Difference (ours - paper)": round(ours - paper, 3),
                "Absolute difference": round(abs(ours - paper), 3),
                "Notes / setting": note,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Reproduce the credit-card-fraud paper (one seed).")
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    parser.add_argument("--models", nargs="+", default=config.MODEL_ORDER, help="subset of models")
    parser.add_argument("--data", type=str, default=str(config.DATA_PATH), help="path to creditcard.csv")
    parser.add_argument("--quick", action="store_true", help="use a 25%% subset (fast test)")
    parser.add_argument("--no-bootstrap", action="store_true", help="skip the confidence intervals")
    args = parser.parse_args()

    logger = utils.setup_logger("run_experiment")
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. data
    df = data_utils.load_data(Path(args.data), quick=args.quick, seed=args.seed, logger=logger)
    data_summary = data_utils.check_data(df, logger, quick=args.quick)

    # ---- 2. split / scale / SMOTE
    X_train, y_train, X_test, y_test, split_info = data_utils.split_and_prepare(df, args.seed, logger)
    plots.plot_class_distribution(split_info)

    # ---- 3 + 4. train and evaluate
    models = build_models(args.seed, args.models)
    rows, roc_data, pr_data = [], {}, {}
    for name, model in models.items():
        logger.info("Training %s ...", name)
        t0 = time.time()
        model.fit(X_train, y_train)
        fit_s = time.time() - t0

        t0 = time.time()
        y_pred = model.predict(X_test)
        y_score = model.predict_proba(X_test)[:, 1]
        pred_s = time.time() - t0

        m = metrics_utils.compute_metrics(y_test, y_pred, y_score)
        if not args.no_bootstrap:
            m.update(metrics_utils.bootstrap_ci(y_test, y_pred, seed=args.seed))
        m.update({"model": name, "seed": args.seed,
                  "fit_seconds": round(fit_s, 2), "predict_seconds": round(pred_s, 2)})
        rows.append(m)
        roc_data[name] = (y_test, y_score, m["roc_auc"])
        pr_data[name] = (y_test, y_score, m["auprc"])
        logger.info("%-9s acc=%.3f recall=%.3f F1=%.3f AUC=%.3f AUPRC=%.3f  (fit %.1fs, predict %.1fs)",
                    name, m["accuracy"], m["recall"], m["f1"], m["roc_auc"], m["auprc"], fit_s, pred_s)

    # ---- 5. save everything
    lead = ["model", "seed", "accuracy", "precision", "recall", "f1", "roc_auc", "auprc",
            "tn", "fp", "fn", "tp", "fit_seconds", "predict_seconds"]
    metrics_df = pd.DataFrame(rows)
    cols = lead + [c for c in metrics_df.columns if c not in lead]
    metrics_df = metrics_df[cols]
    out_csv = config.RESULTS_DIR / f"metrics_seed{args.seed}.csv"
    metrics_df.to_csv(out_csv, index=False)
    logger.info("Saved %s", out_csv)

    comparison = build_comparison_table(metrics_df)
    comparison.to_csv(config.RESULTS_DIR / "comparison_table.csv", index=False)
    with open(config.RESULTS_DIR / "comparison_table.md", "w", encoding="utf-8") as f:
        f.write(utils.df_to_markdown(comparison))
    logger.info("Saved comparison_table.csv / .md")

    plots.plot_roc(roc_data)
    plots.plot_pr(pr_data)
    for metric in ("f1", "auprc", "roc_auc"):
        plots.plot_paper_vs_ours(metrics_df, metric, f"paper_vs_ours_{metric}.png")
    logger.info("Figures saved in %s", config.FIGURES_DIR)

    utils.save_run_config(config.RESULTS_DIR / "run_config.json",
                          extra={"seed_used": args.seed, "quick_mode": args.quick,
                                 "data_summary": data_summary, "split_info": split_info,
                                 "models_run": list(models)})
    logger.info("Done.")


if __name__ == "__main__":
    main()
