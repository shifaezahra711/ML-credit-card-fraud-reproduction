"""
run_repeated.py  -  repeat the experiment with several random seeds (Task D of the brief).

Each seed changes the train/test split, the SMOTE samples and the models' random states.
The script reports  mean +/- standard deviation  for every model and metric, and checks
whether the paper's value lies inside our spread.

Results are saved after EVERY seed, so if the run is interrupted nothing is lost.

Examples
    python run_repeated.py                          # 10 seeds, all 7 models (slow: KNN, RF)
    python run_repeated.py --n-seeds 5              # fewer seeds
    python run_repeated.py --models NB LR DT RF XGBoost AdaBoost --n-seeds 10
    python run_repeated.py --quick --n-seeds 3      # fast test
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
from paper_results import METRIC_LABELS, PAPER_RESULTS

METRIC_KEYS = list(METRIC_LABELS.keys())          # accuracy, recall, f1, roc_auc, auprc


def summarise(all_df):
    """mean and std per model/metric + comparison with the paper."""
    rows = []
    for model in [m for m in config.MODEL_ORDER if m in set(all_df["model"])]:
        sub = all_df[all_df["model"] == model]
        for key, label in METRIC_LABELS.items():
            mean = float(sub[key].mean())
            std = float(sub[key].std(ddof=1)) if len(sub) > 1 else float("nan")
            paper = PAPER_RESULTS[model][key]
            inside = "yes" if (std == std and abs(paper - mean) <= 2 * std) else "no"
            rows.append({
                "Model": model,
                "Metric": label,
                "Paper result": paper,
                "Our mean": round(mean, 3),
                "Our std": round(std, 3),
                "Mean +/- std": f"{mean:.3f} +/- {std:.3f}",
                "Difference (mean - paper)": round(mean - paper, 3),
                "Paper inside mean +/- 2 std?": inside,
                "Runs": len(sub),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Repeat the experiment with different seeds.")
    parser.add_argument("--n-seeds", type=int, default=config.N_REPEAT_SEEDS)
    parser.add_argument("--start-seed", type=int, default=config.REPEAT_SEED_START)
    parser.add_argument("--models", nargs="+", default=config.MODEL_ORDER)
    parser.add_argument("--data", type=str, default=str(config.DATA_PATH))
    parser.add_argument("--quick", action="store_true", help="use a 25%% subset (fast test)")
    args = parser.parse_args()

    logger = utils.setup_logger("run_repeated")
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = data_utils.load_data(Path(args.data), quick=args.quick, seed=args.start_seed, logger=logger)
    data_summary = data_utils.check_data(df, logger, quick=args.quick)

    seeds = list(range(args.start_seed, args.start_seed + args.n_seeds))
    logger.info("Seeds: %s | models: %s", seeds, args.models)

    all_rows = []
    out_all = config.RESULTS_DIR / "repeated_runs_all.csv"
    for i, seed in enumerate(seeds, start=1):
        logger.info("===== Run %d of %d (seed %d) =====", i, len(seeds), seed)
        X_train, y_train, X_test, y_test, _ = data_utils.split_and_prepare(df, seed, logger)
        for name, model in build_models(seed, args.models).items():
            t0 = time.time()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_score = model.predict_proba(X_test)[:, 1]
            m = metrics_utils.compute_metrics(y_test, y_pred, y_score)
            m.update({"model": name, "seed": seed, "seconds": round(time.time() - t0, 1)})
            all_rows.append(m)
            logger.info("seed %d | %-9s acc=%.3f recall=%.3f F1=%.3f AUC=%.3f AUPRC=%.3f (%.0fs)",
                        seed, name, m["accuracy"], m["recall"], m["f1"], m["roc_auc"], m["auprc"],
                        m["seconds"])
        pd.DataFrame(all_rows).to_csv(out_all, index=False)       # save after every seed

    all_df = pd.DataFrame(all_rows)
    summary = summarise(all_df)
    summary.to_csv(config.RESULTS_DIR / "repeated_runs_summary.csv", index=False)
    with open(config.RESULTS_DIR / "repeated_runs_summary.md", "w", encoding="utf-8") as f:
        f.write(utils.df_to_markdown(summary))
    logger.info("Saved repeated_runs_all.csv, repeated_runs_summary.csv and .md")

    for metric in ("f1", "auprc", "roc_auc", "recall"):
        plots.plot_repeated_boxplots(all_df, metric, f"repeated_{metric}_boxplot.png")

    utils.save_run_config(config.RESULTS_DIR / "run_config_repeated.json",
                          extra={"seeds": seeds, "quick_mode": args.quick,
                                 "data_summary": data_summary, "models_run": args.models})
    logger.info("Done.")


if __name__ == "__main__":
    main()
