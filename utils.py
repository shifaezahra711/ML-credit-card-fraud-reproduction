"""utils.py  -  small helpers: logging, saving the run configuration, markdown tables."""
import json
import logging
import platform
import sys
from datetime import datetime
from importlib import metadata

import config


def setup_logger(name):
    """Log to the screen AND to a file in logs/ (evidence of execution)."""
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = config.LOGS_DIR / f"{name}_{stamp}.log"

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    logger.info("Log file: %s", log_file)
    return logger


def library_versions():
    names = ["numpy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost", "matplotlib"]
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = "not installed"
    return out


def save_run_config(path, extra=None):
    """Save seed, split, SMOTE settings and library versions next to the results."""
    cfg = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": library_versions(),
        "test_size": config.TEST_SIZE,
        "stratify": config.STRATIFY,
        "default_seed": config.DEFAULT_SEED,
        "scale_columns": config.SCALE_COLUMNS,
        "smote_params": config.SMOTE_PARAMS,
        "bootstrap_resamples": config.BOOTSTRAP_RESAMPLES,
        "models": config.MODEL_ORDER,
    }
    if extra:
        cfg.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return cfg


def df_to_markdown(df, floatfmt="{:.3f}"):
    """Tiny markdown-table writer (so we do not need the 'tabulate' package)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
