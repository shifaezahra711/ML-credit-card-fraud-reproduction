"""
models.py  -  the seven models of the paper.

The paper does NOT report any hyper-parameters, so every model uses the library defaults
(only the random seed is fixed, and a few settings are raised so the training converges).
Write this in your report as an "unavoidable deviation / assumption".
"""
from collections import OrderedDict

from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import config


def build_models(seed, names=None):
    all_models = OrderedDict([
        ("NB", GaussianNB()),
        ("LR", LogisticRegression(max_iter=1000, random_state=seed)),
        ("KNN", KNeighborsClassifier(n_jobs=-1)),
        ("DT", DecisionTreeClassifier(random_state=seed)),
        ("RF", RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)),
        ("XGBoost", XGBClassifier(random_state=seed, n_jobs=-1, eval_metric="logloss",
                                  tree_method="hist")),
        ("AdaBoost", AdaBoostClassifier(random_state=seed)),
    ])
    names = names or config.MODEL_ORDER
    unknown = [n for n in names if n not in all_models]
    if unknown:
        raise ValueError(f"Unknown model name(s): {unknown}. Choose from {list(all_models)}")
    return OrderedDict((n, all_models[n]) for n in names)
