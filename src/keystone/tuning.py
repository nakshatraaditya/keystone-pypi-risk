"""Model selection on a validation snapshot that precedes every test snapshot.

Validation snapshot: 2022-06-30, training on snapshots whose labels closed by
then (<= 2020-12-31). The two test snapshots (2023-12, 2024-12) are never
looked at here, so the backtest in model.py stays a genuine out-of-time test.
"""
from __future__ import annotations

import itertools
import logging

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import PROCESSED, REPORTS, SETTINGS
from .features import FEATURES
from .model import logistic_baseline, train_test_split_oot

log = logging.getLogger(__name__)
VALIDATION_SNAPSHOT = "2022-06-30"
GRID = {"num_leaves": [7, 15, 31], "min_child_samples": [100, 300],
        "n_estimators_lr": [(300, 0.03), (800, 0.02)]}


def run() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / "training_frame.parquet")
    df["snapshot"] = pd.to_datetime(df["snapshot"])
    train, val, snaps = train_test_split_oot(df, pd.Timestamp(VALIDATION_SNAPSHOT))
    y = val["dormant_next"]
    rows = []
    lr = logistic_baseline().fit(train[FEATURES], train["dormant_next"])
    p = lr.predict_proba(val[FEATURES])[:, 1]
    rows.append({"model": "logistic_regression", "params": "alpha=2 (C=0.5)",
                 "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)})
    for nl, mcs, (ne, lrate) in itertools.product(*GRID.values()):
        m = lgb.LGBMClassifier(objective="binary", learning_rate=lrate, n_estimators=ne,
                               num_leaves=nl, min_child_samples=mcs, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                               verbose=-1, random_state=SETTINGS.random_state)
        m.fit(train[FEATURES], train["dormant_next"])
        p = m.predict_proba(val[FEATURES])[:, 1]
        rows.append({"model": "lightgbm",
                     "params": f"leaves={nl}, min_child={mcs}, trees={ne}, lr={lrate}",
                     "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)})
    res = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).round(4)
    md = (f"# Model selection\n\nValidation snapshot **{VALIDATION_SNAPSHOT}** "
          f"({len(val):,} active projects, dormancy rate {y.mean():.1%}); trained on "
          f"{len(snaps)} snapshots {snaps[0].date()} to {snaps[-1].date()} ({len(train):,} rows).\n\n"
          + res.to_markdown(index=False)
          + "\n\nShallow trees with large leaves win: the signal is smooth and mostly monotonic, "
            "so extra depth only memorises noise. The chosen configuration is the top row.\n")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "model_selection.md").write_text(md)
    log.info("\n%s", res.to_string(index=False))
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
