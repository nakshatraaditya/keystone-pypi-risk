"""Stage 5 - Dormancy model.

Predicts P(no release in the next 18 months) for a currently-active project.

Evaluation is strictly *out-of-time*: for each test snapshot T_test the model
only sees snapshots whose 18-month label window closed on or before T_test,
exactly what would have been knowable on that date. Two baselines keep the
model honest: a one-feature recency rule and a regularised logistic
regression.
"""
from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import PROCESSED, REPORTS, SETTINGS
from .features import FEATURES

log = logging.getLogger(__name__)

# Selected on a *validation* snapshot (2022-06-30, trained on <= 2020-12-31)
# that precedes both test snapshots; reproduced by `python -m keystone.tuning` -> reports/model_selection.md.
# Shallow trees + large leaves won: the signal is smooth, deep trees overfit.
LGB_PARAMS = dict(
    objective="binary", learning_rate=0.03, n_estimators=300, num_leaves=7,
    min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
    reg_lambda=5.0, verbose=-1,
)


class PlattCalibrator:
    """Sigmoid calibration on the logit of the raw score.

    Strictly monotonic, so unlike isotonic regression it never creates ties
    and leaves the model's ranking (ROC-AUC) untouched.
    """

    def fit(self, raw: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        self.lr = LogisticRegression(alpha=1e-6).fit(self._logit(raw), y)
        return self

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def predict(self, raw: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(self._logit(raw))[:, 1]


@dataclass
class Fitted:
    model: lgb.LGBMClassifier
    calibrator: PlattCalibrator

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model.predict_proba(X[FEATURES])[:, 1]
        return self.calibrator.predict(raw)


# --------------------------------------------------------------------------- utils
def label_close(t: pd.Timestamp) -> pd.Timestamp:
    return t + pd.DateOffset(months=SETTINGS.horizon_months)


def train_test_split_oot(df: pd.DataFrame, t_test: pd.Timestamp):
    """Train on snapshots whose labels were fully observed by t_test."""
    snaps = df["snapshot"].drop_duplicates().sort_values()
    train_snaps = [s for s in snaps if label_close(s) <= t_test]
    return df[df["snapshot"].isin(train_snaps)], df[df["snapshot"] == t_test], train_snaps


def metrics(y: np.ndarray, p: np.ndarray, top_frac: float = 0.10) -> dict:
    k = max(1, int(len(p) * top_frac))
    top = np.argsort(-p)[:k]
    base = y.mean()
    prec_top = y[top].mean()
    return {
        "n": int(len(y)), "base_rate": round(float(base), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, np.clip(p, 0, 1))), 4),
        "precision_top10": round(float(prec_top), 4),
        "recall_top10": round(float(y[top].sum() / max(1, y.sum())), 4),
        "lift_top10": round(float(prec_top / base), 2),
    }


def bootstrap_auc_ci(y, p, n=500, seed=SETTINGS.random_state):
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)]


def logistic_baseline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(lambda X: np.sign(X) * np.log1p(np.abs(X))),
        StandardScaler(),
        LogisticRegression(alpha=2.0, max_iter=2000),  # alpha=2 == C=0.5
    )


def fit_lgb(train: pd.DataFrame) -> Fitted:
    """Fit LightGBM on all but the latest train snapshot, calibrate on the latest."""
    snaps = sorted(train["snapshot"].unique())
    fit_part = train[train["snapshot"] < snaps[-1]]
    cal_part = train[train["snapshot"] == snaps[-1]]
    model = lgb.LGBMClassifier(**LGB_PARAMS, random_state=SETTINGS.random_state)
    model.fit(fit_part[FEATURES], fit_part["dormant_next"])
    cal = PlattCalibrator().fit(model.predict_proba(cal_part[FEATURES])[:, 1],
                                cal_part["dormant_next"].to_numpy())
    return Fitted(model, cal)


# --------------------------------------------------------------------------- backtest
def backtest(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    results, preds = {}, []
    for t_str in SETTINGS.test_snapshots:
        t = pd.Timestamp(t_str)
        train, test, train_snaps = train_test_split_oot(df, t)
        y = test["dormant_next"].to_numpy()
        log.info("backtest @%s: train %d rows (%s..%s), test %d rows",
                 t.date(), len(train), train_snaps[0].date(), train_snaps[-1].date(), len(test))

        p_rule = test["days_since_last"].to_numpy()  # older = riskier
        lr = logistic_baseline().fit(train[FEATURES], train["dormant_next"])
        p_lr = lr.predict_proba(test[FEATURES])[:, 1]
        fitted = fit_lgb(train)
        p_lgb = fitted.predict(test)

        res = {
            "train_snapshots": [str(s.date()) for s in train_snaps],
            "recency_rule": metrics(y, (p_rule - p_rule.min()) / np.ptp(p_rule)),
            "logistic_regression": metrics(y, p_lr),
            "lightgbm_calibrated": metrics(y, p_lgb),
        }
        res["recency_rule"]["roc_auc_ci95"] = bootstrap_auc_ci(y, p_rule)
        res["logistic_regression"]["roc_auc_ci95"] = bootstrap_auc_ci(y, p_lr)
        res["lightgbm_calibrated"]["roc_auc_ci95"] = bootstrap_auc_ci(y, p_lgb)
        results[str(t.date())] = res
        preds.append(pd.DataFrame({
            "snapshot": t, "package": test["package"].to_numpy(), "y": y,
            "p_rule": p_rule, "p_logistic": p_lr, "p_lgb": p_lgb,
        }))
        for name in ("recency_rule", "logistic_regression", "lightgbm_calibrated"):
            m = res[name]
            log.info("  %-22s AUC %.3f  PR-AUC %.3f  Brier %.4f  lift@10%% %.2f",
                     name, m["roc_auc"], m["pr_auc"], m["brier"], m["lift_top10"])
    return results, pd.concat(preds, ignore_index=True)


def train_final(df: pd.DataFrame) -> Fitted:
    """Production model: every labelled snapshot (latest one used for calibration)."""
    return fit_lgb(df)


def run() -> dict:
    df = pd.read_parquet(PROCESSED / "training_frame.parquet")
    df["snapshot"] = pd.to_datetime(df["snapshot"])
    results, preds = backtest(df)
    preds.to_parquet(PROCESSED / "backtest_predictions.parquet", index=False)
    final = train_final(df)
    with open(PROCESSED / "dormancy_model.pkl", "wb") as fh:
        pickle.dump(final, fh)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "backtest_metrics.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # Run the imported module, not __main__, so the pickle stores keystone.model.Fitted
    # and the score stage can load it.
    from keystone.model import run as run_stage
    run_stage()
