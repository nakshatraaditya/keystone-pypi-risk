"""Stage 9 - Static figures for the README and report (PNG, light theme)."""
from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from . import survival  # noqa: E402
from .config import FIGURES, PROCESSED, REPORTS  # noqa: E402
from .score import FEATURE_LABELS  # noqa: E402

log = logging.getLogger(__name__)

# Validated categorical slots (light mode) + chart chrome.
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CRITICAL, SERIOUS, WARNING, GOOD = "#dc3c3d", "#f18a59", "#fbb315", "#0aac23"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 9.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "lines.linewidth": 2,
})


def _save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, facecolor="white")
    plt.close(fig)
    log.info("wrote %s", name)


def backtest_figures() -> None:
    preds = pd.read_parquet(PROCESSED / "backtest_predictions.parquet")
    last = preds[preds["snapshot"] == preds["snapshot"].max()]
    metrics = json.loads((REPORTS / "backtest_metrics.json").read_text())
    m = metrics[str(pd.Timestamp(last["snapshot"].iloc[0]).date())]
    y = last["y"].to_numpy()
    series = [("LightGBM (calibrated)", "p_lgb", S1, m["lightgbm_calibrated"]),
              ("Logistic regression", "p_logistic", S2, m["logistic_regression"]),
              ("Recency rule", "p_rule", S3, m["recency_rule"])]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
    for label, col, c, mm in series:
        fpr, tpr, _ = roc_curve(y, last[col])
        ax.plot(fpr, tpr, color=c, label=f"{label}  AUC {mm['roc_auc']:.3f}")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC, out-of-time test (Dec 2024)")
    ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[1]
    for label, col, c, _ in series:
        order = np.argsort(-last[col].to_numpy())
        gains = np.cumsum(y[order]) / y.sum()
        ax.plot(np.arange(1, len(y) + 1) / len(y), gains, color=c, label=label)
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
    ax.axvline(0.1, color=INK2, lw=0.8, ls=":")
    ax.text(0.115, 0.05, f"top 10% captures\n{m['lightgbm_calibrated']['recall_top10']:.0%} of dormancies",
            color=INK, fontsize=8.5)
    ax.set(xlabel="Share of projects flagged (ranked by risk)", ylabel="Share of dormancies caught",
           title="Cumulative gains")

    ax = axes[2]
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--", label="Perfect calibration")
    for label, col, c, _ in series[:2]:
        frac, mean = calibration_curve(y, last[col], n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", ms=4, color=c, label=label)
    ax.set(xlabel="Predicted P(dormant in 18 months)", ylabel="Observed rate",
           title="Reliability", xlim=(0, 0.75), ylim=(0, 0.75))
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    _save(fig, "01_backtest.png")


def shap_figure() -> None:
    sv = pd.read_parquet(PROCESSED / "shap_values.parquet")
    imp = sv.abs().mean().sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.barh([FEATURE_LABELS[f] for f in imp.index], imp.values, color=S1, height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Mean |SHAP value| (log-odds)",
           title="What drives predicted dormancy (12 strongest features)")
    _save(fig, "02_shap_importance.png")


def survival_figure() -> None:
    res = survival.run()
    curves, tests = res["curves"], res["tests"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    panels = [("team", ["Team or organisation", "Solo maintainer"], "Maintainer team size"),
              ("build", ["Compiled extension", "Pure Python"], "Build type"),
              ("depended_on", ["≥10 dependents", "<10 dependents"], "Depended on by others")]
    for ax, (col, groups, title) in zip(axes, panels):
        for g, c in zip(groups, [S1, S2]):
            km = curves[f"{col}:{g}"]
            ax.step(km.timeline, km.survival, where="post", color=c,
                    label=f"{g} (n={km.n:,})")
            ax.fill_between(km.timeline, km.lower, km.upper, step="post", color=c, alpha=0.12, lw=0)
        p = tests[col]["p_value"]
        ax.set(title=title, xlabel="Years since first release", xlim=(0, 20), ylim=(0.3, 1.0))
        ax.text(0.5, 0.33, f"log-rank p = {p:.1e}", color=INK2, fontsize=8.5)
        ax.legend(loc="upper right", fontsize=8.5)
    axes[0].set_ylabel("Share of projects still releasing")
    fig.suptitle("Kaplan-Meier: how long do popular Python projects keep shipping?",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "03_survival.png")


def risk_matrix_figure() -> None:
    df = pd.read_parquet(PROCESSED / "keystone_scores.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), sharey=True)
    for ax, lens, title in zip(
            axes, ["Early warning", "Legacy exposure"],
            ["Early warning: active projects (model likelihood)",
             "Legacy exposure: already-quiet projects (empirical likelihood)"]):
        sub = df[df["lens"] == lens]
        ax.scatter(sub["impact"], sub["likelihood"], s=9, color=S1, alpha=0.3, lw=0,
                   label=f"{lens} project (n={len(sub):,})")
        top = sub.nlargest(8, "kfi").sort_values("likelihood", ascending=False)
        ax.scatter(top["impact"], top["likelihood"], s=36, color=CRITICAL, edgecolor="white",
                   lw=1.5, zorder=3, label="Top-8 by KFI")
        # Number the points and list names in the empty upper-left corner:
        # avoids label collisions in the dense high-risk cluster.
        top = top.sort_values("kfi", ascending=False)
        lines = []
        for i, r in enumerate(top.itertuples(), 1):
            ax.annotate(str(i), (r.impact, r.likelihood), xytext=(5, 4), textcoords="offset points",
                        fontsize=8, color=INK, fontweight="bold")
            lines.append(f"{i}. {r.display_name} (KFI {r.kfi:.0f})")
        ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=8,
                color=INK, linespacing=1.5,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRID))
        for k in (10, 25, 50):
            xs = np.linspace(k / 100, 1, 200)
            ax.plot(xs, k / 100 / xs, color=INK2, lw=0.8, ls=":")
            ax.text(0.995, k / 100 + 0.012, f"KFI {k}", color=INK2, fontsize=8, ha="right")
        ax.set(xlim=(0, 1.0), ylim=(0, 1.0), title=title,
               xlabel="Impact (log downstream downloads, 1M/month = 0)")
        ax.legend(loc="lower left", fontsize=8.5)
    axes[0].set_ylabel("Likelihood: P(no release in next 18 months)")
    fig.tight_layout()
    _save(fig, "04_risk_matrix.png")


def persistence_figure() -> None:
    t = pd.read_csv(PROCESSED / "dormancy_persistence.csv")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(t["bucket"], t["p_stays_silent"], color=S1, width=0.6)
    for x, v in enumerate(t["p_stays_silent"]):
        ax.text(x, v + 0.015, f"{v:.0%}", ha="center", color=INK, fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.set(ylim=(0, 1), ylabel="P(still silent 18 months later)", xlabel="Already silent for",
           title="Silence is sticky: the longer a project is quiet, the less it comes back")
    _save(fig, "05_dormancy_persistence.png")


def run() -> None:
    backtest_figures()
    shap_figure()
    survival_figure()
    risk_matrix_figure()
    persistence_figure()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
