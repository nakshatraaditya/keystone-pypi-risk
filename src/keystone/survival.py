"""Stage 7 - Survival analysis of project activity.

Treats "going dormant" as the event of interest and estimates how long Python
projects keep shipping, with a from-scratch Kaplan-Meier estimator (Greenwood
confidence intervals) and a two-group log-rank test.

Event definition: a project is *dormant* if its last release is more than
``horizon_months`` before the data cut-off; its lifetime is first->last
release. Projects that are still releasing are right-censored at the cut-off.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .config import PROCESSED, SETTINGS
from .warehouse import connect

log = logging.getLogger(__name__)


@dataclass
class KMResult:
    timeline: np.ndarray      # event times (years)
    survival: np.ndarray      # S(t)
    lower: np.ndarray         # 95% CI (log-log Greenwood)
    upper: np.ndarray
    n: int
    events: int

    def median(self) -> float:
        below = np.flatnonzero(self.survival <= 0.5)
        return float(self.timeline[below[0]]) if len(below) else float("nan")

    def at(self, t: float) -> float:
        idx = np.searchsorted(self.timeline, t, side="right") - 1
        return 1.0 if idx < 0 else float(self.survival[idx])


def kaplan_meier(durations: np.ndarray, events: np.ndarray) -> KMResult:
    durations = np.asarray(durations, float)
    events = np.asarray(events, bool)
    times = np.unique(durations[events])
    s, var_sum = 1.0, 0.0
    surv, lo, hi = [], [], []
    for t in times:
        at_risk = (durations >= t).sum()
        d = ((durations == t) & events).sum()
        s *= 1 - d / at_risk
        if at_risk > d:
            var_sum += d / (at_risk * (at_risk - d))
        surv.append(s)
        # log(-log) transformed CI keeps bounds inside (0, 1)
        if 0 < s < 1:
            se = np.sqrt(var_sum) / abs(np.log(s))
            lo.append(s ** np.exp(1.96 * se))
            hi.append(s ** np.exp(-1.96 * se))
        else:
            lo.append(s)
            hi.append(s)
    return KMResult(times, np.array(surv), np.array(lo), np.array(hi),
                    len(durations), int(events.sum()))


def logrank_test(d1, e1, d2, e2) -> dict:
    """Two-sample log-rank test (Mantel-Haenszel)."""
    d = np.concatenate([d1, d2])
    e = np.concatenate([e1, e2]).astype(bool)
    g = np.concatenate([np.zeros(len(d1)), np.ones(len(d2))])
    obs_minus_exp, var = 0.0, 0.0
    for t in np.unique(d[e]):
        at_risk = d >= t
        n, n1 = at_risk.sum(), (at_risk & (g == 0)).sum()
        died = (d == t) & e
        dt, d1t = died.sum(), (died & (g == 0)).sum()
        obs_minus_exp += d1t - dt * n1 / n
        if n > 1:
            var += dt * (n1 / n) * (1 - n1 / n) * (n - dt) / (n - 1)
    chi2 = obs_minus_exp ** 2 / var
    return {"chi2": float(chi2), "p_value": float(stats.chi2.sf(chi2, 1))}


def lifetimes() -> pd.DataFrame:
    with connect(read_only=True) as con:
        df = con.execute("""
            SELECT a.package, a.first_release, a.last_release, a.days_since_release,
                   a.has_compiled_code, a.n_owners + a.n_maintainers AS team_size,
                   a.organization IS NOT NULL AS has_org, a.download_rank,
                   c.transitive_dependents
            FROM mart_package_activity a
            LEFT JOIN read_parquet(?) c USING (package)
            WHERE a.first_release IS NOT NULL
        """, [str(PROCESSED / "criticality.parquet")]).df()
    horizon_days = SETTINGS.horizon_months * 30.44
    df["event"] = df["days_since_release"] > horizon_days
    end = np.where(df["event"], df["last_release"], pd.Timestamp(SETTINGS.data_cutoff))
    df["duration_years"] = (pd.to_datetime(end, utc=True) - pd.to_datetime(df["first_release"], utc=True)
                            ).dt.days / 365.25
    df = df[df["duration_years"] > 0].copy()
    df["cohort"] = pd.cut(pd.to_datetime(df["first_release"]).dt.year,
                          [0, 2012, 2016, 2020, 2100],
                          labels=["≤2012", "2013-16", "2017-20", "2021+"]).astype(str)
    df["team"] = np.where((df["team_size"] <= 1) & ~df["has_org"], "Solo maintainer",
                          "Team or organisation")
    df["build"] = np.where(df["has_compiled_code"], "Compiled extension", "Pure Python")
    df["depended_on"] = np.where(df["transitive_dependents"].fillna(0) >= 10,  # noqa: E501
                                 "≥10 dependents", "<10 dependents")
    return df


def run() -> dict:
    df = lifetimes()
    out = {"overall": kaplan_meier(df.duration_years, df.event)}
    tests = {}
    for col in ("team", "build", "depended_on"):
        groups = sorted(df[col].unique())
        a, b = (df[df[col] == g] for g in groups)
        for g in groups:
            sub = df[df[col] == g]
            out[f"{col}:{g}"] = kaplan_meier(sub.duration_years, sub.event)
        tests[col] = logrank_test(a.duration_years, a.event, b.duration_years, b.event)
    summary = []
    for k, km in out.items():
        summary.append({"segment": k, "n": km.n, "events": km.events,
                        "median_years": round(km.median(), 2),
                        "S(5y)": round(km.at(5), 3), "S(10y)": round(km.at(10), 3)})
    pd.DataFrame(summary).to_csv(PROCESSED / "survival_summary.csv", index=False)
    log.info("\n%s", pd.DataFrame(summary).to_string(index=False))
    log.info("log-rank: %s", tests)
    return {"curves": out, "tests": tests, "summary": summary, "frame": df}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
