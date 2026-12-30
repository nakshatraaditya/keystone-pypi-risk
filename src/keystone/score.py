"""Stage 8 - Live scoring & the Keystone Fragility Index (KFI).

    KFI = 100 x Likelihood x Impact

* Likelihood - P(no release in the next 18 months).
    - active projects (released in the last 12 months): calibrated LightGBM
    - already-quiet projects: empirical probability that a project that has
      been silent this long *stays* silent, measured over all historical
      snapshots (they are outside the model's training population)
* Impact - percentile of the project's downstream blast radius
  (monthly downloads of everything that transitively depends on it).

Each project also gets transparent risk *flags* that the KFI does not price
in but an engineer would want to see: solo maintainer, known vulnerabilities
in the latest release, and compiled code with no wheels for recent CPython.
"""
from __future__ import annotations

import logging
import pickle
import sys

import numpy as np
import pandas as pd
import shap

from .config import PROCESSED, SETTINGS
from .features import FEATURES, label_at, load_releases, snapshot_grid
from .warehouse import connect

log = logging.getLogger(__name__)

FEATURE_LABELS = {
    "age_days": "project age",
    "n_releases": "total releases",
    "n_stable_releases": "stable releases",
    "rel_last_90d": "releases in last 90 days",
    "rel_last_180d": "releases in last 6 months",
    "rel_last_365d": "releases in last 12 months",
    "rel_365_730d": "releases 12-24 months ago",
    "days_since_last": "days since last release",
    "days_since_last_stable": "days since last stable release",
    "median_gap_recent": "typical gap between releases",
    "mean_gap_recent": "average gap between releases",
    "cv_gap_recent": "irregularity of release rhythm",
    "max_gap_ever": "longest silence ever",
    "overdue_ratio": "how overdue the next release is",
    "trend_ratio": "release-rate trend (12m vs prior 12m)",
    "share_releases_last_year": "share of all releases in last year",
    "current_major": "major version",
    "is_zero_major": "still on 0.x",
    "is_calver": "calendar versioning",
    "n_major_bumps": "number of major versions",
    "days_since_major_bump": "time since last major version",
    "days_since_minor_bump": "time since last minor version",
    "prerelease_share_2y": "share of pre-releases (2y)",
    "platform_wheels_latest": "binary wheels in latest release",
    "ever_compiled": "has compiled code",
    "files_latest": "files in latest release",
    "log_bytes_latest": "size of latest release",
    "size_growth_2y": "size growth over 2 years",
}

# Back-ports of standard-library modules: silence is expected (the code is
# "finished") and the right fix is usually to delete the dependency.
_EXTRA_BACKPORTS = {"enum34", "funcsigs", "subprocess32", "pathlib2", "futures", "monotonic",
                    "scandir", "singledispatch", "ordereddict", "configparser", "mock",
                    "importlib", "contextlib2", "aiocontextvars", "typing", "dataclasses",
                    "contextvars", "pathlib", "asyncio", "argparse", "win-unicode-console"}


# Share a name with a standard-library module but are unrelated projects.
_NOT_BACKPORTS = {"datetime"}  # Zope's DateTime


def is_stdlib_backport(pkg: str) -> bool:
    if pkg in _NOT_BACKPORTS:
        return False
    return (pkg.startswith("backports") or pkg in _EXTRA_BACKPORTS
            or pkg.replace("-", "_") in sys.stdlib_module_names)


QUIET_BUCKETS = [365, 547, 730, 1095, 1460, 2190, np.inf]
QUIET_LABELS = ["12-18 months", "18-24 months", "2-3 years", "3-4 years", "4-6 years", "6+ years"]


def dormancy_persistence(releases: pd.DataFrame) -> pd.DataFrame:
    """P(still silent after another 18 months | silent for X already)."""
    rows = []
    per_pkg = {p: g["release_time"].to_numpy() for p, g in releases.groupby("package")}
    for t in snapshot_grid():
        y = label_at(releases, t)
        t64 = t.to_datetime64()
        for p, times in per_pkg.items():
            i = np.searchsorted(times, t64, side="right")
            if i == 0:
                continue
            silent = (t64 - times[i - 1]) / np.timedelta64(1, "D")
            if silent > 365:
                rows.append((t, p, silent, y[p]))
    df = pd.DataFrame(rows, columns=["snapshot", "package", "silent_days", "stays_silent"])
    df["bucket"] = pd.cut(df["silent_days"], QUIET_BUCKETS, labels=QUIET_LABELS, right=False)
    table = (df.groupby("bucket", observed=True)["stays_silent"]
               .agg(p_stays_silent="mean", n="size").reset_index())
    return table


def _explain(model, X: pd.DataFrame, k: int = 3) -> tuple[pd.DataFrame, np.ndarray]:
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X[FEATURES])
    sv = sv[1] if isinstance(sv, list) else sv
    names = np.array(FEATURES)
    up, down = [], []
    for row in sv:
        order = np.argsort(-row)
        up.append("; ".join(FEATURE_LABELS[n] for n, v in zip(names[order[:k]], row[order[:k]]) if v > 0))
        order = np.argsort(row)
        down.append("; ".join(FEATURE_LABELS[n] for n, v in zip(names[order[:k]], row[order[:k]]) if v < 0))
    return pd.DataFrame({"risk_drivers": up, "protective_factors": down}, index=X.index), sv


def latest_cpython_minor(min_packages: int = 100) -> int:
    """Newest CPython 3.x minor that >= min_packages projects ship wheels for."""
    with connect(read_only=True) as con:
        return int(con.execute("""
            SELECT MAX(m) FROM (
              SELECT max_cp_minor AS m FROM int_releases
              WHERE max_cp_minor IS NOT NULL GROUP BY 1
              HAVING COUNT(DISTINCT package) >= ?)
        """, [min_packages]).fetchone()[0])


def run() -> pd.DataFrame:
    releases = load_releases()
    feats = pd.read_parquet(PROCESSED / "scoring_frame.parquet")
    with open(PROCESSED / "dormancy_model.pkl", "rb") as fh:
        fitted = pickle.load(fh)

    active = (feats["days_since_last"] <= SETTINGS.active_window_months * 30.44)
    feats["segment"] = np.where(active, "Active", "Quiet")
    feats.loc[active & (feats["age_days"] < 180), "segment"] = "New (<6 months)"

    # Likelihood for active projects: the model (+ SHAP explanations).
    act = feats[active].copy()
    act["p_dormant"] = fitted.predict(act)
    expl, sv = _explain(fitted.model, act)
    act = act.join(expl)
    pd.DataFrame(sv, columns=FEATURES, index=act["package"]).to_parquet(PROCESSED / "shap_values.parquet")

    # Likelihood for quiet projects: empirical persistence of silence.
    persist = dormancy_persistence(releases)
    persist.to_csv(PROCESSED / "dormancy_persistence.csv", index=False)
    quiet = feats[~active].copy()
    quiet["bucket"] = pd.cut(quiet["days_since_last"], QUIET_BUCKETS, labels=QUIET_LABELS, right=False)
    quiet["p_dormant"] = quiet["bucket"].map(persist.set_index("bucket")["p_stays_silent"]).astype(float)
    quiet["risk_drivers"] = "silent for " + quiet["bucket"].astype(str)
    quiet["protective_factors"] = ""
    scored = pd.concat([act, quiet.drop(columns="bucket")], ignore_index=True)

    crit = pd.read_parquet(PROCESSED / "criticality.parquet")
    with connect(read_only=True) as con:
        meta = con.execute("""
            SELECT a.package, a.display_name, a.download_rank, a.downloads_30d, a.summary,
                   a.latest_version, a.last_release, a.n_owners, a.n_maintainers,
                   a.organization, a.n_vulns_latest, a.repo_url, a.dev_status,
                   a.activity_band, a.requires_python,
                   r.n_platform_wheels AS latest_platform_wheels,
                   r.max_cp_minor AS latest_max_cp_minor, r.has_abi3 AS latest_has_abi3
            FROM mart_package_activity a
            LEFT JOIN (SELECT * FROM int_releases
                       QUALIFY ROW_NUMBER() OVER (PARTITION BY package ORDER BY release_time DESC) = 1) r
              USING (package)
        """).df()
    out = scored[["package", "segment", "p_dormant", "risk_drivers", "protective_factors",
                  "days_since_last", "rel_last_365d", "median_gap_recent", "age_days"]] \
        .merge(meta, on="package").merge(crit, on="package")

    newest = latest_cpython_minor()
    out["team_size"] = out["n_owners"] + out["n_maintainers"]
    # Organisation-owned projects list no individual roles; don't call them solo.
    out["flag_solo_maintainer"] = (out["team_size"] <= 1) & out["organization"].isna()
    out["flag_known_vulns"] = out["n_vulns_latest"] > 0
    # Compiled, version-specific CPython wheels whose newest build is more than
    # one CPython release behind (abi3 / py3-none-<platform> wheels are exempt).
    out["flag_cpython_lag"] = (out["latest_max_cp_minor"].notna()
                               & ~out["latest_has_abi3"].fillna(False).astype(bool)
                               & (out["latest_max_cp_minor"] < newest - 1))
    out["flag_stdlib_backport"] = out["package"].map(is_stdlib_backport)
    out["n_flags"] = out[["flag_solo_maintainer", "flag_known_vulns", "flag_cpython_lag"]].sum(axis=1)
    out["lens"] = np.where(out["segment"] == "Quiet", "Legacy exposure", "Early warning")

    out["likelihood"] = out["p_dormant"]
    out["kfi"] = (100 * out["likelihood"] * out["impact"]).round(1)
    out["tier"] = pd.cut(out["kfi"], [-1, 10, 25, 50, 101],
                         labels=["Low", "Watch", "Elevated", "Critical"]).astype(str)
    out["newest_cpython"] = f"3.{newest}"
    out = out.sort_values("kfi", ascending=False).reset_index(drop=True)
    out["kfi_rank"] = np.arange(1, len(out) + 1)
    out.to_parquet(PROCESSED / "keystone_scores.parquet", index=False)
    log.info("tiers: %s", out["tier"].value_counts().to_dict())
    log.info("newest CPython with broad wheel support: 3.%d", newest)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = run()
    cols = ["display_name", "segment", "p_dormant", "impact", "kfi", "transitive_dependents",
            "team_size", "n_flags", "risk_drivers"]
    print(df[cols].head(30).to_string())
