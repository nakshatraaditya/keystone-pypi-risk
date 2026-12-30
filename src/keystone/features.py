"""Stage 4 - Point-in-time feature engineering.

For every snapshot date T on a 6-monthly grid we rebuild each project's
history *as it looked at T* (only releases uploaded on or before T) and
derive behavioural features from it. The label is whether the project ships
nothing at all in the following ``horizon_months``.

Only release-history features are used, because PyPI only exposes *current*
metadata (classifiers, dependencies, maintainers). Using those for a 2019
snapshot would leak the future into the past.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import SETTINGS
from .warehouse import connect

log = logging.getLogger(__name__)

FEATURES = [
    "age_days", "n_releases", "n_stable_releases",
    "rel_last_90d", "rel_last_180d", "rel_last_365d", "rel_365_730d",
    "days_since_last", "days_since_last_stable",
    "median_gap_recent", "mean_gap_recent", "cv_gap_recent", "max_gap_ever",
    "overdue_ratio", "trend_ratio", "share_releases_last_year",
    "current_major", "is_zero_major", "is_calver", "n_major_bumps",
    "days_since_major_bump", "days_since_minor_bump", "prerelease_share_2y",
    "platform_wheels_latest", "ever_compiled", "files_latest",
    "log_bytes_latest", "size_growth_2y",
]


def load_releases() -> pd.DataFrame:
    with connect(read_only=True) as con:
        df = con.execute(
            "SELECT package, release_time, is_prerelease, is_calver, major, minor, "
            "n_files, n_platform_wheels, total_bytes FROM int_releases"
        ).df()
    # Work in tz-naive UTC so numpy datetime arithmetic stays vectorised.
    df["release_time"] = pd.to_datetime(df["release_time"], utc=True).dt.tz_convert(None)
    return df.sort_values(["package", "release_time"]).reset_index(drop=True)


def cutoff() -> pd.Timestamp:
    return pd.Timestamp(SETTINGS.data_cutoff).tz_convert(None)


def snapshot_grid() -> list[pd.Timestamp]:
    start = pd.Timestamp(SETTINGS.first_snapshot)
    last_labelled = cutoff() - pd.DateOffset(months=SETTINGS.horizon_months)
    grid, t = [], start
    while t <= last_labelled:
        grid.append(t)
        t = (t + pd.DateOffset(months=SETTINGS.snapshot_step_months)) + pd.offsets.MonthEnd(0)
    return grid


def _gap_stats(times: np.ndarray, k: int = 10) -> tuple[float, float, float, float]:
    """Median/mean/CV of the last k inter-release gaps (days) and max gap ever."""
    if len(times) < 2:
        return (np.nan, np.nan, np.nan, np.nan)
    gaps = np.diff(times) / np.timedelta64(1, "D")
    recent = gaps[-k:]
    mean = recent.mean()
    cv = recent.std() / mean if mean > 0 else np.nan
    return (float(np.median(recent)), float(mean), float(cv), float(gaps.max()))


def features_at(releases: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """Feature matrix for every project with at least one release on/before t."""
    hist = releases[releases["release_time"] <= t]
    if hist.empty:
        return pd.DataFrame()
    day = np.timedelta64(1, "D")
    rows = []
    for pkg, g in hist.groupby("package", sort=False):
        times = g["release_time"].to_numpy()
        age = (t - g["release_time"].iloc[0]) / pd.Timedelta(days=1)
        age_of = t.to_datetime64() - times
        r90, r180, r365, r730 = (int((age_of <= np.timedelta64(d, "D")).sum())
                                 for d in (90, 180, 365, 730))
        stable = g[~g["is_prerelease"]]
        med, mean, cv, mx = _gap_stats(times)
        last = g.iloc[-1]
        days_last = (t.to_datetime64() - times[-1]) / day
        majors = stable["major"].dropna().to_numpy()
        bumps = np.flatnonzero(np.diff(majors) > 0) if len(majors) > 1 else np.array([], int)
        st_times = stable["release_time"].to_numpy()
        minors = stable[["major", "minor"]].dropna().to_numpy()
        minor_bumps = (np.flatnonzero((np.diff(minors, axis=0) != 0).any(axis=1))
                       if len(minors) > 1 else np.array([], int))
        recent2y = g[g["release_time"] > t - pd.Timedelta(days=730)]
        old_size = g[g["release_time"] <= t - pd.Timedelta(days=730)]["total_bytes"]
        rows.append({
            "package": pkg,
            "age_days": age,
            "n_releases": len(g),
            "n_stable_releases": len(stable),
            "rel_last_90d": r90, "rel_last_180d": r180, "rel_last_365d": r365,
            "rel_365_730d": r730 - r365,
            "days_since_last": days_last,
            "days_since_last_stable": ((t.to_datetime64() - st_times[-1]) / day
                                       if len(st_times) else age),
            "median_gap_recent": med, "mean_gap_recent": mean,
            "cv_gap_recent": cv, "max_gap_ever": mx,
            # Floor the typical gap at one day: same-day bursts would explode the ratio.
            "overdue_ratio": days_last / max(med, 1.0) if not np.isnan(med) else np.nan,
            "trend_ratio": (r365 + 1) / (r730 - r365 + 1),
            "share_releases_last_year": r365 / len(g),
            # Cap so calendar versions (2024.x) don't dominate the scale.
            "current_major": min(float(majors[-1]), 100.0) if len(majors) else np.nan,
            "is_zero_major": bool(len(majors) and majors[-1] == 0),
            "is_calver": bool(last["is_calver"]),
            "n_major_bumps": len(bumps),
            "days_since_major_bump": ((t.to_datetime64() - st_times[bumps[-1] + 1]) / day
                                      if len(bumps) else age),
            "days_since_minor_bump": ((t.to_datetime64() - st_times[minor_bumps[-1] + 1]) / day
                                      if len(minor_bumps) else age),
            "prerelease_share_2y": float(recent2y["is_prerelease"].mean()) if len(recent2y) else 0.0,
            "platform_wheels_latest": int(last["n_platform_wheels"]),
            "ever_compiled": bool((g["n_platform_wheels"] > 0).any()),
            "files_latest": int(last["n_files"]),
            "log_bytes_latest": float(np.log1p(last["total_bytes"])),
            "size_growth_2y": (float(np.log1p(last["total_bytes"]) - np.log1p(old_size.iloc[-1]))
                               if len(old_size) else np.nan),
        })
    out = pd.DataFrame(rows)
    out["snapshot"] = t
    return out


def label_at(releases: pd.DataFrame, t: pd.Timestamp) -> pd.Series:
    """1 if the project has *no* release in (t, t + horizon]."""
    end = t + pd.DateOffset(months=SETTINGS.horizon_months)
    future = releases[(releases["release_time"] > t) & (releases["release_time"] <= end)]
    shipped = set(future["package"].unique())
    return pd.Series({p: int(p not in shipped) for p in releases["package"].unique()},
                     name="dormant_next")


def build_training_frame(releases: pd.DataFrame | None = None) -> pd.DataFrame:
    """Stacked (snapshot x project) frame of active projects with labels."""
    releases = load_releases() if releases is None else releases
    frames = []
    for t in snapshot_grid():
        X = features_at(releases, t)
        active = (X["days_since_last"] <= SETTINGS.active_window_months * 30.44) & (X["age_days"] >= 180)
        X = X[active].copy()
        y = label_at(releases, t)
        X["dormant_next"] = X["package"].map(y).astype(int)
        frames.append(X)
        log.info("snapshot %s: %5d active projects, dormancy rate %.1f%%",
                 t.date(), len(X), 100 * X["dormant_next"].mean())
    return pd.concat(frames, ignore_index=True)


def build_scoring_frame(releases: pd.DataFrame | None = None) -> pd.DataFrame:
    """Features for *every* project as of the data cut-off (for live scoring)."""
    releases = load_releases() if releases is None else releases
    return features_at(releases, cutoff())
