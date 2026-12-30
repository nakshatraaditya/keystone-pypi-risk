import pandas as pd
import pytest

from keystone import features as F
from keystone.config import SETTINGS


@pytest.fixture
def releases():
    rows = []
    # "steady": a release every 30 days for 3 years, still going.
    for i in range(37):
        rows.append(("steady", pd.Timestamp("2020-01-01") + pd.Timedelta(days=30 * i), False, 1, i))
    # "fading": 5 releases in 2020, nothing afterwards.
    for i in range(5):
        rows.append(("fading", pd.Timestamp("2020-01-01") + pd.Timedelta(days=60 * i), i == 0, 0, i))
    df = pd.DataFrame(rows, columns=["package", "release_time", "is_prerelease", "major", "minor"])
    df["is_calver"] = False
    df["n_files"] = 2
    df["n_platform_wheels"] = 0
    df["total_bytes"] = 10_000
    return df.sort_values(["package", "release_time"]).reset_index(drop=True)


def test_features_only_use_the_past(releases):
    t = pd.Timestamp("2021-01-01")
    X = F.features_at(releases, t).set_index("package")
    future = releases[releases["release_time"] > t]
    assert not future.empty  # there *is* future data that must be ignored
    expected = (releases[(releases.package == "steady") & (releases.release_time <= t)]).shape[0]
    assert X.loc["steady", "n_releases"] == expected


def test_recency_and_cadence(releases):
    t = pd.Timestamp("2021-01-01")
    X = F.features_at(releases, t).set_index("package")
    assert X.loc["steady", "median_gap_recent"] == pytest.approx(30.0)
    assert X.loc["steady", "days_since_last"] < 30
    last_fading = pd.Timestamp("2020-01-01") + pd.Timedelta(days=240)
    assert X.loc["fading", "days_since_last"] == pytest.approx((t - last_fading).days)
    assert X.loc["fading", "overdue_ratio"] == pytest.approx(126 / 60)
    assert X.loc["fading", "n_stable_releases"] == 4
    assert set(F.FEATURES) <= set(X.columns)


def test_label_looks_forward_exactly_one_horizon(releases):
    y = F.label_at(releases, pd.Timestamp("2021-01-01"))
    assert y["steady"] == 0 and y["fading"] == 1
    # Beyond the horizon nothing counts: steady stops at ~2022-12, so a
    # snapshot 1 day after its last release with an 18-month horizon is dormant.
    last = releases[releases.package == "steady"].release_time.max()
    assert F.label_at(releases, last)["steady"] == 1


def test_snapshot_grid_leaves_full_horizon():
    grid = F.snapshot_grid()
    assert grid == sorted(grid)
    horizon = pd.DateOffset(months=SETTINGS.horizon_months)
    assert grid[-1] + horizon <= F.cutoff()
    assert all(pd.Timestamp(t) in grid for t in SETTINGS.test_snapshots)
