import numpy as np
import pandas as pd

from keystone.model import PlattCalibrator, label_close, metrics, train_test_split_oot


def test_out_of_time_split_has_no_label_leakage():
    snaps = pd.date_range("2016-06-30", "2024-12-31", freq="6ME")
    df = pd.DataFrame({"snapshot": np.repeat(snaps, 3), "dormant_next": 0})
    t_test = pd.Timestamp("2023-12-31")
    train, test, used = train_test_split_oot(df, t_test)
    assert (test["snapshot"] == t_test).all()
    # Every training label window must have closed by the test date.
    assert all(label_close(s) <= t_test for s in used)
    assert train["snapshot"].max() < t_test


def test_metrics_on_perfect_and_random_scores():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.1).astype(int)
    perfect = metrics(y, y.astype(float))
    assert perfect["roc_auc"] == 1.0 and perfect["precision_top10"] > 0.9
    rand = metrics(y, rng.random(2000))
    assert 0.4 < rand["roc_auc"] < 0.6 and 0.5 < rand["lift_top10"] < 1.6


def test_platt_calibration_is_monotonic_and_bounded():
    rng = np.random.default_rng(1)
    raw = rng.random(5000)
    y = (rng.random(5000) < raw ** 2).astype(int)
    cal = PlattCalibrator().fit(raw, y)
    grid = np.linspace(0.01, 0.99, 50)
    out = cal.predict(grid)
    assert np.all(np.diff(out) > 0)
    assert out.min() >= 0 and out.max() <= 1
