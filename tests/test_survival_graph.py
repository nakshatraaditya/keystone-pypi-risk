import networkx as nx
import numpy as np
import pytest

from keystone import graph as G
from keystone.survival import kaplan_meier, logrank_test


def test_kaplan_meier_textbook_example():
    # durations with censoring: events at 1, 2, 4; censored at 3 and 5
    d = np.array([1, 2, 3, 4, 5])
    e = np.array([1, 1, 0, 1, 0])
    km = kaplan_meier(d, e)
    # S(1)=4/5, S(2)=4/5*3/4=0.6, S(4)=0.6*1/2=0.3
    assert km.timeline.tolist() == [1, 2, 4]
    assert km.survival == pytest.approx([0.8, 0.6, 0.3])
    assert km.at(0.5) == 1.0 and km.at(3) == pytest.approx(0.6)
    assert km.median() == 4
    assert np.all(km.lower <= km.survival) and np.all(km.survival <= km.upper)


def test_logrank_identical_vs_different_groups():
    rng = np.random.default_rng(0)
    a = rng.exponential(5, 400)
    same = logrank_test(a, np.ones(400), a.copy(), np.ones(400))
    assert same["p_value"] > 0.99
    b = rng.exponential(10, 400)
    diff = logrank_test(a, np.ones(400), b, np.ones(400))
    assert diff["p_value"] < 1e-4


def test_criticality_counts_transitive_dependents():
    g = nx.DiGraph()
    for n, dl in {"app": 1_000_000, "lib": 5_000_000, "core": 9_000_000, "leaf": 2_000_000}.items():
        g.add_node(n, downloads=dl)
    g.add_edges_from([("app", "lib"), ("lib", "core"), ("leaf", "core")])  # dependent -> dependency
    df = G.criticality(g).set_index("package")
    assert df.loc["core", "direct_dependents"] == 2
    assert df.loc["core", "transitive_dependents"] == 3
    assert df.loc["core", "downstream_downloads"] == 8_000_000
    assert df.loc["app", "transitive_dependents"] == 0
    assert df["impact"].idxmax() == "core"
    assert df["impact"].between(0, 1).all()
