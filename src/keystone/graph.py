"""Stage 6 - Dependency graph & criticality.

Builds the runtime dependency graph of the universe (edge: dependent ->
dependency) and measures how much of the ecosystem sits *on top of* each
project:

* direct_dependents      - projects that declare it directly
* transitive_dependents  - projects that pull it in at any depth
* downstream_downloads   - monthly downloads of those transitive dependents
                           (the "blast radius" if this project broke)
* pagerank               - importance flowing from dependents to dependencies
"""
from __future__ import annotations

import logging

import networkx as nx
import numpy as np
import pandas as pd

from .config import PROCESSED
from .warehouse import connect

log = logging.getLogger(__name__)

IMPACT_FLOOR_LOG10 = 6.0  # 1M downstream downloads / month


def build_graph() -> nx.DiGraph:
    with connect(read_only=True) as con:
        nodes = con.execute("SELECT package, downloads_30d FROM stg_packages").df()
        edges = con.execute("SELECT dependent, dependency FROM int_runtime_edges").df()
    g = nx.DiGraph()
    g.add_nodes_from((r.package, {"downloads": int(r.downloads_30d)}) for r in nodes.itertuples())
    g.add_edges_from(edges.itertuples(index=False, name=None))
    return g


def criticality(g: nx.DiGraph) -> pd.DataFrame:
    downloads = nx.get_node_attributes(g, "downloads")
    # Reverse graph: edges point from a dependency to the things that need it,
    # so descendants in `rev` == everything that transitively depends on a node.
    rev = g.reverse(copy=False)
    pr = nx.pagerank(g, alpha=0.85)
    rows = []
    for node in g.nodes:
        up = nx.descendants(rev, node)
        rows.append({
            "package": node,
            "direct_dependencies": g.out_degree(node),
            "direct_dependents": g.in_degree(node),
            "transitive_dependents": len(up),
            "downstream_downloads": int(sum(downloads.get(u, 0) for u in up)),
            "pagerank": pr[node],
        })
    df = pd.DataFrame(rows)
    # Impact score in [0, 1]: orders of magnitude of downstream monthly
    # downloads above a 1M/month floor, scaled so the biggest keystone == 1.
    # A log scale (not a percentile) keeps the gap between "3 dependents" and
    # "a third of PyPI" visible. Own downloads only break ties at zero.
    floor = IMPACT_FLOOR_LOG10
    top = np.log10(df["downstream_downloads"].max())
    reach = np.log10(df["downstream_downloads"].clip(lower=1))
    own = np.log1p(df["package"].map(downloads))
    df["impact"] = ((reach - floor) / (top - floor)).clip(0, 1) + 1e-4 * own / own.max()
    df["impact"] = df["impact"].clip(0, 1)
    return df


def graph_summary(g: nx.DiGraph) -> dict:
    wcc = max(nx.weakly_connected_components(g), key=len)
    return {
        "nodes": g.number_of_nodes(),
        "edges": g.number_of_edges(),
        "isolated": sum(1 for n in g if g.degree(n) == 0),
        "largest_weak_component": len(wcc),
        "cycles_present": not nx.is_directed_acyclic_graph(g),
        "density": nx.density(g),
    }


def run() -> pd.DataFrame:
    g = build_graph()
    log.info("graph: %s", graph_summary(g))
    df = criticality(g)
    df.to_parquet(PROCESSED / "criticality.parquet", index=False)
    nx.write_graphml(g, PROCESSED / "dependency_graph.graphml")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(run().sort_values("downstream_downloads", ascending=False).head(20).to_string())
