"""
causal/dag_utils.py — DAG manipulation utilities.

Helpers for working with causal DAGs: adjacency matrix conversion,
cycle detection, path analysis, and visualization.
"""

import numpy as np
import pandas as pd
import networkx as nx
from typing import Union


def dag_to_adjacency_matrix(
    dag: nx.DiGraph,
    node_order: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Convert a DiGraph to an adjacency matrix.

    Args:
        dag: directed graph
        node_order: fixed node ordering (defaults to sorted nodes)

    Returns:
        (adjacency_matrix, node_names) — matrix[i,j]=1 means edge i→j
    """
    if node_order is None:
        node_order = sorted(dag.nodes())

    n = len(node_order)
    adj = np.zeros((n, n))
    node_idx = {name: i for i, name in enumerate(node_order)}

    for u, v in dag.edges():
        if u in node_idx and v in node_idx:
            adj[node_idx[u], node_idx[v]] = 1

    return adj, node_order


def adjacency_matrix_to_dag(
    adj: np.ndarray,
    node_names: list[str],
    threshold: float = 0.5,
) -> nx.DiGraph:
    """Convert an adjacency matrix to a DiGraph."""
    G = nx.DiGraph()
    G.add_nodes_from(node_names)

    n = len(node_names)
    for i in range(n):
        for j in range(n):
            if adj[i, j] > threshold:
                G.add_edge(node_names[i], node_names[j], weight=float(adj[i, j]))

    return G


def is_dag(G: nx.DiGraph) -> bool:
    """Check if a directed graph is a DAG (no directed cycles)."""
    return nx.is_directed_acyclic_graph(G)


def remove_cycles(G: nx.DiGraph) -> nx.DiGraph:
    """
    Remove cycles from a directed graph by removing weakest-weight edges.

    Uses a greedy approach: repeatedly remove the lowest-weight edge in a cycle.
    """
    result = G.copy()
    max_iter = len(result.edges()) + 1

    for _ in range(max_iter):
        try:
            cycle = nx.find_cycle(result, orientation="original")
        except nx.NetworkXNoCycle:
            break

        # Find and remove the weakest edge in the cycle
        min_weight = float("inf")
        min_edge = None
        for u, v, *_ in cycle:
            w = result[u][v].get("weight", 1.0)
            if abs(w) < min_weight:
                min_weight = abs(w)
                min_edge = (u, v)

        if min_edge:
            result.remove_edge(*min_edge)

    return result


def get_ancestors(dag: nx.DiGraph, node: str) -> set:
    """Get all ancestors of a node in the DAG."""
    return nx.ancestors(dag, node)


def get_descendants(dag: nx.DiGraph, node: str) -> set:
    """Get all descendants of a node in the DAG."""
    return nx.descendants(dag, node)


def topological_sort(dag: nx.DiGraph) -> list[str]:
    """Return nodes in topological order (causes before effects)."""
    if not is_dag(dag):
        dag = remove_cycles(dag)
    return list(nx.topological_sort(dag))


def compute_markov_blanket(dag: nx.DiGraph, node: str) -> set:
    """
    Compute the Markov blanket of a node (parents, children, spouses).
    Nodes in the Markov blanket are sufficient for predicting the node given all other nodes.
    """
    parents = set(dag.predecessors(node))
    children = set(dag.successors(node))
    spouses = set()
    for child in children:
        spouses.update(dag.predecessors(child))
    spouses -= {node}

    return parents | children | spouses


def dag_summary(dag: nx.DiGraph) -> dict:
    """Return summary statistics about a DAG."""
    return {
        "n_nodes": dag.number_of_nodes(),
        "n_edges": dag.number_of_edges(),
        "is_dag": is_dag(dag),
        "density": nx.density(dag),
        "average_degree": (
            np.mean([d for _, d in dag.degree()]) if dag.number_of_nodes() > 0 else 0
        ),
        "max_in_degree": (
            max(dict(dag.in_degree()).values()) if dag.number_of_nodes() > 0 else 0
        ),
        "max_out_degree": (
            max(dict(dag.out_degree()).values()) if dag.number_of_nodes() > 0 else 0
        ),
        "n_connected_components": nx.number_weakly_connected_components(dag),
    }


def compute_edge_frequency_matrix(
    dags: list[nx.DiGraph],
    node_order: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Compute edge frequency matrix across a list of DAGs.

    Returns matrix where entry [i,j] = fraction of DAGs containing edge i→j.
    """
    if not dags:
        return np.array([[]]), []

    if node_order is None:
        all_nodes = set()
        for dag in dags:
            all_nodes.update(dag.nodes())
        node_order = sorted(all_nodes)

    n = len(node_order)
    counts = np.zeros((n, n))
    node_idx = {name: i for i, name in enumerate(node_order)}

    for dag in dags:
        for u, v in dag.edges():
            if u in node_idx and v in node_idx:
                counts[node_idx[u], node_idx[v]] += 1

    freq = counts / len(dags)
    return freq, node_order
