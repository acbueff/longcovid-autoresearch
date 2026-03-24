"""
causal/evaluation.py — DAG quality metrics.

Evaluates causal DAGs using: BIC score, edge stability, pathway consistency,
structural hamming distance (when ground truth is available).
"""

import warnings
import numpy as np
import pandas as pd
import networkx as nx
from typing import Optional


def compute_bic_score(
    dag: nx.DiGraph,
    data: pd.DataFrame,
) -> float:
    """
    Compute BIC score for a linear Gaussian DAG given data.

    Lower BIC = better fit (penalized likelihood).

    Args:
        dag: causal DAG
        data: n_samples × n_features DataFrame

    Returns:
        BIC score (lower is better).
    """
    n, p = data.shape
    nodes = list(dag.nodes())
    bic_total = 0.0

    for node in nodes:
        if node not in data.columns:
            continue

        parents = list(dag.predecessors(node))
        y = data[node].values
        X = data[parents].values if parents else np.zeros((n, 0))

        if X.shape[1] == 0:
            # No parents — use mean as prediction
            residuals = y - y.mean()
        else:
            # Linear regression
            try:
                from numpy.linalg import lstsq
                X_aug = np.column_stack([np.ones(n), X])
                beta, _, _, _ = lstsq(X_aug, y, rcond=None)
                residuals = y - X_aug @ beta
            except Exception:
                residuals = y - y.mean()

        rss = float(np.sum(residuals ** 2))
        sigma2 = max(rss / n, 1e-10)
        log_lik = -0.5 * n * (np.log(2 * np.pi * sigma2) + 1.0)

        # BIC penalty: k * log(n) where k = number of parameters
        k = len(parents) + 2  # coefficients + intercept + variance
        bic_node = -2 * log_lik + k * np.log(n)
        bic_total += bic_node

    return bic_total


def compute_edge_stability(
    dags: list[nx.DiGraph],
    reference_dag: Optional[nx.DiGraph] = None,
) -> dict:
    """
    Compute edge stability statistics across a list of bootstrap DAGs.

    Args:
        dags: list of DAGs from bootstrap resampling
        reference_dag: optional reference DAG to compare against

    Returns:
        dict with stability scores.
    """
    if not dags:
        return {"mean_stability": 0.0, "std_stability": 0.0, "n_stable_edges": 0}

    # Collect all edges and their frequencies
    edge_counts: dict[tuple, int] = {}
    all_nodes = set()
    for dag in dags:
        all_nodes.update(dag.nodes())
        for u, v in dag.edges():
            edge_counts[(u, v)] = edge_counts.get((u, v), 0) + 1

    n_dags = len(dags)
    frequencies = np.array([count / n_dags for count in edge_counts.values()])

    # Stability = how often each edge appears consistently
    stable_threshold = 0.7
    n_stable = int(np.sum(frequencies >= stable_threshold))

    result = {
        "mean_edge_frequency": float(np.mean(frequencies)) if len(frequencies) > 0 else 0.0,
        "std_edge_frequency": float(np.std(frequencies)) if len(frequencies) > 0 else 0.0,
        "n_stable_edges": n_stable,
        "n_total_edge_candidates": len(frequencies),
        "stability_score": float(np.mean(frequencies >= stable_threshold)) if len(frequencies) > 0 else 0.0,
    }

    return result


def compute_pathway_consistency_score(
    dag: nx.DiGraph,
    pathway_constraints: list[tuple[str, str, str]] | None = None,
) -> float:
    """
    Score how well a DAG agrees with known biological pathway ordering.

    Args:
        dag: causal DAG to evaluate
        pathway_constraints: list of (source, target, direction)
                             direction: 'activates' (→) or 'inhibits' (⊣)

    Returns:
        Pathway consistency score in [0, 1] (higher = more consistent).
    """
    # Default constraints from complement-coagulation biology
    DEFAULT_CONSTRAINTS = [
        ("C3", "C5", "activates"),         # complement cascade direction
        ("C5", "VWF", "activates"),        # complement → vWF release
        ("F3", "F10", "activates"),         # TF → FX (coagulation)
        ("F2", "FGA", "activates"),         # thrombin → fibrin
        ("F8", "F2", "activates"),          # FVIII amplifies thrombin
        ("SERPINC1", "F2", "inhibits"),     # antithrombin III inhibits thrombin
        ("IL6", "VWF", "activates"),        # IL-6 → endothelial activation
        ("C5", "ICAM1", "activates"),       # complement → ICAM-1
    ]

    if pathway_constraints is None:
        pathway_constraints = DEFAULT_CONSTRAINTS

    satisfied = 0
    testable = 0

    for src, dst, direction in pathway_constraints:
        if src not in dag.nodes or dst not in dag.nodes:
            continue

        testable += 1
        has_forward = dag.has_edge(src, dst)
        has_backward = dag.has_edge(dst, src)

        if direction == "activates":
            if has_forward and not has_backward:
                satisfied += 1
        elif direction == "inhibits":
            # For inhibition, we still expect a directed edge (src → dst)
            # unless the DAG distinguishes sign from structure
            if has_forward:
                satisfied += 1

    if testable == 0:
        return 0.5  # Neutral if no constraints can be tested

    return satisfied / testable


def compute_shd(dag_est: nx.DiGraph, dag_true: nx.DiGraph) -> int:
    """
    Compute Structural Hamming Distance (SHD) between estimated and true DAGs.

    SHD counts: missing edges + extra edges + wrong orientations.

    Args:
        dag_est: estimated DAG
        dag_true: ground-truth DAG

    Returns:
        SHD (lower is better, 0 = perfect).
    """
    nodes = set(dag_est.nodes()) | set(dag_true.nodes())
    shd = 0

    for u in nodes:
        for v in nodes:
            if u >= v:  # undirected comparison
                continue

            est_uv = dag_est.has_edge(u, v)
            est_vu = dag_est.has_edge(v, u)
            true_uv = dag_true.has_edge(u, v)
            true_vu = dag_true.has_edge(v, u)

            if (est_uv or est_vu) and not (true_uv or true_vu):
                shd += 1  # extra edge
            elif not (est_uv or est_vu) and (true_uv or true_vu):
                shd += 1  # missing edge
            elif (est_uv != true_uv) or (est_vu != true_vu):
                shd += 1  # wrong orientation

    return shd


def compute_composite_causal_score(
    dag: nx.DiGraph,
    data: pd.DataFrame,
    dags_bootstrap: list[nx.DiGraph] | None = None,
) -> dict:
    """
    Compute the composite causal quality score used in the autoresearch loop.

    composite = -BIC_normalized + 0.3 * stability + 0.2 * pathway_consistency

    Returns:
        dict with all score components and composite.
    """
    # BIC (normalize by n_nodes)
    try:
        bic = compute_bic_score(dag, data)
        n_nodes = max(dag.number_of_nodes(), 1)
        bic_normalized = bic / (len(data) * n_nodes)
    except Exception:
        bic_normalized = 100.0

    # Stability
    stability = 0.5  # default if no bootstrap
    if dags_bootstrap:
        stab_dict = compute_edge_stability(dags_bootstrap)
        stability = stab_dict.get("stability_score", 0.5)

    # Pathway consistency
    pathway = compute_pathway_consistency_score(dag)

    # Composite (higher = better, consistent with simulate.py convention)
    composite = -bic_normalized + 0.3 * stability + 0.2 * pathway

    return {
        "bic": bic_normalized,
        "stability": stability,
        "pathway_consistency": pathway,
        "composite_causal_score": composite,
    }
