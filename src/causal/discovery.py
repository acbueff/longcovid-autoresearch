"""
causal/discovery.py — Causal DAG learning from proteomics data.

Implements: PC algorithm, DAGMA, and bootstrap ensemble aggregation.
Uses the causal-learn and dagma packages.

Key references:
  - PC algorithm: Spirtes, Glymour, Scheines (2000)
  - DAGMA: Bello et al. NeurIPS 2022
  - PCnt hybrid: Zhu et al. Bioinformatics 2024
  - Bootstrap consensus: DAGBagM approach
"""

import warnings
import numpy as np
import pandas as pd
import networkx as nx
from typing import Optional

# Causal discovery libraries (optional — graceful degradation)
try:
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.cit import fisherz
    CAUSALLEARN_AVAILABLE = True
except ImportError:
    CAUSALLEARN_AVAILABLE = False
    warnings.warn("causal-learn not installed. PC algorithm unavailable. pip install causal-learn")

try:
    from dagma.linear import DagmaLinear
    from dagma.nonlinear import DagmaMLP
    DAGMA_AVAILABLE = True
except ImportError:
    DAGMA_AVAILABLE = False
    warnings.warn("dagma not installed. DAGMA unavailable. pip install dagma")


def run_pc_algorithm(
    data: pd.DataFrame,
    alpha: float = 0.05,
    indep_test: str = "fisherz",
    stable: bool = True,
) -> nx.DiGraph:
    """
    Run the PC (Peter-Clark) causal discovery algorithm.

    Args:
        data: n_samples × n_features DataFrame (continuous variables)
        alpha: significance level for conditional independence tests
        indep_test: independence test ('fisherz', 'chisq', 'gsq', 'kci')
        stable: use stable PC variant (recommended)

    Returns:
        networkx DiGraph with edges from cause to effect.
        Edge weight = 1.0 (PC does not estimate effect sizes).
    """
    if not CAUSALLEARN_AVAILABLE:
        warnings.warn("causal-learn not available. Returning empty DAG.")
        return nx.DiGraph()

    data_arr = data.values.astype(float)
    col_names = list(data.columns)

    try:
        cg = pc(data_arr, alpha=alpha, indep_test=indep_test, stable=stable, show_progress=False)

        G = nx.DiGraph()
        G.add_nodes_from(col_names)

        # Extract directed edges from the CausalGraph
        adj_matrix = cg.G.graph  # shape: (n, n), -1=tail, 1=arrowhead
        n = len(col_names)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                # Directed edge i → j: adj[j,i] = -1, adj[i,j] = 1
                if adj_matrix[j, i] == -1 and adj_matrix[i, j] == 1:
                    G.add_edge(col_names[i], col_names[j], weight=1.0, type="directed")

        return G

    except Exception as exc:
        warnings.warn(f"PC algorithm failed: {exc}")
        return nx.DiGraph()


def run_dagma(
    data: pd.DataFrame,
    lambda1: float = 0.02,
    w_threshold: float = 0.3,
    nonlinear: bool = False,
) -> nx.DiGraph:
    """
    Run DAGMA (Directed Acyclic Graph estimation via M-matrix Acyclicity).

    DAGMA is 10x faster than NOTEARS and provides continuous effect-size estimates.
    Use for effect size estimation after structure learning with PC.

    Args:
        data: n_samples × n_features DataFrame
        lambda1: L1 regularization (higher = sparser graph)
        w_threshold: minimum edge weight to retain
        nonlinear: use nonlinear MLP variant (slower, more expressive)

    Returns:
        networkx DiGraph with edge weights = estimated effect sizes.
    """
    if not DAGMA_AVAILABLE:
        warnings.warn("dagma not available. Returning empty DAG.")
        return nx.DiGraph()

    data_arr = data.values.astype(float)
    # Standardize
    data_arr = (data_arr - data_arr.mean(axis=0)) / (data_arr.std(axis=0) + 1e-8)
    col_names = list(data.columns)

    try:
        if nonlinear:
            model = DagmaMLP(dims=[data_arr.shape[1], 10, 1], bias=True, dtype=float)
        else:
            model = DagmaLinear(loss_type="l2")

        W_est = model.fit(data_arr, lambda1=lambda1, lambda2=0.005)

        G = nx.DiGraph()
        G.add_nodes_from(col_names)

        n = len(col_names)
        for i in range(n):
            for j in range(n):
                if abs(W_est[i, j]) > w_threshold:
                    G.add_edge(col_names[i], col_names[j], weight=float(W_est[i, j]))

        return G

    except Exception as exc:
        warnings.warn(f"DAGMA failed: {exc}")
        return nx.DiGraph()


def run_ensemble(
    data: pd.DataFrame,
    algorithms: list[str] | None = None,
    n_bootstrap: int = 100,
    **kwargs,
) -> list[nx.DiGraph]:
    """
    Bootstrap ensemble across causal discovery algorithms.

    Args:
        data: n_samples × n_features DataFrame
        algorithms: list of algorithm names ['pc', 'dagma']
        n_bootstrap: number of bootstrap resamples
        **kwargs: passed to individual algorithm functions

    Returns:
        List of DiGraph objects from all bootstrap runs.
    """
    if algorithms is None:
        algorithms = ["pc"] if CAUSALLEARN_AVAILABLE else []
        if DAGMA_AVAILABLE:
            algorithms.append("dagma")

    if not algorithms:
        warnings.warn("No causal discovery algorithms available.")
        return []

    rng = np.random.default_rng(42)
    n_samples = len(data)
    dags = []

    alpha = kwargs.get("alpha", 0.05)
    lambda1 = kwargs.get("lambda1", 0.02)

    for _ in range(n_bootstrap):
        # Bootstrap resample
        idx = rng.integers(0, n_samples, size=n_samples)
        boot_data = data.iloc[idx].reset_index(drop=True)

        for algo in algorithms:
            try:
                if algo == "pc":
                    G = run_pc_algorithm(boot_data, alpha=alpha)
                elif algo == "dagma":
                    G = run_dagma(boot_data, lambda1=lambda1)
                else:
                    continue

                if G.number_of_nodes() > 0:
                    dags.append(G)
            except Exception as exc:
                warnings.warn(f"Bootstrap {algo} failed: {exc}")

    return dags


def inject_prior_knowledge(
    dag: nx.DiGraph,
    whitelist: list[tuple[str, str]] | None = None,
    blacklist: list[tuple[str, str]] | None = None,
) -> nx.DiGraph:
    """
    Constrain a causal DAG with known biological knowledge.

    Args:
        dag: input DiGraph
        whitelist: edges that MUST be present (source, target)
        blacklist: edges that MUST NOT be present (source, target)

    Returns:
        Modified DiGraph.
    """
    result = dag.copy()

    # Known biological edges to inject (from Cervia-Hasler, Ye et al., etc.)
    DEFAULT_WHITELIST = [
        ("C3", "C5"),           # complement cascade
        ("C5", "C5a"),          # C5 cleavage
        ("C5a", "VWF"),         # anaphylatoxin → endothelial release
        ("F3", "F10"),          # TF → Factor X (extrinsic pathway)
        ("F2", "FGA"),          # thrombin → fibrinogen cleavage
        ("F2", "F8"),           # thrombin → FVIII activation (feedback)
    ]
    DEFAULT_BLACKLIST = [
        ("FGA", "F3"),   # fibrinogen does not cause tissue factor
        ("C5a", "C3"),   # downstream cannot cause upstream in cascade
        ("IL6", "C3"),   # IL-6 does not directly cleave C3
    ]

    if whitelist is None:
        whitelist = DEFAULT_WHITELIST
    if blacklist is None:
        blacklist = DEFAULT_BLACKLIST

    # Add whitelisted edges
    for src, dst in whitelist:
        if src in result.nodes and dst in result.nodes:
            if not result.has_edge(src, dst):
                result.add_edge(src, dst, weight=1.0, type="prior")

    # Remove blacklisted edges
    for src, dst in blacklist:
        if result.has_edge(src, dst):
            result.remove_edge(src, dst)

    return result


def get_consensus_dag(
    dags: list[nx.DiGraph],
    threshold: float = 0.7,
    weight_by_frequency: bool = True,
) -> nx.DiGraph:
    """
    Compute a consensus DAG from bootstrap replicates.

    An edge appears in the consensus if it is present in ≥ threshold fraction
    of bootstrap DAGs.

    Args:
        dags: list of DiGraph objects from run_ensemble()
        threshold: minimum frequency to include edge (0.7 = 70%)
        weight_by_frequency: set edge weight to frequency

    Returns:
        Consensus DiGraph.
    """
    if not dags:
        return nx.DiGraph()

    # Collect all edge frequencies
    edge_counts: dict[tuple, int] = {}
    total = len(dags)

    # Get union of all nodes
    all_nodes = set()
    for dag in dags:
        all_nodes.update(dag.nodes())

    for dag in dags:
        for u, v, data in dag.edges(data=True):
            key = (u, v)
            edge_counts[key] = edge_counts.get(key, 0) + 1

    # Build consensus
    consensus = nx.DiGraph()
    consensus.add_nodes_from(all_nodes)

    for (u, v), count in edge_counts.items():
        freq = count / total
        if freq >= threshold:
            weight = freq if weight_by_frequency else 1.0
            consensus.add_edge(u, v, weight=weight, frequency=freq)

    return consensus
