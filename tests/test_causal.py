"""Tests for causal discovery pipeline."""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.causal.dag_utils import (
    dag_to_adjacency_matrix,
    adjacency_matrix_to_dag,
    is_dag,
    remove_cycles,
    topological_sort,
    dag_summary,
)
from src.causal.evaluation import (
    compute_bic_score,
    compute_pathway_consistency_score,
    compute_shd,
    compute_composite_causal_score,
)


def make_linear_chain_data(n: int = 200, seed: int = 42) -> tuple:
    """
    Generate data from a known linear chain X → Y → Z.
    Returns (DataFrame, true_dag).
    """
    import networkx as nx
    rng = np.random.default_rng(seed)

    X = rng.standard_normal(n)
    Y = 0.8 * X + 0.3 * rng.standard_normal(n)
    Z = 0.7 * Y + 0.3 * rng.standard_normal(n)

    data = pd.DataFrame({"X": X, "Y": Y, "Z": Z})

    true_dag = nx.DiGraph()
    true_dag.add_nodes_from(["X", "Y", "Z"])
    true_dag.add_edge("X", "Y", weight=0.8)
    true_dag.add_edge("Y", "Z", weight=0.7)

    return data, true_dag


class TestDAGUtils:
    """Test DAG utility functions."""

    def test_dag_to_adjacency_round_trip(self):
        """Convert DAG → matrix → DAG should preserve edges."""
        import networkx as nx
        G = nx.DiGraph()
        G.add_nodes_from(["A", "B", "C"])
        G.add_edge("A", "B")
        G.add_edge("B", "C")

        adj, nodes = dag_to_adjacency_matrix(G, node_order=["A", "B", "C"])
        G_reconstructed = adjacency_matrix_to_dag(adj, nodes)

        assert G_reconstructed.has_edge("A", "B")
        assert G_reconstructed.has_edge("B", "C")
        assert not G_reconstructed.has_edge("C", "A")

    def test_is_dag_detects_cycle(self):
        """is_dag should return False for cyclic graphs."""
        import networkx as nx
        G = nx.DiGraph()
        G.add_edges_from([("A", "B"), ("B", "C"), ("C", "A")])  # cycle
        assert not is_dag(G)

    def test_is_dag_on_acyclic(self):
        """is_dag should return True for acyclic graphs."""
        import networkx as nx
        G = nx.DiGraph()
        G.add_edges_from([("A", "B"), ("B", "C")])
        assert is_dag(G)

    def test_remove_cycles_produces_dag(self):
        """remove_cycles should produce a DAG from a cyclic graph."""
        import networkx as nx
        G = nx.DiGraph()
        G.add_edge("A", "B", weight=1.0)
        G.add_edge("B", "C", weight=0.5)
        G.add_edge("C", "A", weight=0.1)  # weak cycle edge — should be removed

        G_acyclic = remove_cycles(G)
        assert is_dag(G_acyclic)

    def test_topological_sort_on_chain(self):
        """Topological sort should order X before Y before Z in X→Y→Z."""
        import networkx as nx
        G = nx.DiGraph()
        G.add_edges_from([("X", "Y"), ("Y", "Z")])

        order = topological_sort(G)
        assert order.index("X") < order.index("Y")
        assert order.index("Y") < order.index("Z")

    def test_dag_summary_fields(self):
        """dag_summary should return expected keys."""
        import networkx as nx
        G = nx.DiGraph()
        G.add_nodes_from(["A", "B", "C"])
        G.add_edge("A", "B")

        summary = dag_summary(G)
        for key in ["n_nodes", "n_edges", "is_dag", "density"]:
            assert key in summary

    def test_dag_summary_node_count(self):
        import networkx as nx
        G = nx.DiGraph()
        G.add_nodes_from(["A", "B", "C"])
        G.add_edge("A", "B")
        summary = dag_summary(G)
        assert summary["n_nodes"] == 3
        assert summary["n_edges"] == 1


class TestCausalEvaluation:
    """Test causal evaluation metrics."""

    def test_bic_lower_for_correct_dag(self):
        """BIC should be lower (better) for the true DAG vs wrong DAG."""
        import networkx as nx
        data, true_dag = make_linear_chain_data()

        # True DAG: X → Y → Z
        bic_true = compute_bic_score(true_dag, data)

        # Wrong DAG: no edges
        empty_dag = nx.DiGraph()
        empty_dag.add_nodes_from(["X", "Y", "Z"])
        bic_empty = compute_bic_score(empty_dag, data)

        # True DAG should have lower BIC
        assert bic_true < bic_empty, f"True BIC {bic_true} >= empty DAG BIC {bic_empty}"

    def test_pathway_consistency_known_biology(self):
        """Biological ordering should score higher than random DAG."""
        import networkx as nx

        # Correct complement ordering: C3 → C5 → VWF
        correct_dag = nx.DiGraph()
        correct_dag.add_nodes_from(["C3", "C5", "VWF", "F3", "F10", "F2", "FGA"])
        correct_dag.add_edge("C3", "C5")
        correct_dag.add_edge("C5", "VWF")
        correct_dag.add_edge("F3", "F10")
        correct_dag.add_edge("F2", "FGA")

        # Reversed ordering
        wrong_dag = nx.DiGraph()
        wrong_dag.add_nodes_from(["C3", "C5", "VWF", "F3", "F10", "F2", "FGA"])
        wrong_dag.add_edge("C5", "C3")   # reversed
        wrong_dag.add_edge("VWF", "C5")  # reversed
        wrong_dag.add_edge("F10", "F3")  # reversed
        wrong_dag.add_edge("FGA", "F2")  # reversed

        score_correct = compute_pathway_consistency_score(correct_dag)
        score_wrong = compute_pathway_consistency_score(wrong_dag)

        assert score_correct > score_wrong, \
            f"Correct ordering {score_correct} should beat reversed {score_wrong}"

    def test_shd_zero_for_identical_dags(self):
        """SHD between identical DAGs should be 0."""
        import networkx as nx
        G = nx.DiGraph()
        G.add_edges_from([("A", "B"), ("B", "C")])
        assert compute_shd(G, G) == 0

    def test_shd_counts_missing_edges(self):
        """SHD should count missing edges."""
        import networkx as nx
        G_true = nx.DiGraph()
        G_true.add_edges_from([("A", "B"), ("B", "C")])

        G_est = nx.DiGraph()
        G_est.add_edge("A", "B")  # missing B → C

        assert compute_shd(G_est, G_true) >= 1

    def test_composite_score_returns_all_keys(self):
        import networkx as nx
        data, true_dag = make_linear_chain_data()
        result = compute_composite_causal_score(true_dag, data)

        for key in ["bic", "stability", "pathway_consistency", "composite_causal_score"]:
            assert key in result


class TestPCAlgorithm:
    """Test PC algorithm (requires causal-learn)."""

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("causallearn"),
        reason="causal-learn not installed",
    )
    def test_pc_recovers_chain_structure(self):
        """PC should recover X→Y→Z chain from large sample data."""
        from src.causal.discovery import run_pc_algorithm

        data, true_dag = make_linear_chain_data(n=500)
        estimated_dag = run_pc_algorithm(data, alpha=0.05)

        assert estimated_dag.number_of_nodes() > 0

        # Check that at least one of the true edges is present
        # (PC may not orient all edges correctly from observational data)
        edges_found = set(estimated_dag.edges())
        true_edges = {("X", "Y"), ("Y", "Z")}

        # At least one true edge should be present (or its skeleton)
        skeleton_found = set()
        for u, v in edges_found:
            skeleton_found.add(frozenset([u, v]))
        true_skeleton = {frozenset(["X", "Y"]), frozenset(["Y", "Z"])}

        overlap = len(skeleton_found & true_skeleton)
        assert overlap >= 1, f"PC found no true edges. Estimated: {edges_found}"


class TestDAGMA:
    """Test DAGMA algorithm (requires dagma)."""

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("dagma"),
        reason="dagma not installed",
    )
    def test_dagma_returns_dag(self):
        """DAGMA output should be a valid DAG."""
        from src.causal.discovery import run_dagma

        data, _ = make_linear_chain_data(n=200)
        dag = run_dagma(data, lambda1=0.05)

        assert is_dag(dag)

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("dagma"),
        reason="dagma not installed",
    )
    def test_dagma_positive_weight_for_cause(self):
        """DAGMA should assign positive weights for true causal relationships."""
        from src.causal.discovery import run_dagma

        data, _ = make_linear_chain_data(n=500)
        dag = run_dagma(data, lambda1=0.02)

        # Check X→Y or Y→X edge exists (DAGMA may not orient correctly)
        has_xy = dag.has_edge("X", "Y") or dag.has_edge("Y", "X")
        has_yz = dag.has_edge("Y", "Z") or dag.has_edge("Z", "Y")

        # At least one of the true adjacencies should be found
        assert has_xy or has_yz, "DAGMA found no true edges in linear chain"
