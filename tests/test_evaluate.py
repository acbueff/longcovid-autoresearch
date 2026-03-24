"""Tests for the locked evaluation harness."""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluate import (
    evaluate_simulation,
    print_summary,
    compute_rmse_proteomics,
    compute_bounds_check,
    compute_pathway_consistency,
    compute_bistability_score,
    load_zurich_reference,
    ZURICH_COMPLEMENT_REFERENCE,
    ZURICH_COAGULATION_REFERENCE,
    ZURICH_ENDOTHELIAL_REFERENCE,
    PHYSIOLOGICAL_BOUNDS,
)


def make_synthetic_results(n_points: int = 361) -> dict:
    """Make a plausible synthetic simulation output."""
    t = np.linspace(0, 180, n_points)
    return {
        "TJ_integrity":            np.clip(1.0 - 0.4 * (1 - np.exp(-t / 30)), 0, 1),
        "BBB_permeability":        np.clip(0.5 * (1 - np.exp(-t / 20)), 0, 1),
        "microglial_activation":   np.clip(0.3 * (1 - np.exp(-t / 40)), 0, 1),
        "TCC_normalized":          1.8 * np.ones(n_points),
        "C5a_normalized":          1.6 * np.ones(n_points),
        "C3d_normalized":          1.5 * np.ones(n_points),
        "factor_B_normalized":     1.3 * np.ones(n_points),
        "factor_VIII_pct":         195.0 * np.ones(n_points),
        "vWF_pct":                 200.0 * np.ones(n_points),
        "antithrombin_pct":        74.0 * np.ones(n_points),
        "fibrinogen_pct":          150.0 * np.ones(n_points),
        "ICAM1_normalized":        1.4 * np.ones(n_points),
        "thrombin_nM":             50.0 * np.ones(n_points),
        "tissue_factor":           25.0 * np.ones(n_points),
        "C3_activation":           1.5 * np.ones(n_points),
        "C5_cleavage":             1.8 * np.ones(n_points),
        "endothelial_activation":  1.4 * np.ones(n_points),
    }


class TestHardcodedReferenceValues:
    """Test that hardcoded reference values match published data."""

    def test_complement_reference_structure(self):
        """All complement proteins have acute, sixmo, and healthy values."""
        for protein, values in ZURICH_COMPLEMENT_REFERENCE.items():
            assert "acute" in values, f"{protein} missing acute value"
            assert "sixmo" in values, f"{protein} missing sixmo value"
            assert "healthy" in values, f"{protein} missing healthy value"

    def test_tcc_elevated(self):
        """TCC (C5b-9) should be ~1.8x elevated at 6 months — from Cervia-Hasler 2024."""
        tcc = ZURICH_COMPLEMENT_REFERENCE["TCC_C5b9"]
        assert 1.5 <= tcc["sixmo"] <= 2.5, f"TCC at 6mo = {tcc['sixmo']}, expected ~1.8"

    def test_factor_viii_elevated(self):
        """Factor VIII should be ~195% at 6 months — from Thomas et al. NCR 2024."""
        fviii = ZURICH_COAGULATION_REFERENCE["factor_VIII"]
        assert 180.0 <= fviii["sixmo"] <= 220.0, f"FVIII at 6mo = {fviii['sixmo']}, expected ~195%"

    def test_antithrombin_depleted(self):
        """Antithrombin should be <100% (depleted) in long-COVID."""
        at = ZURICH_COAGULATION_REFERENCE["antithrombin"]
        assert at["sixmo"] < at["normal"], "Antithrombin should be below normal"
        assert 40.0 <= at["sixmo"] <= 85.0

    def test_vwf_elevated(self):
        """vWF should be ~200% at 6 months."""
        vwf = ZURICH_COAGULATION_REFERENCE["vWF"]
        assert vwf["sixmo"] > 150.0, f"vWF at 6mo = {vwf['sixmo']}, expected >150%"

    def test_icam1_elevated(self):
        """ICAM-1 should be ~1.4x over healthy."""
        icam = ZURICH_ENDOTHELIAL_REFERENCE["ICAM1"]
        assert icam["sixmo"] > icam["healthy"], "ICAM1 should be elevated in long-COVID"

    def test_physiological_bounds_reasonable(self):
        """All bounds should be non-negative and well-ordered."""
        for species, (lo, hi) in PHYSIOLOGICAL_BOUNDS.items():
            assert lo >= 0, f"{species}: lower bound {lo} < 0"
            assert hi > lo, f"{species}: upper bound {hi} <= lower bound {lo}"


class TestEvaluationFunction:
    """Test evaluate_simulation() correctness."""

    def test_returns_dict_with_expected_keys(self):
        results = make_synthetic_results()
        scores = evaluate_simulation(results)
        required_keys = ["rmse_proteomics", "bounds_check", "pathway_consistency",
                         "bistability_score", "composite_score"]
        for key in required_keys:
            assert key in scores, f"Missing key: {key}"

    def test_rmse_in_range(self):
        results = make_synthetic_results()
        scores = evaluate_simulation(results)
        assert 0.0 <= scores["rmse_proteomics"] <= 1.0

    def test_bounds_check_in_range(self):
        results = make_synthetic_results()
        scores = evaluate_simulation(results)
        assert 0.0 <= scores["bounds_check"] <= 1.0

    def test_pathway_consistency_in_range(self):
        results = make_synthetic_results()
        scores = evaluate_simulation(results)
        assert 0.0 <= scores["pathway_consistency"] <= 1.0

    def test_bistability_score_binary(self):
        results = make_synthetic_results()
        scores = evaluate_simulation(results)
        assert scores["bistability_score"] in (0.0, 0.5, 1.0)

    def test_empty_results_handled_gracefully(self):
        scores = evaluate_simulation({})
        assert scores["composite_score"] == float("-inf")
        assert scores["status"] in ("empty_results", "all_nan")

    def test_none_results_handled_gracefully(self):
        scores = evaluate_simulation(None)
        assert scores["composite_score"] == float("-inf")

    def test_nan_results_handled_gracefully(self):
        results = {"TJ_integrity": np.full(100, np.nan)}
        scores = evaluate_simulation(results)
        assert np.isfinite(scores["composite_score"]) or scores["composite_score"] == float("-inf")

    def test_composite_score_ordering(self):
        """Better inputs should produce higher composite scores."""
        # Good results — matching reference values
        good_results = make_synthetic_results()
        good_scores = evaluate_simulation(good_results)

        # Bad results — everything at zero
        bad_results = {k: np.zeros(361) for k in good_results.keys()}
        bad_scores = evaluate_simulation(bad_results)

        assert good_scores["composite_score"] >= bad_scores["composite_score"]

    def test_bistability_detected_with_two_ics(self):
        """Bistability score = 1.0 when two ICs converge to different steady states."""
        results = make_synthetic_results()
        n = 361
        # Low IC converges to 0 (resolution)
        results["BBB_permeability_low_IC"] = 0.1 * np.ones(n)  # late average ~0.1
        # High IC converges to 0.6 (persistence)
        results["BBB_permeability_high_IC"] = 0.6 * np.ones(n)

        scores = evaluate_simulation(results)
        assert scores["bistability_score"] == 1.0


class TestScoringComponents:
    """Test individual scoring functions."""

    def test_rmse_zero_for_perfect_match(self):
        """RMSE should be near 0 when simulation matches reference exactly."""
        results = {
            "TCC_normalized": 1.8 * np.ones(100),
            "C5a_normalized": 1.6 * np.ones(100),
            "factor_VIII_pct": 195.0 * np.ones(100),
            "vWF_pct": 200.0 * np.ones(100),
            "antithrombin_pct": 74.0 * np.ones(100),
            "fibrinogen_pct": 150.0 * np.ones(100),
        }
        rmse = compute_rmse_proteomics(results)
        assert rmse < 0.1, f"RMSE = {rmse}, expected < 0.1 for near-perfect match"

    def test_bounds_check_all_pass(self):
        """bounds_check should be 1.0 when all species are within bounds."""
        results = {
            "TJ_integrity": np.full(100, 0.5),
            "BBB_permeability": np.full(100, 0.3),
            "microglial_activation": np.full(100, 0.2),
            "thrombin_nM": np.full(100, 100.0),
            "C5a_ngmL": np.full(100, 10.0),
        }
        score = compute_bounds_check(results)
        assert score == 1.0

    def test_bounds_check_fails_out_of_range(self):
        """bounds_check should penalize out-of-range values."""
        results = {
            "TJ_integrity": np.full(100, 2.0),  # TJ > 1 is impossible
            "BBB_permeability": np.full(100, -0.5),  # negative permeability
        }
        score = compute_bounds_check(results)
        assert score < 1.0

    def test_pathway_consistency_correct_ordering(self):
        """Correct causal ordering should give pathway_consistency = 1.0."""
        n = 100
        results = {
            # C3 activates before C5 (correct ordering)
            "C3_activation": np.concatenate([np.ones(20), 1.5 * np.ones(80)]),
            "C5_cleavage": np.concatenate([np.ones(30), 1.8 * np.ones(70)]),
            # Thrombin activates before fibrinogen (correct)
            "thrombin_nM": np.concatenate([np.ones(10) * 10, np.ones(90) * 100]),
            "fibrinogen_pct": np.concatenate([np.ones(15) * 100, np.ones(85) * 150]),
            # C5a → BBB permeability
            "C5a_ngmL": np.concatenate([np.ones(5) * 3, np.ones(95) * 5]),
            "BBB_permeability": np.concatenate([np.ones(10) * 0.1, np.ones(90) * 0.4]),
            # BBB permeability → microglial activation
            "microglial_activation": np.concatenate([np.ones(20) * 0.1, np.ones(80) * 0.3]),
            # TF → thrombin
            "tissue_factor": np.concatenate([np.ones(5) * 5, np.ones(95) * 25]),
            # C5a → endothelial
            "endothelial_activation": np.concatenate([np.ones(10) * 1.0, np.ones(90) * 1.4]),
        }
        score = compute_pathway_consistency(results)
        assert score > 0.5, f"pathway_consistency = {score}, expected > 0.5 for correct ordering"


class TestPrintSummary:
    """Test print_summary() format."""

    def test_composite_score_grep_parseable(self, capsys):
        """composite_score line should be parseable by grep '^composite_score:'."""
        scores = {"composite_score": 3.14, "rmse_proteomics": 0.5}
        print_summary(scores)
        captured = capsys.readouterr()
        assert "composite_score:" in captured.out
        # Should be on its own line
        lines = captured.out.strip().split("\n")
        composite_lines = [l for l in lines if l.startswith("composite_score:")]
        assert len(composite_lines) == 1


class TestZurichLoader:
    """Test evaluate.py's Zurich reference data loading."""

    def test_load_zurich_reference_returns_dataframe(self):
        df = load_zurich_reference()
        assert not df.empty
        assert "protein" in df.columns

    def test_load_zurich_reference_has_expected_groups(self):
        df = load_zurich_reference()
        groups = df["group"].unique()
        # Should have at least one group
        assert len(groups) >= 1
