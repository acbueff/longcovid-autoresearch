"""Tests for the agent-editable simulation pipeline."""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestSimulateImports:
    """Test that simulate.py imports without crashing."""

    def test_import_simulate(self):
        """simulate.py should be importable."""
        import simulate  # noqa: F401

    def test_import_config(self):
        import config  # noqa: F401

    def test_import_covid_params(self):
        from src.mechanistic.covid_params import COVID_COAGULATION_PARAMS, COVID_COMPLEMENT_PARAMS
        assert "tissue_factor_concentration_pM" in COVID_COAGULATION_PARAMS
        assert "C5_cleavage_rate_multiplier" in COVID_COMPLEMENT_PARAMS


class TestCoagulationModule:
    """Test coagulation module fallback."""

    def test_fallback_runs(self):
        from simulate import _run_coagulation_fallback
        from src.mechanistic.covid_params import COVID_COAGULATION_PARAMS

        result = _run_coagulation_fallback(180.0, 0.5, COVID_COAGULATION_PARAMS)
        assert isinstance(result, dict)
        assert "thrombin_nM" in result

    def test_fallback_outputs_finite(self):
        from simulate import _run_coagulation_fallback
        from src.mechanistic.covid_params import COVID_COAGULATION_PARAMS

        result = _run_coagulation_fallback(180.0, 0.5, COVID_COAGULATION_PARAMS)
        for key, arr in result.items():
            assert isinstance(arr, np.ndarray), f"{key} is not ndarray"
            assert np.all(np.isfinite(arr)), f"{key} contains NaN/Inf"

    def test_fallback_output_nonnegative(self):
        from simulate import _run_coagulation_fallback
        from src.mechanistic.covid_params import COVID_COAGULATION_PARAMS

        result = _run_coagulation_fallback(180.0, 0.5, COVID_COAGULATION_PARAMS)
        for key, arr in result.items():
            assert np.all(arr >= 0), f"{key} has negative values"

    def test_factor_viii_elevated(self):
        """Factor VIII should be elevated in the COVID-adapted model."""
        from simulate import _run_coagulation_fallback
        from src.mechanistic.covid_params import COVID_COAGULATION_PARAMS

        result = _run_coagulation_fallback(180.0, 0.5, COVID_COAGULATION_PARAMS)
        if "factor_VIII_pct" in result:
            # Should be >100% (elevated vs normal)
            assert result["factor_VIII_pct"].mean() > 100.0

    def test_antithrombin_depleted(self):
        """Antithrombin should be depleted in COVID model."""
        from simulate import _run_coagulation_fallback
        from src.mechanistic.covid_params import COVID_COAGULATION_PARAMS

        result = _run_coagulation_fallback(180.0, 0.5, COVID_COAGULATION_PARAMS)
        if "antithrombin_pct" in result:
            # Should be <100% (depleted)
            assert result["antithrombin_pct"].mean() < 100.0


class TestComplementModule:
    """Test complement module fallback."""

    def test_fallback_runs(self):
        from simulate import _run_complement_fallback
        from src.mechanistic.covid_params import COVID_COMPLEMENT_PARAMS

        result = _run_complement_fallback(180.0, 0.5, COVID_COMPLEMENT_PARAMS)
        assert isinstance(result, dict)

    def test_fallback_has_c5a(self):
        from simulate import _run_complement_fallback
        from src.mechanistic.covid_params import COVID_COMPLEMENT_PARAMS

        result = _run_complement_fallback(180.0, 0.5, COVID_COMPLEMENT_PARAMS)
        assert "C5a_ngmL" in result

    def test_complement_elevated(self):
        """Complement should be elevated above normal (fold-change > 1)."""
        from simulate import _run_complement_fallback
        from src.mechanistic.covid_params import COVID_COMPLEMENT_PARAMS

        result = _run_complement_fallback(180.0, 0.5, COVID_COMPLEMENT_PARAMS)
        # TCC should be ~1.8x elevated
        if "TCC_normalized" in result:
            assert result["TCC_normalized"].mean() > 1.2


class TestBBBModule:
    """Test BBB ODE module."""

    def test_bbb_runs_without_crash(self):
        import numpy as np
        from simulate import run_bbb_module

        t = np.linspace(0, 30, 61)  # short test: 30 days
        forcing = {
            "C5a_forcing": 0.3 * np.ones(61),
            "thrombin_forcing": 0.2 * np.ones(61),
            "TCC_forcing": 0.4 * np.ones(61),
            "endothelial_activation": 0.3 * np.ones(61),
            "C3a_CNS_baseline": 0.1 * np.ones(61),
        }
        result = run_bbb_module(t, forcing)
        assert isinstance(result, dict)

    def test_bbb_outputs_finite(self):
        import numpy as np
        from simulate import run_bbb_module

        t = np.linspace(0, 30, 61)
        forcing = {
            "C5a_forcing": 0.3 * np.ones(61),
            "thrombin_forcing": 0.2 * np.ones(61),
            "TCC_forcing": 0.4 * np.ones(61),
            "endothelial_activation": 0.3 * np.ones(61),
            "C3a_CNS_baseline": 0.1 * np.ones(61),
        }
        result = run_bbb_module(t, forcing)
        for key, arr in result.items():
            assert np.all(np.isfinite(arr)), f"{key} contains NaN/Inf"

    def test_bbb_permeability_increases(self):
        """BBB permeability should increase when complement is active."""
        import numpy as np
        from simulate import run_bbb_module

        t = np.linspace(0, 90, 181)
        # Strong complement signal
        forcing = {
            "C5a_forcing": 0.8 * np.ones(181),
            "thrombin_forcing": 0.5 * np.ones(181),
            "TCC_forcing": 0.6 * np.ones(181),
            "endothelial_activation": 0.7 * np.ones(181),
            "C3a_CNS_baseline": 0.2 * np.ones(181),
        }
        result = run_bbb_module(t, forcing)
        perm = result["BBB_permeability"]
        # Permeability at end should be higher than at start (given strong forcing)
        assert perm[-1] > perm[0], "Permeability should increase under complement forcing"

    def test_tj_integrity_decreases(self):
        """TJ integrity should decrease when complement is active."""
        import numpy as np
        from simulate import run_bbb_module

        t = np.linspace(0, 90, 181)
        forcing = {
            "C5a_forcing": 0.8 * np.ones(181),
            "thrombin_forcing": 0.5 * np.ones(181),
            "TCC_forcing": 0.6 * np.ones(181),
            "endothelial_activation": 0.7 * np.ones(181),
            "C3a_CNS_baseline": 0.2 * np.ones(181),
        }
        result = run_bbb_module(t, forcing)
        tj = result["TJ_integrity"]
        assert tj[-1] < tj[0], "TJ integrity should decrease under complement forcing"

    def test_bbb_values_in_bounds(self):
        """All BBB state variables should stay in [0, 1]."""
        import numpy as np
        from simulate import run_bbb_module

        t = np.linspace(0, 180, 361)
        forcing = {
            "C5a_forcing": 0.5 * np.ones(361),
            "thrombin_forcing": 0.3 * np.ones(361),
            "TCC_forcing": 0.4 * np.ones(361),
            "endothelial_activation": 0.5 * np.ones(361),
            "C3a_CNS_baseline": 0.1 * np.ones(361),
        }
        result = run_bbb_module(t, forcing)
        for key in ["TJ_integrity", "BBB_permeability", "microglial_activation"]:
            if key in result:
                assert np.all(result[key] >= 0), f"{key} has negative values"
                assert np.all(result[key] <= 1), f"{key} exceeds 1"


class TestFullSimulation:
    """Test the full run_simulation() pipeline."""

    def test_run_simulation_completes(self):
        """run_simulation should complete without crashing."""
        from simulate import run_simulation
        # Short run for test speed
        results = run_simulation(duration_days=30, dt_days=1.0, check_bistability=False)
        assert isinstance(results, dict)

    def test_run_simulation_has_required_keys(self):
        """Output should have the species expected by evaluate.py."""
        from simulate import run_simulation
        results = run_simulation(duration_days=30, dt_days=1.0, check_bistability=False)

        required = ["TJ_integrity", "BBB_permeability", "microglial_activation"]
        for key in required:
            assert key in results, f"Missing required key: {key}"

    def test_run_simulation_outputs_finite(self):
        """All output arrays should be finite."""
        from simulate import run_simulation
        results = run_simulation(duration_days=30, dt_days=1.0, check_bistability=False)
        for key, val in results.items():
            if isinstance(val, np.ndarray):
                assert np.all(np.isfinite(val)), f"{key} contains NaN/Inf"

    def test_run_simulation_outputs_nonnegative(self):
        """Concentrations should be non-negative."""
        from simulate import run_simulation
        results = run_simulation(duration_days=30, dt_days=1.0, check_bistability=False)
        for key, val in results.items():
            if isinstance(val, np.ndarray) and key not in ("TNF_CNS", "IL6_CNS"):
                assert np.all(val >= -1e-6), f"{key} has significantly negative values"

    def test_evaluate_after_simulate(self):
        """evaluate_simulation should return valid scores for simulate output."""
        from simulate import run_simulation
        from evaluate import evaluate_simulation

        results = run_simulation(duration_days=30, dt_days=1.0, check_bistability=False)
        scores = evaluate_simulation(results)

        assert "composite_score" in scores
        assert np.isfinite(scores["composite_score"])
        assert scores["status"] == "ok"
