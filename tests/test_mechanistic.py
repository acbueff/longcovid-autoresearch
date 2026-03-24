"""Tests for mechanistic ODE modules."""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestBBBModule:
    """Test the BBB ODE module."""

    def test_bbb_module_instantiation(self):
        from src.mechanistic.bbb_module import BBBModule
        m = BBBModule()
        assert m is not None

    def test_ode_rhs_returns_correct_shape(self):
        from src.mechanistic.bbb_module import BBBModule
        m = BBBModule()
        y = np.array([0.9, 0.05, 0.05, 0.02, 0.01])
        dy = m.ode_rhs(t=0.0, y=y, C5a=0.3, thrombin=0.2, C3a_CNS=0.1)
        assert dy.shape == (5,)

    def test_ode_rhs_no_nan(self):
        from src.mechanistic.bbb_module import BBBModule
        m = BBBModule()
        y = np.array([0.9, 0.05, 0.05, 0.02, 0.01])
        dy = m.ode_rhs(t=0.0, y=y, C5a=0.5, thrombin=0.3, C3a_CNS=0.2)
        assert np.all(np.isfinite(dy))

    def test_tj_decreases_with_strong_complement(self):
        """TJ should decrease (negative dTJ) under strong complement forcing."""
        from src.mechanistic.bbb_module import BBBModule
        m = BBBModule()
        # Near-intact TJ, strong C5a
        y = np.array([0.95, 0.01, 0.01, 0.01, 0.01])
        dy = m.ode_rhs(t=0.0, y=y, C5a=1.0, thrombin=1.0, C3a_CNS=0.5)
        # dTJ should be negative (degradation > repair)
        assert dy[0] < 0, f"dTJ = {dy[0]}, expected < 0 under strong complement"

    def test_bbb_integration_no_crash(self):
        """BBBModule.integrate() should complete without errors."""
        from src.mechanistic.bbb_module import BBBModule, BBBModuleState

        m = BBBModule()
        t = np.linspace(0, 30, 61)

        def const_forcing(val):
            return lambda s: val

        result = m.integrate(
            t_span=(0, 30),
            t_eval=t,
            forcing_C5a=const_forcing(0.3),
            forcing_thrombin=const_forcing(0.2),
            forcing_C3a_CNS=const_forcing(0.1),
        )
        assert isinstance(result, dict)
        assert "TJ_integrity" in result

    def test_bbb_integration_values_in_range(self):
        """BBB state variables should stay in [0, 1]."""
        from src.mechanistic.bbb_module import BBBModule

        m = BBBModule()
        t = np.linspace(0, 90, 181)

        result = m.integrate(
            t_span=(0, 90),
            t_eval=t,
            forcing_C5a=lambda s: 0.5,
            forcing_thrombin=lambda s: 0.3,
            forcing_C3a_CNS=lambda s: 0.1,
        )

        for key in ["TJ_integrity", "BBB_permeability", "microglial_activation"]:
            assert np.all(result[key] >= 0), f"{key} has negative values"
            assert np.all(result[key] <= 1), f"{key} exceeds 1"

    def test_get_state_returns_state_object(self):
        from src.mechanistic.bbb_module import BBBModule, BBBModuleState
        m = BBBModule()
        state = m.get_state()
        assert isinstance(state, BBBModuleState)

    def test_reset_restores_default_state(self):
        from src.mechanistic.bbb_module import BBBModule
        m = BBBModule()
        # Integrate to modify state
        t = np.linspace(0, 10, 21)
        m.integrate(
            t_span=(0, 10), t_eval=t,
            forcing_C5a=lambda s: 0.8,
            forcing_thrombin=lambda s: 0.8,
            forcing_C3a_CNS=lambda s: 0.5,
        )
        modified_state = m.get_state()

        m.reset()
        reset_state = m.get_state()

        # After reset, TJ should be back near default
        assert reset_state.TJ > modified_state.TJ or modified_state.TJ > 0.85


class TestCoagulationModule:
    """Test coagulation module."""

    def test_coagulation_module_import(self):
        from src.mechanistic.coagulation import (
            load_coagulation_model,
            run_coagulation_simulation,
            get_species_list,
            get_thrombin_output,
        )

    def test_synthetic_timecourse_structure(self):
        from src.mechanistic.coagulation import _synthetic_coagulation_timecourse
        df = _synthetic_coagulation_timecourse(600.0, 100)
        assert "Time" in df.columns
        assert "IIa" in df.columns

    def test_thrombin_output_extraction(self):
        from src.mechanistic.coagulation import _synthetic_coagulation_timecourse, get_thrombin_output
        df = _synthetic_coagulation_timecourse(600.0, 100)
        thrombin = get_thrombin_output(df)
        assert isinstance(thrombin, np.ndarray)
        assert len(thrombin) > 0
        assert np.all(thrombin >= 0)

    def test_get_species_list_fallback(self):
        from src.mechanistic.coagulation import get_species_list
        species = get_species_list(335)
        assert isinstance(species, list)
        assert len(species) > 0

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("basico"),
        reason="copasi-basico not installed",
    )
    def test_basico_load_coagulation_model(self):
        """If BasiCO is installed, model loading should not crash."""
        from src.mechanistic.coagulation import load_coagulation_model
        handle = load_coagulation_model(335)
        # Should return model_id or None (not raise an exception)
        assert handle is None or handle == 335


class TestComplementModule:
    """Test complement module."""

    def test_complement_module_import(self):
        from src.mechanistic.complement import (
            load_complement_model,
            run_complement_simulation,
            get_c5a_output,
            get_mac_output,
        )

    def test_synthetic_timecourse_structure(self):
        from src.mechanistic.complement import _synthetic_complement_timecourse
        df = _synthetic_complement_timecourse(600.0, 100)
        assert "Time" in df.columns
        assert "C5a" in df.columns

    def test_c5a_output_extraction(self):
        from src.mechanistic.complement import _synthetic_complement_timecourse, get_c5a_output
        df = _synthetic_complement_timecourse(600.0, 100)
        c5a = get_c5a_output(df)
        assert isinstance(c5a, np.ndarray)
        assert np.all(c5a >= 0)

    def test_mac_output_extraction(self):
        from src.mechanistic.complement import _synthetic_complement_timecourse, get_mac_output
        df = _synthetic_complement_timecourse(600.0, 100)
        mac = get_mac_output(df)
        assert isinstance(mac, np.ndarray)

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("basico"),
        reason="copasi-basico not installed",
    )
    def test_basico_load_complement_model(self):
        from src.mechanistic.complement import load_complement_model
        handle = load_complement_model(303)
        assert handle is None or handle == 303


class TestCOVIDParams:
    """Test COVID parameter module."""

    def test_all_param_dicts_exist(self):
        from src.mechanistic.covid_params import (
            COVID_COAGULATION_PARAMS,
            COVID_COMPLEMENT_PARAMS,
            BBB_PARAMS,
            INTERVENTION_PARAMS,
            NEUROINFLAMMATION_REFERENCE,
            SEROTONIN_PARAMS,
        )
        assert len(COVID_COAGULATION_PARAMS) > 0
        assert len(COVID_COMPLEMENT_PARAMS) > 0
        assert len(BBB_PARAMS) > 0
        assert len(INTERVENTION_PARAMS) > 0

    def test_coagulation_param_values_physiological(self):
        from src.mechanistic.covid_params import COVID_COAGULATION_PARAMS

        # TF should be elevated but not astronomically high
        tf = COVID_COAGULATION_PARAMS["tissue_factor_concentration_pM"]
        assert 5.0 <= tf <= 100.0, f"TF = {tf} pM, expected 5-100 pM"

        # Antithrombin should be depleted (fraction < 1)
        at = COVID_COAGULATION_PARAMS["antithrombin_fraction"]
        assert 0.2 <= at <= 0.9, f"Antithrombin fraction = {at}, expected 0.2-0.9"

    def test_complement_multipliers_positive(self):
        from src.mechanistic.covid_params import COVID_COMPLEMENT_PARAMS
        for key, val in COVID_COMPLEMENT_PARAMS.items():
            if "multiplier" in key or "rate" in key:
                assert val > 0, f"{key} = {val}, expected > 0"

    def test_all_interventions_have_target(self):
        from src.mechanistic.covid_params import INTERVENTION_PARAMS
        for name, config in INTERVENTION_PARAMS.items():
            assert "target" in config or "targets" in config, \
                f"Intervention {name} has no target"


class TestNeuroinflammationModule:
    """Test neuroinflammation ODE module."""

    def test_neuroinflammation_module_import(self):
        from src.mechanistic.neuroinflammation import (
            neuroinflammation_ode,
            run_neuroinflammation_module,
            DEFAULT_NEURO_PARAMS,
        )

    def test_ode_rhs_no_crash(self):
        from src.mechanistic.neuroinflammation import neuroinflammation_ode, DEFAULT_NEURO_PARAMS
        y = np.array([0.1, 0.05, 0.05, 0.02, 0.0])
        dy = neuroinflammation_ode(
            t=0.0, y=y,
            BBB_P=0.3, C3a_CNS=0.1, IL6_CNS=0.05,
            params=DEFAULT_NEURO_PARAMS,
        )
        assert dy.shape == (5,)
        assert np.all(np.isfinite(dy))

    def test_module_runs_full_simulation(self):
        from src.mechanistic.neuroinflammation import run_neuroinflammation_module

        t = np.linspace(0, 90, 181)
        BBB_P = 0.3 * np.ones(181)
        IL6_CNS = 0.05 * np.ones(181)

        result = run_neuroinflammation_module(t, BBB_P, IL6_CNS)
        assert isinstance(result, dict)
        assert "M1_microglia" in result
        assert np.all(np.isfinite(result["M1_microglia"]))

    def test_m1_increases_with_high_bbb(self):
        """M1 microglia should increase when BBB is highly disrupted."""
        from src.mechanistic.neuroinflammation import run_neuroinflammation_module

        t = np.linspace(0, 90, 181)
        high_BBB = 0.8 * np.ones(181)
        low_BBB = 0.05 * np.ones(181)

        result_high = run_neuroinflammation_module(t, high_BBB, 0.1 * np.ones(181))
        result_low = run_neuroinflammation_module(t, low_BBB, 0.01 * np.ones(181))

        # M1 microglia should be higher with high BBB permeability
        assert result_high["M1_microglia"].mean() > result_low["M1_microglia"].mean(), \
            "M1 should be higher with disrupted BBB"
