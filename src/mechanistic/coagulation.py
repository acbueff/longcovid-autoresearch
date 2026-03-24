"""
coagulation.py — Load and adapt coagulation SBML models via BasiCO.

Wraps the Hockin-Mann (BIOMD335), Wajima (BIOMD339), and Chatterjee (BIOMD365)
coagulation cascade models with COVID-19 parameter adaptations.
"""

import warnings
import numpy as np
import pandas as pd

try:
    from basico import load_biomodel, run_time_course, set_species, get_species
    BASICO_AVAILABLE = True
except ImportError:
    BASICO_AVAILABLE = False

from config import BIOMD_COAGULATION_HOCKIN, BIOMD_COAGULATION_WAJIMA
from src.mechanistic.covid_params import COVID_COAGULATION_PARAMS


# COVID-19 parameter overrides for Hockin-Mann model
# Maps SBML species/parameter names to COVID-adapted values
HOCKIN_COVID_OVERRIDES = {
    # Tissue factor elevated 5x (COVID endothelial dysfunction)
    "species": {
        "TF": COVID_COAGULATION_PARAMS["tissue_factor_concentration_pM"],
        "AT": COVID_COAGULATION_PARAMS["antithrombin_fraction"] * 3400,  # pM (normal ~3400 pM)
        "VIII": COVID_COAGULATION_PARAMS["factor_VIII_fraction"] * 0.7,  # nM (normal ~0.7 nM)
    },
    # Parameter adjustments
    "parameters": {}
}


def load_coagulation_model(model_id: int = 335):
    """
    Load a coagulation SBML model from BioModels via BasiCO.

    Args:
        model_id: BioModels ID (335=Hockin-Mann, 339=Wajima, 365=Chatterjee)

    Returns:
        BasiCO model handle (COPASI DataModel), or None if unavailable.
    """
    if not BASICO_AVAILABLE:
        warnings.warn("copasi-basico not installed. Cannot load SBML coagulation model.")
        return None

    try:
        load_biomodel(model_id)
        return model_id  # BasiCO uses a global model state; return ID as handle
    except Exception as exc:
        warnings.warn(f"Failed to load coagulation model {model_id}: {exc}")
        return None


def apply_covid_adaptations(model_id: int = 335, overrides: dict | None = None) -> bool:
    """
    Apply COVID-19 parameter adaptations to a loaded coagulation model.

    Args:
        model_id: which model is currently loaded
        overrides: custom overrides (defaults to HOCKIN_COVID_OVERRIDES)

    Returns:
        True if successful
    """
    if not BASICO_AVAILABLE:
        return False

    if overrides is None:
        overrides = HOCKIN_COVID_OVERRIDES

    success = True
    for species_name, value in overrides.get("species", {}).items():
        try:
            set_species(species_name, initial_concentration=float(value))
        except Exception as exc:
            warnings.warn(f"Could not set {species_name} = {value}: {exc}")
            success = False

    return success


def run_coagulation_simulation(
    model_id: int = 335,
    duration_s: float = 600.0,
    n_intervals: int = 600,
    covid_adapted: bool = True,
) -> pd.DataFrame:
    """
    Run a coagulation time course simulation.

    Args:
        model_id: BioModels ID
        duration_s: simulation duration in seconds (Hockin-Mann uses seconds)
        n_intervals: number of output time points
        covid_adapted: whether to apply COVID parameter overrides

    Returns:
        DataFrame with columns for each species time course.
    """
    if not BASICO_AVAILABLE:
        return _synthetic_coagulation_timecourse(duration_s, n_intervals)

    handle = load_coagulation_model(model_id)
    if handle is None:
        return _synthetic_coagulation_timecourse(duration_s, n_intervals)

    if covid_adapted:
        apply_covid_adaptations(model_id)

    try:
        result = run_time_course(duration=duration_s, intervals=n_intervals)
        return result
    except Exception as exc:
        warnings.warn(f"Coagulation simulation failed: {exc}")
        return _synthetic_coagulation_timecourse(duration_s, n_intervals)


def _synthetic_coagulation_timecourse(duration_s: float, n_intervals: int) -> pd.DataFrame:
    """Synthetic coagulation data when BasiCO is unavailable."""
    t = np.linspace(0, duration_s, n_intervals + 1)
    params = COVID_COAGULATION_PARAMS

    tf = params["tissue_factor_concentration_pM"]
    at_frac = params["antithrombin_fraction"]
    fviii_frac = params["factor_VIII_fraction"]

    thrombin_peak = 200.0 * (tf / 5.0) * fviii_frac / (1.0 / at_frac)
    thrombin_peak = np.clip(thrombin_peak, 0, 800)

    t_days = t / 86400.0
    tau_rise_d = 2.0
    tau_decay_d = 30.0
    thrombin = thrombin_peak * np.exp(-((t_days - tau_rise_d) ** 2) / (2 * tau_rise_d ** 2))
    thrombin += 0.3 * thrombin_peak * (1 - np.exp(-t_days / 5)) * np.exp(-t_days / tau_decay_d)

    return pd.DataFrame({
        "Time": t,
        "IIa": thrombin,
        "TF": tf * np.ones_like(t),
        "VIII": fviii_frac * 0.7 * np.ones_like(t),
        "AT": at_frac * 3400 * np.exp(-0.001 * t_days),
    })


def get_species_list(model_id: int = 335) -> list[str]:
    """Return list of species names in the loaded model."""
    if not BASICO_AVAILABLE:
        return ["IIa", "TF", "VIII", "AT", "X", "Xa", "V", "Va"]
    try:
        load_biomodel(model_id)
        species_df = get_species()
        return list(species_df.index) if species_df is not None else []
    except Exception:
        return []


def get_thrombin_output(sim_df: pd.DataFrame) -> np.ndarray:
    """Extract thrombin concentration from a simulation DataFrame."""
    # Hockin-Mann species: IIa (free thrombin) + mIIa (meizothrombin)
    thrombin_cols = [c for c in sim_df.columns if c in ("IIa", "mIIa", "IIa.ATIII")]
    if thrombin_cols:
        return sim_df[thrombin_cols].sum(axis=1).values
    # Fallback: return zeros
    return np.zeros(len(sim_df))
