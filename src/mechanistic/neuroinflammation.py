"""
neuroinflammation.py — Microglial activation ODE module for CNS compartment.

Models the transition from peripheral BBB disruption to CNS neuroinflammation.
Based on Vaughan et al. (J Neuroinflammation, 2018) microglial M1/M2 dynamics,
adapted for long-COVID with viral persistence signals.

State variables:
  M1 — pro-inflammatory microglia [0,1]
  M2 — anti-inflammatory microglia [0,1]
  TNF — CNS TNF-alpha [normalized]
  IL10 — anti-inflammatory IL-10 [normalized]
  NfL — neurofilament light chain (neuronal damage marker) [normalized]
"""

import numpy as np
from scipy.integrate import solve_ivp
import warnings

from src.mechanistic.covid_params import NEUROINFLAMMATION_REFERENCE


# Default parameters (calibrated to qualitative long-COVID neuroinflammation)
DEFAULT_NEURO_PARAMS = {
    # Microglial polarization
    "k_M1_activate": 0.20,     # M1 activation by permeability + cytokines
    "k_M1_deactivate": 0.03,   # M1 → resting
    "k_M2_activate": 0.05,     # M2 activation (anti-inflammatory)
    "k_M2_deactivate": 0.04,   # M2 → resting
    "k_M1_to_M2": 0.02,        # M1 → M2 polarization shift (resolution)

    # Cytokine kinetics
    "k_TNF_M1": 0.15,           # TNF production by M1
    "k_TNF_decay": 0.06,
    "k_IL10_M2": 0.10,          # IL-10 production by M2
    "k_IL10_decay": 0.05,

    # Neuronal damage
    "k_NfL_damage": 0.01,       # NfL release by neuronal injury (driven by TNF)
    "k_NfL_clearance": 0.002,   # slow NfL clearance

    # CCL11 (eotaxin) — elevated in long-COVID CSF (Fernandez-Castaneda)
    "k_CCL11_M1": 0.08,
    "k_CCL11_decay": 0.04,
}


def neuroinflammation_ode(
    t: float,
    y: np.ndarray,
    BBB_P: float,       # BBB permeability (forcing)
    C3a_CNS: float,     # CNS complement
    IL6_CNS: float,     # CNS IL-6 (from BBB module)
    params: dict,
) -> np.ndarray:
    """
    Microglial activation ODE right-hand side.

    State: [M1, M2, TNF, IL10, NfL]
    """
    M1 = np.clip(y[0], 0, 1)
    M2 = np.clip(y[1], 0, 1)
    TNF = max(y[2], 0)
    IL10 = max(y[3], 0)
    NfL = max(y[4], 0)

    p = params

    # M1 (pro-inflammatory) microglial activation
    # Driven by: BBB permeability, CNS complement, IL-6, TNF (positive feedback)
    # Inhibited by IL-10
    dM1 = (
        p["k_M1_activate"] * BBB_P * (1.0 + C3a_CNS + 0.3 * IL6_CNS) * (1.0 - M1)
        - p["k_M1_deactivate"] * M1
        - p["k_M1_to_M2"] * M1 * IL10   # IL-10 drives M1→M2 transition
    )

    # M2 (anti-inflammatory) activation
    # In long-COVID, M2 response is inadequate (persistently M1-skewed)
    dM2 = (
        p["k_M2_activate"] * IL10 * (1.0 - M2)
        + p["k_M1_to_M2"] * M1 * IL10
        - p["k_M2_deactivate"] * M2
    )

    # CNS TNF-alpha
    dTNF = p["k_TNF_M1"] * M1 - p["k_TNF_decay"] * TNF

    # Anti-inflammatory IL-10
    dIL10 = p["k_IL10_M2"] * M2 - p["k_IL10_decay"] * IL10

    # Neurofilament light chain (NfL) — neuronal damage marker
    # Released when neurons are damaged by TNF-driven inflammation
    dNfL = p["k_NfL_damage"] * TNF * (1.0 - np.clip(NfL, 0, 1)) - p["k_NfL_clearance"] * NfL

    return np.array([dM1, dM2, dTNF, dIL10, dNfL])


def run_neuroinflammation_module(
    t: np.ndarray,
    BBB_permeability: np.ndarray,
    IL6_CNS: np.ndarray,
    C3a_CNS: np.ndarray | None = None,
    params: dict | None = None,
    initial_state: np.ndarray | None = None,
) -> dict:
    """
    Integrate the neuroinflammation ODE system.

    Args:
        t: time array in days
        BBB_permeability: BBB permeability time series (from BBB module)
        IL6_CNS: CNS IL-6 time series (from BBB module)
        C3a_CNS: CNS complement C3a (optional; defaults to small fraction of BBB-P)
        params: parameter dict (defaults to DEFAULT_NEURO_PARAMS)
        initial_state: [M1, M2, TNF, IL10, NfL] initial conditions

    Returns:
        dict of time series.
    """
    if params is None:
        params = DEFAULT_NEURO_PARAMS
    if initial_state is None:
        initial_state = np.array([0.05, 0.03, 0.02, 0.01, 0.0])
    if C3a_CNS is None:
        C3a_CNS = 0.1 * BBB_permeability

    from scipy.interpolate import interp1d
    BBB_interp = interp1d(t, BBB_permeability, bounds_error=False, fill_value="extrapolate")
    IL6_interp = interp1d(t, IL6_CNS, bounds_error=False, fill_value="extrapolate")
    C3a_interp = interp1d(t, C3a_CNS, bounds_error=False, fill_value="extrapolate")

    def rhs(t_s, y):
        return neuroinflammation_ode(
            t_s, y,
            BBB_P=float(np.clip(BBB_interp(t_s), 0, 1)),
            C3a_CNS=float(np.clip(C3a_interp(t_s), 0, 1)),
            IL6_CNS=float(np.clip(IL6_interp(t_s), 0, 1)),
            params=params,
        )

    try:
        sol = solve_ivp(
            rhs,
            (t[0], t[-1]),
            initial_state,
            t_eval=t,
            method="BDF",
            rtol=1e-4,
            atol=1e-6,
        )
        if sol.success:
            M1, M2, TNF, IL10, NfL = sol.y
        else:
            warnings.warn(f"Neuroinflammation ODE failed: {sol.message}")
            M1, M2, TNF, IL10, NfL = [np.full_like(t, v) for v in initial_state]
    except Exception as exc:
        warnings.warn(f"Neuroinflammation ODE exception: {exc}")
        M1, M2, TNF, IL10, NfL = [np.full_like(t, v) for v in initial_state]

    return {
        "M1_microglia":         np.clip(M1, 0, 1),
        "M2_microglia":         np.clip(M2, 0, 1),
        "TNF_neuro":            np.maximum(TNF, 0),
        "IL10_neuro":           np.maximum(IL10, 0),
        "NfL_normalized":       np.clip(NfL, 0, 5),   # normalized to healthy=0
        "M1_M2_ratio":          np.where(M2 > 1e-8, M1 / M2, M1 / 1e-8),
    }
