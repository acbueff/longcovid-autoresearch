"""
bbb_module.py — De novo BBB disruption ODE module.

State variables:
  TJ  — tight junction integrity [0, 1] (1 = intact)
  P   — BBB permeability [0, 1] (0 = intact)
  M   — microglial activation [0, 1] (0 = resting)

Forcing inputs:
  C5a, thrombin (from complement/coagulation modules)
  C3a_CNS, TNFa (from neuroinflammation)

Based on:
  Greene et al., Nature Neuroscience, 2024 (DCE-MRI BBB disruption)
  Rubin et al., Brain, Behavior, and Immunity, 2025 (>2yr persistence)
  Fernández-Castañeda et al., Cell, 2022 (microglial reactivity)
"""

import warnings
import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass, field

from src.mechanistic.covid_params import BBB_PARAMS


@dataclass
class BBBModuleState:
    """Current state of the BBB module."""
    TJ: float = 0.9      # tight junction integrity
    P: float = 0.05      # BBB permeability
    M: float = 0.05      # microglial activation
    TNF: float = 0.02    # CNS TNF-alpha
    IL6: float = 0.01    # CNS IL-6

    def as_array(self) -> np.ndarray:
        return np.array([self.TJ, self.P, self.M, self.TNF, self.IL6])

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "BBBModuleState":
        return cls(TJ=arr[0], P=arr[1], M=arr[2], TNF=arr[3], IL6=arr[4])

    def clamp(self) -> "BBBModuleState":
        return BBBModuleState(
            TJ=float(np.clip(self.TJ, 0, 1)),
            P=float(np.clip(self.P, 0, 1)),
            M=float(np.clip(self.M, 0, 1)),
            TNF=float(max(self.TNF, 0)),
            IL6=float(max(self.IL6, 0)),
        )


class BBBModule:
    """
    ODE-based BBB disruption module.

    Can be used standalone or as a component in the full multi-scale model.
    """

    def __init__(self, params: dict | None = None):
        p = params or BBB_PARAMS
        self.k_degrade = p.get("tight_junction_degradation_rate", 0.10)
        self.k_repair = p.get("repair_rate", 0.02)
        self.k_perm = p.get("permeability_coefficient", 0.50)
        self.k_clear = p.get("permeability_clearance", 0.05)
        self.k_activate = p.get("microglial_activation_rate", 0.30)
        self.k_deactivate = p.get("microglial_deactivation_rate", 0.02)
        self.alpha = p.get("alpha_thrombin_TJ", 0.30)
        self.beta = p.get("beta_TNF_microglial", 0.20)
        self.k_TNF_prod = p.get("TNF_production_rate", 0.10)
        self.k_TNF_decay = p.get("TNF_decay_rate", 0.05)
        self.k_IL6_prod = p.get("IL6_production_rate", 0.08)
        self.k_IL6_decay = p.get("IL6_decay_rate", 0.04)

        self._state = BBBModuleState()
        self._history: list[BBBModuleState] = []

    def ode_rhs(
        self,
        t: float,
        y: np.ndarray,
        C5a: float,
        thrombin: float,
        C3a_CNS: float,
        TNFa_external: float = 0.0,
    ) -> np.ndarray:
        """
        Right-hand side of the BBB ODE system.

        Args:
            t: current time (days)
            y: [TJ, P, M, TNF, IL6]
            C5a: complement anaphylatoxin [0,1 normalized]
            thrombin: thrombin concentration [0,1 normalized]
            C3a_CNS: CNS complement C3a [0,1 normalized]
            TNFa_external: external (peripheral) TNF-alpha contribution

        Returns:
            dy/dt as np.ndarray
        """
        TJ = np.clip(y[0], 0, 1)
        P = np.clip(y[1], 0, 1)
        M = np.clip(y[2], 0, 1)
        TNF = max(y[3], 0)
        IL6 = max(y[4], 0)

        # Tight junction integrity
        # Degraded by complement C5a and thrombin-PAR1; repaired intrinsically
        dTJ = (
            -self.k_degrade * (C5a + self.alpha * thrombin) * TJ
            + self.k_repair * (1.0 - TJ)
        )

        # BBB permeability
        # Rises as TJ is lost; cleared slowly
        dP = self.k_perm * (1.0 - TJ) - self.k_clear * P

        # Microglial activation
        # Driven by permeability (plasma proteins entering CNS), CNS complement, and TNF
        # Saturates at 1 (fully activated)
        dM = (
            self.k_activate * P * (C3a_CNS + self.beta * (TNF + TNFa_external)) * (1.0 - M)
            - self.k_deactivate * M
        )

        # CNS TNF-alpha: produced by activated microglia, cleared
        dTNF = self.k_TNF_prod * M - self.k_TNF_decay * TNF

        # CNS IL-6: produced by activated microglia, cleared
        dIL6 = self.k_IL6_prod * M - self.k_IL6_decay * IL6

        return np.array([dTJ, dP, dM, dTNF, dIL6])

    def integrate(
        self,
        t_span: tuple[float, float],
        t_eval: np.ndarray,
        forcing_C5a: callable,
        forcing_thrombin: callable,
        forcing_C3a_CNS: callable,
        initial_state: BBBModuleState | None = None,
        rtol: float = 1e-4,
        atol: float = 1e-6,
    ) -> dict:
        """
        Integrate the BBB ODE system over a time interval.

        Args:
            t_span: (t_start, t_end) in days
            t_eval: times at which to record output
            forcing_*: callables f(t) -> float for each forcing term
            initial_state: initial conditions (defaults to stored state)

        Returns:
            dict of {species: np.ndarray} time series
        """
        y0 = (initial_state or self._state).as_array()

        def rhs(t, y):
            C5a = float(np.clip(forcing_C5a(t), 0, 1))
            thrombin = float(np.clip(forcing_thrombin(t), 0, 1))
            # C3a in CNS scales with permeability (only crosses disrupted BBB)
            P_current = float(np.clip(y[1], 0, 1))
            C3a_CNS = float(np.clip(forcing_C3a_CNS(t), 0, 1)) * P_current
            return self.ode_rhs(t, y, C5a, thrombin, C3a_CNS)

        try:
            sol = solve_ivp(
                rhs,
                t_span,
                y0,
                t_eval=t_eval,
                method="BDF",
                rtol=rtol,
                atol=atol,
                max_step=(t_span[1] - t_span[0]) / max(len(t_eval), 50),
            )

            if sol.success:
                TJ, P, M, TNF, IL6 = sol.y
                self._state = BBBModuleState.from_array(sol.y[:, -1]).clamp()
            else:
                warnings.warn(f"BBBModule integration failed: {sol.message}")
                TJ = y0[0] * np.ones_like(t_eval)
                P = y0[1] * np.ones_like(t_eval)
                M = y0[2] * np.ones_like(t_eval)
                TNF = y0[3] * np.ones_like(t_eval)
                IL6 = y0[4] * np.ones_like(t_eval)

        except Exception as exc:
            warnings.warn(f"BBBModule ODE exception: {exc}")
            TJ = y0[0] * np.ones_like(t_eval)
            P = y0[1] * np.ones_like(t_eval)
            M = y0[2] * np.ones_like(t_eval)
            TNF = y0[3] * np.ones_like(t_eval)
            IL6 = y0[4] * np.ones_like(t_eval)

        return {
            "TJ_integrity":          np.clip(TJ, 0, 1),
            "BBB_permeability":      np.clip(P, 0, 1),
            "microglial_activation": np.clip(M, 0, 1),
            "TNF_CNS":               np.maximum(TNF, 0),
            "IL6_CNS":               np.maximum(IL6, 0),
        }

    def step(self, dt: float, forcing_terms: dict) -> BBBModuleState:
        """
        Advance the module by one time step.

        Args:
            dt: time step in days
            forcing_terms: dict with keys C5a, thrombin, C3a_CNS, TNFa_external

        Returns:
            Updated BBBModuleState
        """
        C5a = float(np.clip(forcing_terms.get("C5a", 0), 0, 1))
        thrombin = float(np.clip(forcing_terms.get("thrombin", 0), 0, 1))
        C3a_CNS = float(np.clip(forcing_terms.get("C3a_CNS", 0), 0, 1))
        TNFa_ext = float(np.clip(forcing_terms.get("TNFa_external", 0), 0, 1))

        t_current = 0.0  # relative time within step
        y0 = self._state.as_array()

        def rhs(t, y):
            return self.ode_rhs(t, y, C5a, thrombin, C3a_CNS * np.clip(y[1], 0, 1), TNFa_ext)

        sol = solve_ivp(rhs, (0, dt), y0, method="RK45", rtol=1e-3, atol=1e-5)
        if sol.success:
            self._state = BBBModuleState.from_array(sol.y[:, -1]).clamp()
        return self._state

    def get_state(self) -> BBBModuleState:
        return self._state

    def reset(self, state: BBBModuleState | None = None):
        self._state = state or BBBModuleState()
        self._history = []


def build_bbb_ode_function(params: dict | None = None):
    """
    Return a bare ODE function compatible with scipy.integrate.solve_ivp,
    for use outside the BBBModule class.

    Args:
        params: parameter dict (defaults to BBB_PARAMS)

    Returns:
        callable(t, y, forcing_interp) -> dy/dt
    """
    module = BBBModule(params)

    def ode_fn(t, y, forcing_interp):
        C5a = float(forcing_interp["C5a_forcing"](t))
        thrombin = float(forcing_interp["thrombin_forcing"](t))
        P_current = float(np.clip(y[1], 0, 1))
        C3a_CNS = float(forcing_interp.get("C3a_CNS_baseline", lambda s: 0)(t)) * P_current
        TNF = float(np.clip(y[3], 0, None))
        return module.ode_rhs(t, y, C5a, thrombin, C3a_CNS, TNFa_external=0.0)

    return ode_fn
