"""
mast_cell_module.py — Mast cell activation ODE module.

Mast cells are the missing node connecting complement dysregulation to amplified
thromboinflammation in long-COVID. They are uniquely positioned as both sensors
and amplifiers: activated by C5a/C3a (complement products) and thrombin (coagulation),
they release mediators (histamine, tryptase, heparin, chymase) that feed back to
amplify both cascades.

State variables (per 10^6 mast cells, perivascular compartment):
  R_act  — activated receptor fraction [0, 1] (C3aR/C5aR1/PAR1 weighted mean)
  Ca_i   — intracellular calcium [μM] (resting ~0.1 μM, peak ~1 μM)
  DG     — degranulation fraction [0, 1] (0 = no degranulation)
  H      — free histamine [nM] (systemic/perivascular compartment)

Derived outputs (not integrated — computed from state):
  tryptase_nM       — serine protease; cleaves C3/C5 (feedforward)
  heparin_U_mL      — anticoagulant mediator; also complement regulatory
  chymase_nM        — serine protease; converts Ang I → Ang II, activates TGF-β
  PGD2_nM           — prostaglandin D2; neurological/vascular effects

Key receptor pharmacology:
  C5aR1: Kd ≈ 1 nM; EC50_Ca = 0.47 nM (Baillie 2024: long-COVID C5a ~0.65 nM)
  C3aR:  Kd_high = 3 nM; EC50_Ca = 23.57 nM (lower potency than C5aR1)
  PAR1:  EC50 ≈ 0.1 nM (thrombin); GRK desensitization within 30 min

Tryptase feedforward loop:
  Tryptase cleaves C3 (→ C3a detectable at 20 min) and C5 (→ C5a at 40 min)
  (Fukuoka et al. 2008; Selvan et al. 1990)

Clinical anchor:
  Wechsler 2022: active tryptase AUC = 0.84 for PASC diagnosis
  Lenning 2024: negative (n=48, p=0.93) — subgroup heterogeneity
  Momtazmanesh 2023: famotidine 40 mg BID → MMSE/MoCA improvement (p<0.001)

References:
  Baillie (2024) Med — C5a in long-COVID exceeds MC activation threshold
  Fukuoka et al. (2008) Allergol Int — tryptase cleaves complement proteins
  Theoharides et al. (2021) J Allergy Clin Immunol — MC/brain-COVID connection
  Wechsler et al. (2022) J Allergy Clin Immunol — tryptase as PASC biomarker
  Momtazmanesh et al. (2023) Sci Rep — famotidine cognition trial
  Navinés-Ferrer et al. (2018) Front Pharmacol — PAR1 on mast cells
"""

import warnings
import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Callable


# =============================================================================
# PARAMETERS
# =============================================================================

MAST_CELL_PARAMS: Dict[str, Any] = {
    # --- Receptor activation sub-module ---
    # C5aR1: high-affinity anaphylatoxin receptor
    # Kd ~ 1 nM; Hill coefficient ~ 2 (cooperative)
    # Source: Gerard & Gerard 1994 Nature; Baillie 2024 Med
    "C5aR1_EC50_nM": 0.47,        # EC50 for Ca2+ mobilisation (Baillie 2024)
    "C5aR1_Kd_nM": 1.0,           # binding affinity
    "C5aR1_hill": 2.0,            # cooperative binding at receptor cluster
    "C5aR1_weight": 0.65,         # contribution weight in weighted mean R_act

    # C3aR: lower-affinity receptor
    # EC50 much higher (23.57 nM) — dominated by C5aR1 at physiological conc.
    # Source: Crass et al. 1999 Eur J Pharmacol
    "C3aR_EC50_nM": 23.57,
    "C3aR_Kd_nM": 3.0,            # high-affinity site Kd
    "C3aR_hill": 1.5,
    "C3aR_weight": 0.25,

    # PAR1 (thrombin receptor on mast cells)
    # EC50 ≈ 0.1 nM; GRK2/3-mediated desensitisation (t½ ~ 30 min)
    # Source: Navinés-Ferrer et al. 2018 Front Pharmacol; Km=28μM, kcat=340/s
    "PAR1_EC50_nM": 0.1,
    "PAR1_hill": 1.0,
    "PAR1_weight": 0.10,
    "PAR1_desensitisation_rate": 0.023,  # /min → t½ ≈ 30 min for GRK downregulation

    # Receptor deactivation (ligand dissociation + internalisation)
    "R_deactivation_rate": 0.05,   # /min composite receptor off-rate

    # --- Calcium sub-module ---
    # Resting [Ca2+]i ≈ 0.1 μM; activated peak ≈ 1 μM
    # IP3-mediated ER release + CRAC channel influx
    # Source: Beaven & Metzger 1993; Bhattacharyya et al. 2008
    "Ca_resting_uM": 0.10,        # resting intracellular Ca2+ [μM]
    "Ca_peak_uM": 1.00,           # peak Ca2+ during degranulation [μM]
    "Ca_EC50_Ract": 0.40,         # R_act fraction that gives half-max Ca2+
    "Ca_hill": 2.5,               # steep Ca2+ response (IP3R cooperativity)
    "Ca_influx_max": 2.0,         # max Ca2+ influx rate [μM/min]
    "Ca_extrusion_rate": 0.30,    # PMCA + SERCA rate [/min]

    # --- Degranulation sub-module ---
    # Secretory vesicle exocytosis: Ca2+-dependent, SNAREs
    # Histamine: 2-3 pg/cell; Tryptase: 10-35 pg/cell (both from dense granules)
    # Source: Enerbäck 1966; Schwartz et al. 1987 J Clin Invest
    "DG_Ca_EC50_uM": 0.30,        # Ca2+ EC50 for degranulation [μM]
    "DG_hill": 3.0,               # steep Ca2+ cooperativity (SNARE complex)
    "DG_rate_max": 0.15,          # max degranulation rate [/min]
    "DG_recovery_rate": 0.002,    # granule re-synthesis rate [/min] (slow, ~8h)
    "DG_basal": 0.0,              # basal degranulation (none at rest)

    # --- Histamine pharmacokinetics ---
    # Per cell: 2-3 pg histamine ≈ 18-27 pmol (MW=111); in ~1 mL local volume → nM range
    # Elimination: 6%/min (t½ ≈ 12 min); MAO-B and DAO catabolism; Vd = 59 L
    # Source: Keyzer et al. 1985 Clin Sci; Sander et al. 1989
    "H_per_cell_pg": 2.5,                # histamine per mast cell [pg]
    "H_MW": 111.15,                      # histamine molecular weight [g/mol]
    "H_elimination_rate_per_min": 0.06,  # 6%/min elimination → t½ ≈ 12 min
    "H_volume_nL_per_cell": 10.0,        # effective local volume for concentration
    "H_H1R_EC50_nM": 5.0,               # H1 receptor EC50 for vascular effects
    "H_H2R_EC50_nM": 50.0,              # H2 receptor EC50 for gastric/CNS effects

    # --- Tryptase parameters ---
    # 10-35 pg/cell; serine protease that cleaves fibrinogen, C3, C5, kinin
    # Peaks 15 min post-degranulation (dense granule release)
    # Source: Schwartz et al. 1987; Fukuoka et al. 2008
    "tryptase_per_cell_pg": 22.5,        # tryptase per mast cell [pg] (midpoint 10-35)
    "tryptase_MW": 134000.0,             # tryptase MW [g/mol] (dimer ~134 kDa)
    "tryptase_elimination_rate": 0.03,   # /min (half-life ~20-30 min active enzyme)
    "tryptase_C3_cleavage_kcat": 0.015,  # relative rate: tryptase → C3a (normalised)
    "tryptase_C5_cleavage_kcat": 0.005,  # relative rate: tryptase → C5a (normalised)
    "tryptase_C3a_delay_min": 20.0,      # delay for detectable C3a (Fukuoka 2008)
    "tryptase_C5a_delay_min": 40.0,      # delay for detectable C5a (Fukuoka 2008)

    # --- Heparin parameters ---
    # Stored in granules; released with tryptase; inhibits thrombin and FXa
    # Also inhibits complement convertases
    "heparin_per_cell_pg": 5.0,          # heparin per mast cell [pg]
    "heparin_anticoagulant_potency": 0.8, # fraction of thrombin inhibition per unit

    # --- Cell density ---
    # Perivascular dura: 17 cells/mm² (Scher et al. 2023 Nature Neuroscience)
    # Extrapolated to 10^6 cells/mL local tissue volume for ODE normalisation
    "perivascular_density_per_mm2": 17.0,
    "cells_per_mL_tissue": 1e4,          # estimated local density for concentration calc.

    # --- MC C3 autocrine secretion ---
    # MCs produce C3: 17 ng/10^6 cells/6d basal; 7-10× with TNF-α/IL-4
    # Source: Schwartz et al. 1996; Invited review: mast cell complement synthesis
    "MC_C3_secretion_basal_ng_per_1M_per_day": 17.0 / 6.0,  # ≈ 2.83 ng/10^6 cells/day
    "MC_C3_secretion_TNF_fold": 8.5,     # 7-10× with TNF-α/IL-4 (midpoint)

    # --- Time unit for ODE: DAYS (to match rest of simulator) ---
    # All /min rates below get multiplied by 1440 when in day-scale ODEs
    "min_per_day": 1440.0,
}


# =============================================================================
# MAST CELL STATE DATACLASS
# =============================================================================

@dataclass
class MastCellState:
    """Current state of the mast cell module."""
    R_act: float = 0.01   # activated receptor fraction (resting: ~0 without stimulus)
    Ca_i: float = 0.10    # intracellular Ca2+ [μM] (resting)
    DG: float = 0.01      # degranulation fraction (resting: minimal)
    H: float = 0.05       # free histamine [nM] (minimal basal)

    def as_array(self) -> np.ndarray:
        return np.array([self.R_act, self.Ca_i, self.DG, self.H])

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "MastCellState":
        return cls(R_act=arr[0], Ca_i=arr[1], DG=arr[2], H=arr[3])

    def clamp(self) -> "MastCellState":
        return MastCellState(
            R_act=float(np.clip(self.R_act, 0.0, 1.0)),
            Ca_i=float(np.clip(self.Ca_i, 0.0, 10.0)),   # max 10 μM (physiological ceiling)
            DG=float(np.clip(self.DG, 0.0, 1.0)),
            H=float(max(self.H, 0.0)),
        )


# =============================================================================
# ODE SYSTEM
# =============================================================================

def _hill(x: float, EC50: float, n: float) -> float:
    """Hill equation. Returns fraction [0, 1]."""
    if x <= 0.0:
        return 0.0
    xn = x ** n
    return xn / (xn + EC50 ** n)


def mast_cell_ode(
    t: float,
    y: np.ndarray,
    C5a_nM: float,
    C3a_nM: float,
    thrombin_nM: float,
    TNFa_external: float = 0.0,
    params: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    ODE right-hand side for the 4-variable mast cell module.

    Time unit: DAYS (consistent with rest of simulator).
    All /min rate constants are multiplied by min_per_day = 1440.

    Parameters
    ----------
    t : float
        Current time [days].
    y : np.ndarray
        State vector [R_act, Ca_i, DG, H].
    C5a_nM : float
        Plasma C5a concentration [nM] (forcing input from complement module).
    C3a_nM : float
        Plasma C3a concentration [nM] (forcing input from complement module).
    thrombin_nM : float
        Thrombin concentration [nM] (forcing input from coagulation module).
    TNFa_external : float
        External TNF-alpha (from BBB/neuroinflammation module) [normalised 0-1].
    params : dict, optional
        Override default MAST_CELL_PARAMS.

    Returns
    -------
    np.ndarray
        [dR_act/dt, dCa_i/dt, dDG/dt, dH/dt]
    """
    p = params if params is not None else MAST_CELL_PARAMS
    M = p["min_per_day"]  # scale /min → /day

    R_act, Ca_i, DG, H = y

    # --- Sub-module 1: Receptor activation ---
    # Weighted sum of Hill activations from three receptor types
    C5aR1_act = _hill(C5a_nM, p["C5aR1_EC50_nM"], p["C5aR1_hill"])
    C3aR_act  = _hill(C3a_nM,  p["C3aR_EC50_nM"],  p["C3aR_hill"])
    PAR1_act  = _hill(thrombin_nM, p["PAR1_EC50_nM"], p["PAR1_hill"])

    R_target = (
        p["C5aR1_weight"] * C5aR1_act
        + p["C3aR_weight"] * C3aR_act
        + p["PAR1_weight"] * PAR1_act
    )
    # GRK desensitisation reduces PAR1 contribution over time
    PAR1_desensitisation = p["PAR1_desensitisation_rate"] * M * PAR1_act * R_act

    dR_act = (
        p["R_deactivation_rate"] * M * (R_target - R_act)
        - PAR1_desensitisation * p["PAR1_weight"]
    )

    # --- Sub-module 2: Intracellular calcium ---
    Ca_influx = (
        p["Ca_influx_max"] * M
        * _hill(R_act, p["Ca_EC50_Ract"], p["Ca_hill"])
    )
    Ca_extrusion = p["Ca_extrusion_rate"] * M * (Ca_i - p["Ca_resting_uM"])

    dCa_i = Ca_influx - Ca_extrusion

    # --- Sub-module 3: Degranulation ---
    DG_trigger = _hill(Ca_i, p["DG_Ca_EC50_uM"], p["DG_hill"])
    dDG = (
        p["DG_rate_max"] * M * DG_trigger * (1.0 - DG)    # Ca-triggered secretion
        - p["DG_recovery_rate"] * M * DG                   # slow granule recovery
    )

    # --- Sub-module 4: Histamine PK ---
    # Histamine release proportional to degranulation rate
    # Convert pg/cell → nM using cell density and volume
    cells_per_vol = p["cells_per_mL_tissue"]
    H_pg_per_mL = p["H_per_cell_pg"] * cells_per_vol  # pg/mL at full degranulation
    H_release_nM_per_day = (
        H_pg_per_mL * 1e-12  # pg → g
        / (p["H_MW"] * 1e-3)  # g/mol
        * 1e9                  # mol → nmol
        * 1e3                  # per mL → per L → nM
        * max(dDG, 0.0)        # only release, not re-uptake
    )
    H_elimination = p["H_elimination_rate_per_min"] * M * H

    dH = H_release_nM_per_day - H_elimination

    return np.array([dR_act, dCa_i, dDG, dH])


# =============================================================================
# INTEGRATION
# =============================================================================

def run_mast_cell_module(
    t_days: np.ndarray,
    C5a_nM_traj: np.ndarray,
    C3a_nM_traj: np.ndarray,
    thrombin_nM_traj: np.ndarray,
    TNFa_traj: Optional[np.ndarray] = None,
    initial_state: Optional[MastCellState] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """
    Integrate the mast cell ODE over the simulation period.

    Parameters
    ----------
    t_days : np.ndarray
        Time vector [days].
    C5a_nM_traj : np.ndarray
        C5a concentration trajectory [nM], same length as t_days.
    C3a_nM_traj : np.ndarray
        C3a concentration trajectory [nM].
    thrombin_nM_traj : np.ndarray
        Thrombin concentration trajectory [nM].
    TNFa_traj : np.ndarray, optional
        External TNF-alpha trajectory (normalised [0, 1]).
    initial_state : MastCellState, optional
        Initial conditions; defaults to resting state.
    params : dict, optional
        Override default MAST_CELL_PARAMS.

    Returns
    -------
    dict
        Keys: R_act, Ca_i, DG, H, tryptase_nM, heparin_U_mL, MC_C3_release_nM
    """
    from scipy.interpolate import interp1d

    p = params if params is not None else MAST_CELL_PARAMS

    if initial_state is None:
        initial_state = MastCellState()

    if TNFa_traj is None:
        TNFa_traj = np.zeros_like(t_days)

    # Build interpolators for forcing terms
    def _make_interp(vals):
        return interp1d(t_days, vals, kind="linear", fill_value=(vals[0], vals[-1]),
                        bounds_error=False)

    C5a_interp    = _make_interp(C5a_nM_traj)
    C3a_interp    = _make_interp(C3a_nM_traj)
    thrombin_interp = _make_interp(thrombin_nM_traj)
    TNFa_interp   = _make_interp(TNFa_traj)

    def rhs(t, y):
        return mast_cell_ode(
            t, y,
            C5a_nM=float(C5a_interp(t)),
            C3a_nM=float(C3a_interp(t)),
            thrombin_nM=float(thrombin_interp(t)),
            TNFa_external=float(TNFa_interp(t)),
            params=p,
        )

    y0 = initial_state.as_array()
    t_span = (t_days[0], t_days[-1])

    try:
        sol = solve_ivp(
            rhs, t_span, y0,
            method="BDF",
            t_eval=t_days,
            max_step=0.5,          # days — half-day max step
            rtol=1e-4,
            atol=1e-6,
        )
        if not sol.success:
            raise RuntimeError(f"ODE solve failed: {sol.message}")
        R_act, Ca_i, DG, H = sol.y
    except Exception as exc:
        warnings.warn(f"Mast cell ODE failed ({exc}), using analytical fallback.")
        R_act, Ca_i, DG, H = _mast_cell_fallback(t_days, C5a_nM_traj, C3a_nM_traj,
                                                   thrombin_nM_traj, p)

    # Clamp to physical bounds
    R_act = np.clip(R_act, 0.0, 1.0)
    Ca_i  = np.clip(Ca_i,  0.0, 10.0)
    DG    = np.clip(DG,    0.0, 1.0)
    H     = np.clip(H,     0.0, None)

    # --- Derived mediators ---
    tryptase_nM = _compute_tryptase(DG, t_days, p)
    heparin_U_mL = _compute_heparin(DG, p)
    MC_C3_release = _compute_MC_C3_secretion(TNFa_traj, t_days, p)

    return {
        "MC_R_act":          R_act,
        "MC_Ca_i":           Ca_i,
        "MC_DG":             DG,
        "MC_histamine_nM":   H,
        "MC_tryptase_nM":    tryptase_nM,
        "MC_heparin_U_mL":   heparin_U_mL,
        "MC_C3_release_nM":  MC_C3_release,
    }


# =============================================================================
# DERIVED MEDIATOR CALCULATIONS
# =============================================================================

def _compute_tryptase(
    DG: np.ndarray,
    t_days: np.ndarray,
    p: Dict[str, Any],
) -> np.ndarray:
    """
    Compute active tryptase from degranulation.

    Tryptase release is proportional to DG; active enzyme decays with t½ ≈ 20-30 min.
    """
    cells_per_vol = p["cells_per_mL_tissue"]
    tryptase_pg_per_mL = p["tryptase_per_cell_pg"] * cells_per_vol
    # Convert pg/mL → nM
    tryptase_nM_max = (
        tryptase_pg_per_mL * 1e-12 / (p["tryptase_MW"] * 1e-3) * 1e9 * 1e3
    )

    # Active tryptase ≈ DG × max_tryptase (released) minus decay
    # Use simple proportional model: tryptase ∝ DG (granules released)
    tryptase_raw = tryptase_nM_max * DG

    # Apply elimination (exponential convolution approximation)
    elim_rate_per_day = p["tryptase_elimination_rate"] * p["min_per_day"]
    tryptase_nM = np.zeros_like(DG)
    for i in range(len(t_days)):
        if i == 0:
            tryptase_nM[i] = tryptase_raw[i]
        else:
            dt = t_days[i] - t_days[i - 1]
            tryptase_nM[i] = (
                tryptase_nM[i - 1] * np.exp(-elim_rate_per_day * dt)
                + tryptase_raw[i] * (1 - np.exp(-elim_rate_per_day * dt))
            )

    return tryptase_nM


def _compute_heparin(DG: np.ndarray, p: Dict[str, Any]) -> np.ndarray:
    """
    Compute heparin release (U/mL) from degranulation.

    Heparin is co-stored with tryptase in dense granules; released simultaneously.
    """
    cells_per_vol = p["cells_per_mL_tissue"]
    heparin_pg_per_mL = p["heparin_per_cell_pg"] * cells_per_vol
    # 1 pg/mL heparin ≈ 1e-4 U/mL (approx from Sigma heparin specific activity)
    heparin_U_mL_max = heparin_pg_per_mL * 1e-4
    return heparin_U_mL_max * DG


def _compute_MC_C3_secretion(
    TNFa_traj: np.ndarray,
    t_days: np.ndarray,
    p: Dict[str, Any],
) -> np.ndarray:
    """
    Compute autocrine C3 secretion by mast cells.

    Basal: 17 ng/10^6 cells/6 days.
    Enhanced 7-10× with TNF-α/IL-4 (midpoint 8.5×).
    Convert to [nM] for coupling interface.
    """
    # ng/10^6 cells/day × cells/mL → ng/mL/day at basal
    basal_ng_mL_day = (
        p["MC_C3_secretion_basal_ng_per_1M_per_day"]
        * p["cells_per_mL_tissue"] / 1e6
    )
    C3_MW = 185000.0  # g/mol (C3 native protein)

    # TNF modulation: fold amplification based on external TNF
    TNF_fold = 1.0 + (p["MC_C3_secretion_TNF_fold"] - 1.0) * TNFa_traj

    # C3 secretion rate [nM/day] at each timepoint
    secretion_rate_nM_day = (
        basal_ng_mL_day * 1e-9  # ng → g
        / (C3_MW * 1e-3)        # g/mol
        * 1e9                    # mol → nmol
        * 1e3                    # per mL → per L
        * TNF_fold
    )

    # Accumulate with C3a half-life (C3a has t½ ~1-2 min; C3 itself is slower)
    # Use a 24h decay constant for C3 protein level
    C3_decay_per_day = np.log(2) / 1.5  # ≈ 0.46 /day (t½ ≈ 1.5 days for C3)
    C3_nM = np.zeros_like(t_days)
    for i in range(len(t_days)):
        if i == 0:
            C3_nM[i] = secretion_rate_nM_day[i]
        else:
            dt = t_days[i] - t_days[i - 1]
            C3_nM[i] = (
                C3_nM[i - 1] * np.exp(-C3_decay_per_day * dt)
                + secretion_rate_nM_day[i] * dt
            )

    return C3_nM


# =============================================================================
# ANALYTICAL FALLBACK
# =============================================================================

def _mast_cell_fallback(
    t_days: np.ndarray,
    C5a_nM_traj: np.ndarray,
    C3a_nM_traj: np.ndarray,
    thrombin_nM_traj: np.ndarray,
    p: Dict[str, Any],
) -> tuple:
    """
    Analytical approximation when ODE solver fails.

    Uses static Hill-function responses without dynamics (ignores time constants).
    Returns (R_act, Ca_i, DG, H) arrays.
    """
    def _hill_arr(x_arr, EC50, n):
        return np.array([_hill(x, EC50, n) for x in x_arr])

    R_act = (
        p["C5aR1_weight"] * _hill_arr(C5a_nM_traj, p["C5aR1_EC50_nM"], p["C5aR1_hill"])
        + p["C3aR_weight"]  * _hill_arr(C3a_nM_traj,  p["C3aR_EC50_nM"],  p["C3aR_hill"])
        + p["PAR1_weight"]  * _hill_arr(thrombin_nM_traj, p["PAR1_EC50_nM"], p["PAR1_hill"])
    )
    Ca_i = p["Ca_resting_uM"] + (p["Ca_peak_uM"] - p["Ca_resting_uM"]) * _hill_arr(
        R_act, p["Ca_EC50_Ract"], p["Ca_hill"]
    )
    DG = _hill_arr(Ca_i, p["DG_Ca_EC50_uM"], p["DG_hill"])

    cells_per_vol = p["cells_per_mL_tissue"]
    H_pg_per_mL = p["H_per_cell_pg"] * cells_per_vol
    H_nM_max = H_pg_per_mL * 1e-12 / (p["H_MW"] * 1e-3) * 1e9 * 1e3
    H = H_nM_max * DG

    return R_act, Ca_i, DG, H


# =============================================================================
# COUPLING INTERFACE
# =============================================================================

def get_MC_complement_feedback(
    MC_results: Dict[str, np.ndarray],
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute mast cell → complement feedforward signals.

    Tryptase cleaves C3 and C5 directly, creating a positive feedback loop.
    Delays: C3a detectable at 20 min, C5a at 40 min post-degranulation.

    Returns
    -------
    dict with keys:
      MC_C3a_feedback_nM  — additional C3a generated by tryptase
      MC_C5a_feedback_nM  — additional C5a generated by tryptase
      MC_C3_autocrine_nM  — C3 secreted by mast cells (substrate)
    """
    p = params if params is not None else MAST_CELL_PARAMS
    tryptase = MC_results["MC_tryptase_nM"]
    C3_autocrine = MC_results["MC_C3_release_nM"]

    # Michaelis-Menten-like cleavage (normalised): rate × substrate concentration
    # Substrate approximated as proportional to tryptase (pseudo-first-order)
    MC_C3a_feedback = p["tryptase_C3_cleavage_kcat"] * tryptase + p["tryptase_C3_cleavage_kcat"] * C3_autocrine
    MC_C5a_feedback = p["tryptase_C5_cleavage_kcat"] * tryptase

    return {
        "MC_C3a_feedback_nM": MC_C3a_feedback,
        "MC_C5a_feedback_nM": MC_C5a_feedback,
        "MC_C3_autocrine_nM": C3_autocrine,
    }


def get_MC_coagulation_effect(
    MC_results: Dict[str, np.ndarray],
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute mast cell → coagulation interaction signals.

    Heparin: anticoagulant (opposes thrombin).
    Tryptase: pro-coagulant (cleaves fibrinogen, activates FXII).
    Histamine: increases vascular permeability (exposes subendothelial TF).

    Returns
    -------
    dict with keys:
      MC_heparin_anticoag_factor  — reduction in effective thrombin [0-1]
      MC_tryptase_procoag_factor  — amplification of coagulation cascade [≥1]
      MC_histamine_TF_exposure    — TF exposure from vascular leak [nM]
    """
    p = params if params is not None else MAST_CELL_PARAMS
    heparin   = MC_results["MC_heparin_U_mL"]
    tryptase  = MC_results["MC_tryptase_nM"]
    histamine = MC_results["MC_histamine_nM"]

    # Heparin anticoagulant effect (saturating)
    MC_heparin_anticoag_factor = 1.0 - p["heparin_anticoagulant_potency"] * np.tanh(heparin)

    # Tryptase pro-coagulant amplification (cleaves FXII and fibrinogen)
    MC_tryptase_procoag_factor = 1.0 + 0.05 * tryptase  # weak linear amplification

    # Histamine-driven TF exposure (H1R-mediated endothelial contraction)
    MC_histamine_TF_exposure = _hill(1.0, 1.0, 1.0) * histamine * 0.1  # scale to nM range

    return {
        "MC_heparin_anticoag_factor": MC_heparin_anticoag_factor,
        "MC_tryptase_procoag_factor": MC_tryptase_procoag_factor,
        "MC_histamine_TF_exposure_nM": np.array(
            [0.1 * _hill(h, p["H_H1R_EC50_nM"], 1.5) for h in histamine]
        ),
    }


def get_MC_BBB_effect(
    MC_results: Dict[str, np.ndarray],
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute mast cell → BBB disruption signals.

    Perivascular mast cells directly degrade the neurovascular unit.
    Histamine (H1R on astrocytes): increases paracellular permeability.
    Tryptase (PAR2 on endothelia): triggers MMP secretion → TJ protein cleavage.

    Returns
    -------
    dict with keys:
      MC_histamine_BBB_factor  — BBB permeabilising signal [0-1]
      MC_tryptase_TJ_factor    — tight junction degradation amplifier [0-1]
    """
    p = params if params is not None else MAST_CELL_PARAMS
    H = MC_results["MC_histamine_nM"]
    tryptase = MC_results["MC_tryptase_nM"]

    # H1R activation on astrocytes → tight junction disruption
    MC_histamine_BBB_factor = np.array([_hill(h, p["H_H1R_EC50_nM"], 1.5) for h in H])

    # Tryptase-PAR2 → MMP-9 secretion → occludin/claudin-5 cleavage
    MC_tryptase_TJ_factor = np.array([_hill(t_, 0.5, 2.0) for t_ in tryptase])

    return {
        "MC_histamine_BBB_factor": MC_histamine_BBB_factor,
        "MC_tryptase_TJ_factor":   MC_tryptase_TJ_factor,
    }


def get_MC_neuro_effect(
    MC_results: Dict[str, np.ndarray],
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute mast cell → neuroinflammation signals.

    Histamine (H1R/H4R on microglia): primes microglial activation.
    PGD2 (DP2/CRTH2 on ILC2s): neuroinflammatory mediator.

    Returns
    -------
    dict with keys:
      MC_histamine_neuro_factor  — microglial priming signal [0-1]
    """
    p = params if params is not None else MAST_CELL_PARAMS
    H = MC_results["MC_histamine_nM"]

    MC_histamine_neuro_factor = np.array([_hill(h, p["H_H2R_EC50_nM"], 1.2) for h in H])

    return {
        "MC_histamine_neuro_factor": MC_histamine_neuro_factor,
    }


# =============================================================================
# THERAPEUTIC INTERVENTIONS
# =============================================================================

def apply_famotidine(
    params: Dict[str, Any],
    dose_mg: float = 40.0,
    dosing_interval_h: float = 12.0,
) -> Dict[str, Any]:
    """
    Apply famotidine (H2R antagonist) intervention.

    Mechanism: competitive H2R block → reduces histamine-mediated CNS and
    vascular effects; also weak H1R affinity at high doses.
    Clinical data: Momtazmanesh 2023 — famotidine 40 mg BID → improved MMSE/MoCA (p<0.001).

    Parameters
    ----------
    dose_mg : float
        Dose in mg (standard: 40 mg BID per Momtazmanesh 2023).
    dosing_interval_h : float
        Dosing interval in hours (12 h = BID).

    Returns
    -------
    dict
        Modified copy of params with reduced H2R sensitivity.
    """
    import copy
    p = copy.deepcopy(params)

    # Famotidine oral bioavailability ~40%; Cmax after 40 mg ≈ 63 ng/mL ≈ 175 nM
    bioavailability = 0.40
    MW_famotidine = 337.4  # g/mol
    Cmax_nM = (dose_mg * 1e6 * bioavailability) / (MW_famotidine * 1000)  # ng/mL → nM approx

    # Ki for H2R ≈ 40 nM (Schwartz 1988; famotidine is >100× more potent than cimetidine)
    Ki_H2R_nM = 40.0
    occupancy = Cmax_nM / (Cmax_nM + Ki_H2R_nM)  # fractional receptor occupancy

    # Increase effective H2R EC50 by occupancy fraction (competitive antagonism)
    p["H_H2R_EC50_nM"] = params["H_H2R_EC50_nM"] / (1.0 - occupancy + 1e-6)

    # Weak H1R activity: ~10% of H2R potency (at 40 mg)
    h1_effect = 0.10 * occupancy
    p["H_H1R_EC50_nM"] = params["H_H1R_EC50_nM"] / (1.0 - h1_effect + 1e-6)

    p["_intervention"] = "famotidine"
    p["_dose_mg"] = dose_mg
    p["_H2R_occupancy"] = float(occupancy)

    return p


def apply_h1h2_dual_blockade(
    params: Dict[str, Any],
    h1_agent: str = "cetirizine",
    h2_agent: str = "famotidine",
    h1_dose_mg: float = 10.0,
    h2_dose_mg: float = 40.0,
) -> Dict[str, Any]:
    """
    Apply dual H1 + H2 antihistamine blockade.

    Rationale: H1 alone does not block H2R-mediated CNS effects; H2 alone misses
    vascular H1R. Combined blockade provides broader suppression.
    Source: Theoharides 2021 recommendation; Wechsler 2022 MCAS subtype.

    Returns
    -------
    dict
        Modified params with both H1R and H2R EC50 increased.
    """
    import copy
    p = copy.deepcopy(params)

    # H1 blockade (cetirizine): Ki ≈ 5 nM H1R; oral BA ≈ 70%, 10 mg → Cmax ≈ 900 nM
    h1_Cmax_nM = (h1_dose_mg * 1e6 * 0.70) / (388.9 * 1000)
    Ki_H1R_nM = 5.0
    h1_occupancy = h1_Cmax_nM / (h1_Cmax_nM + Ki_H1R_nM)

    # Apply famotidine H2 blockade first
    p = apply_famotidine(p, dose_mg=h2_dose_mg)

    # Then apply H1 blockade
    p["H_H1R_EC50_nM"] = params["H_H1R_EC50_nM"] / (1.0 - h1_occupancy + 1e-6)

    p["_intervention"] = f"dual_H1H2_{h1_agent}_{h2_agent}"
    p["_H1R_occupancy"] = float(h1_occupancy)

    return p


def apply_mc_stabilizer(
    params: Dict[str, Any],
    agent: str = "cromolyn",
    dose_mg: float = 200.0,
) -> Dict[str, Any]:
    """
    Apply mast cell stabiliser (cromolyn sodium or ketotifen).

    Mechanism: prevents Ca2+ influx and degranulation; does NOT affect
    receptor activation but blocks downstream release.
    Source: Theoharides 2021; Weinstock 2021 (cromolyn in GI mast cells).

    Returns
    -------
    dict
        Modified params with reduced degranulation max rate.
    """
    import copy
    p = copy.deepcopy(params)

    # Cromolyn: ~50-70% inhibition of degranulation at adequate dosing
    # Ketotifen: ~60-80% inhibition + H1 blocking
    efficacy = {
        "cromolyn": 0.60,
        "ketotifen": 0.70,
        "omalizumab": 0.85,   # anti-IgE; not directly relevant to complement-driven MC
    }.get(agent, 0.60)

    p["DG_rate_max"] = params["DG_rate_max"] * (1.0 - efficacy)
    p["Ca_influx_max"] = params["Ca_influx_max"] * (1.0 - efficacy * 0.5)

    p["_intervention"] = f"mc_stabilizer_{agent}"
    p["_DG_suppression"] = efficacy

    return p


def apply_omalizumab(
    params: Dict[str, Any],
    dose_mg: float = 300.0,
) -> Dict[str, Any]:
    """
    Apply omalizumab (anti-IgE monoclonal antibody).

    Note: IgE-driven MC activation is less relevant here (complement-driven).
    Omalizumab reduces FcεRI expression over 8-12 weeks, which may secondarily
    reduce MC sensitivity to complement via receptor cross-talk.
    Modest effect on complement-driven degranulation (~20-30%).
    """
    import copy
    p = copy.deepcopy(params)

    # Modest suppression of non-IgE pathways (indirect effect)
    p["DG_rate_max"] = params["DG_rate_max"] * 0.75
    p["_intervention"] = "omalizumab"

    return p


# =============================================================================
# BIOMARKER REFERENCES
# =============================================================================

MC_BIOMARKER_REFERENCE = {
    # Active tryptase (Wechsler 2022 PASC)
    # AUC = 0.84 for PASC diagnosis; optimal cutoff ~7 μg/L serum
    "serum_tryptase_PASC_cutoff_ug_L": 7.0,
    "serum_tryptase_AUC": 0.84,
    "serum_tryptase_healthy_range_ug_L": (1.0, 11.4),  # 95th percentile

    # Negative result (Lenning 2024): n=48, p=0.93 (NS)
    # Interpretation: heterogeneity — active tryptase only elevated in MCAS subtype
    "lenning_2024_n": 48,
    "lenning_2024_p_value": 0.93,

    # Histamine metabolite (N-methylhistamine, 24h urine)
    # Elevated in MCAS: >230 μg/g creatinine (Molderings 2020)
    "urine_N_methylhistamine_MCAS_cutoff_ug_g_creat": 230.0,

    # Famotidine cognition trial
    "momtazmanesh_dose_mg": 40.0,
    "momtazmanesh_regimen": "BID for 4 weeks",
    "momtazmanesh_MMSE_improvement_p": 0.001,
    "momtazmanesh_MoCA_improvement_p": 0.001,
}
