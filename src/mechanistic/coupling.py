"""
coupling.py — Inter-module coupling equations.

Defines how complement, coagulation, BBB, and neuroinflammation modules
exchange signals. The coupling topology implements the self-reinforcing
thromboinflammatory cycle identified in Cervia-Hasler et al. (Science, 2024).

Coupling topology:
  Complement C5a ──→ BBB permeability ↑ (endothelial activation)
  Complement MAC ──→ TF expression ↑ (coagulation amplification)
  Thrombin ──→ C3/C5 cleavage (complement bypass activation)
  Thrombin ──→ PAR1 on endothelium ──→ BBB permeability ↑
  BBB permeability ──→ plasma proteins in CNS ──→ neuroinflammation
  Microglial cytokines (TNF) ──→ further BBB damage (positive feedback)
"""

import numpy as np


# Coupling coefficients (agent: modify these to adjust feedback strength)
COUPLING = {
    # Complement → Coagulation
    "C5a_to_TF_amplification": 0.15,    # C5a upregulates endothelial TF expression
    "MAC_to_TF_amplification": 0.10,    # MAC (C5b-9) → endothelial activation → TF

    # Coagulation → Complement (bypass activation)
    "thrombin_C3_cleavage": 0.02,        # thrombin directly cleaves C3 (Amara 2010; Ye 2022)
    "thrombin_C5_cleavage": 0.01,        # thrombin directly cleaves C5

    # Complement + Coagulation → BBB
    "C5a_to_BBB": 1.0,                  # primary coupling (C5a → TJ degradation)
    "thrombin_to_BBB": 0.30,            # thrombin-PAR1 → BBB disruption

    # BBB → Neuroinflammation
    "BBB_to_CNS_flux": 0.30,            # fraction of plasma proteins crossing disrupted BBB
    "BBB_to_microglial_activation": 1.0, # BBB permeability → microglial activation

    # Neuroinflammation → BBB (positive feedback)
    "TNF_CNS_to_BBB": 0.20,             # CNS TNF → further TJ degradation
    "IL6_CNS_to_BBB": 0.10,             # CNS IL-6 → BBB disruption

    # Coagulation → Endothelial markers
    "thrombin_to_vWF": 0.5,             # thrombin stimulates vWF release
    "MAC_to_ICAM1": 0.4,                # MAC → ICAM-1 upregulation
}


def complement_to_coagulation_signal(
    C5a: np.ndarray,
    TCC: np.ndarray,
) -> dict:
    """
    Compute coagulation amplification signals from complement outputs.

    Returns dict of additional TF-equivalent signals for the coagulation module.
    """
    # C5a and MAC upregulate endothelial tissue factor expression
    TF_additional_pM = (
        COUPLING["C5a_to_TF_amplification"] * C5a / np.max(np.abs(C5a) + 1e-8)
        + COUPLING["MAC_to_TF_amplification"] * TCC
    ) * 10.0  # scale to pM range

    return {
        "TF_complement_amplification": np.clip(TF_additional_pM, 0, 25),  # cap at 25 pM additional
    }


def coagulation_to_complement_signal(
    thrombin_nM: np.ndarray,
) -> dict:
    """
    Compute complement amplification from thrombin (coagulation → complement crosstalk).

    Thrombin directly cleaves C3 and C5, amplifying complement activation.
    Source: Amara et al. 2010, J Exp Med; Ye et al. 2022.
    """
    # Thrombin-driven complement activation (scaled to fold-change)
    C3_bypass = COUPLING["thrombin_C3_cleavage"] * thrombin_nM / 100.0
    C5_bypass = COUPLING["thrombin_C5_cleavage"] * thrombin_nM / 100.0

    return {
        "C3_bypass_activation": np.clip(C3_bypass, 0, 1),
        "C5_bypass_cleavage": np.clip(C5_bypass, 0, 1),
    }


def bbb_to_cns_signal(
    BBB_permeability: np.ndarray,
    C5a_plasma: np.ndarray,
    fibrinogen_pct: np.ndarray,
) -> dict:
    """
    Compute CNS exposure signals as function of BBB permeability.

    When BBB is disrupted, plasma proteins (complement, fibrinogen)
    enter the CNS, triggering microglial activation.
    """
    # C5a/C3a entering CNS (proportional to permeability)
    C5a_CNS = COUPLING["BBB_to_CNS_flux"] * BBB_permeability * C5a_plasma / np.max(np.abs(C5a_plasma) + 1e-8)

    # Fibrinogen extravasation (pathological "string vessels" — autopsy findings)
    # Fibrinogen activates microglia via CD11b/Mac-1 binding
    fibrinogen_CNS = COUPLING["BBB_to_CNS_flux"] * BBB_permeability * fibrinogen_pct / 100.0

    # Endothelial activation proxy
    endothelial_activation = np.clip(
        0.6 * np.clip(C5a_plasma / 5.0, 0, 1) + 0.4 * np.clip(BBB_permeability, 0, 1),
        0, 1
    )

    return {
        "C5a_CNS_normalized": np.clip(C5a_CNS, 0, 1),
        "fibrinogen_CNS_normalized": np.clip(fibrinogen_CNS, 0, 2),
        "endothelial_activation": endothelial_activation,
    }


def cns_to_bbb_feedback(
    TNF_CNS: np.ndarray,
    IL6_CNS: np.ndarray,
) -> dict:
    """
    Compute the neuroinflammatory feedback to BBB integrity.

    CNS cytokines (TNF, IL-6) produced by activated microglia
    further degrade BBB tight junctions — a key positive feedback loop.
    """
    additional_TJ_degradation = (
        COUPLING["TNF_CNS_to_BBB"] * np.clip(TNF_CNS, 0, 1)
        + COUPLING["IL6_CNS_to_BBB"] * np.clip(IL6_CNS, 0, 1)
    )

    return {
        "additional_TJ_degradation": np.clip(additional_TJ_degradation, 0, 0.5),
    }


def compute_all_couplings(
    coag_out: dict,
    comp_out: dict,
    bbb_out: dict,
    t: np.ndarray,
) -> dict:
    """
    Compute all inter-module coupling signals in one call.

    Args:
        coag_out: output dict from coagulation module
        comp_out: output dict from complement module
        bbb_out: output dict from BBB module
        t: time array

    Returns:
        Combined coupling signals dict.
    """
    n = len(t)
    thrombin = coag_out.get("thrombin_nM", np.zeros(n))
    C5a = comp_out.get("C5a_ngmL", np.zeros(n))
    TCC = comp_out.get("TCC_normalized", np.zeros(n))
    fibrinogen = coag_out.get("fibrinogen_pct", 100 * np.ones(n))
    BBB_P = bbb_out.get("BBB_permeability", np.zeros(n))
    TNF_CNS = bbb_out.get("TNF_CNS", np.zeros(n))
    IL6_CNS = bbb_out.get("IL6_CNS", np.zeros(n))

    comp_to_coag = complement_to_coagulation_signal(C5a, TCC)
    coag_to_comp = coagulation_to_complement_signal(thrombin)
    bbb_to_cns = bbb_to_cns_signal(BBB_P, C5a, fibrinogen)
    cns_to_bbb = cns_to_bbb_feedback(TNF_CNS, IL6_CNS)

    return {
        **comp_to_coag,
        **coag_to_comp,
        **bbb_to_cns,
        **cns_to_bbb,
    }
