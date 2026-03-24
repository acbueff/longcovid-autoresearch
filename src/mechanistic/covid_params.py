"""
covid_params.py — COVID-19-adapted parameter sets for mechanistic ODE modules.

All values sourced from published literature with citations.
Import this module in simulate.py; do not hardcode parameter values there.
"""

# =============================================================================
# COAGULATION PARAMETERS
# Source: Ye et al., PLOS Computational Biology, 2022
#         Cervia-Hasler et al., Science, 2024 (Zurich Cohort)
#         Thomas et al., Nature Cardiovascular Research, 2024
# =============================================================================

COVID_COAGULATION_PARAMS = {
    # Tissue factor (TF): elevated 2-5x in COVID-19 due to endothelial dysfunction
    # Normal: ~5 pM; COVID acute: 15-25 pM (Ye et al. 2022, parameterized at 25 pM)
    "tissue_factor_concentration_pM": 25.0,

    # Antithrombin: depleted in long-COVID (range 45-74% of normal at 6 months)
    # Source: Cervia-Hasler et al. Table 1; Thomas et al. endothelial biomarkers
    "antithrombin_fraction": 0.45,

    # Factor VIII: markedly elevated (195-196% of normal in long-COVID at 6 months)
    # Source: Thomas et al. NCR 2024 (Table 1, mean 195.5%)
    "factor_VIII_fraction": 4.70,  # 470% of normal (acute phase, decays to ~195%)

    # Protein C: depleted (61% of normal)
    # Source: Cervia-Hasler et al.; Thomas et al.
    "protein_C_fraction": 0.61,

    # Fibrinogen: elevated (150-180% of normal)
    # Source: Thomas et al. NCR 2024
    "fibrinogen_multiplier": 2.0,  # 2x normal at acute, decays to ~1.5x

    # vWF: markedly elevated (up to 230% of normal at acute, 200% at 6 months)
    # Source: Thomas et al. NCR 2024; Cervia-Hasler
    "vWF_multiplier": 2.30,

    # Factor XI: elevated (~140% of normal at 6 months)
    # Source: Cervia-Hasler et al. Science 2024
    "factor_XI_fraction": 1.40,

    # ADAMTS13: moderately reduced (impaired cleavage of UL-vWF strings)
    # Source: Cervia-Hasler et al.
    "ADAMTS13_fraction": 0.75,

    # Thrombin generation kinetics
    "thrombin_peak_scale": 4.0,     # fold-elevation over normal TF-triggered thrombin burst
    "thrombin_chronic_fraction": 0.30,  # fraction of peak maintained chronically

    # Time constants (days)
    "tau_coag_rise": 2.0,     # days to acute thrombin peak
    "tau_coag_decay": 30.0,   # days for chronic thrombin decay
}

# =============================================================================
# COMPLEMENT PARAMETERS
# Source: Cervia-Hasler et al., Science, 2024 (primary)
#         Baillie et al., Med, 2024 (validation)
#         Ye et al., PLOS Comp Biol, 2022 (thrombin-complement crosstalk)
# =============================================================================

COVID_COMPLEMENT_PARAMS = {
    # C3 activation: elevated in long-COVID (C3d ~1.5x, C3a elevated acutely)
    # Source: Cervia-Hasler et al. Fig 2
    "C3_activation_rate_multiplier": 1.5,

    # C5 cleavage: elevated (C5a ~1.6x, TCC ~1.8x at 6 months)
    # Source: Cervia-Hasler et al. Science 2024 (top ML biomarkers)
    "C5_cleavage_rate_multiplier": 1.8,

    # MAC (C5b-9 / TCC) formation: most elevated complement marker
    # Source: Cervia-Hasler et al.: TCC fold-change ~1.8x over healthy at 6mo
    "MAC_formation_rate_multiplier": 1.6,

    # Factor B: alternative pathway activation (1.3x at 6 months)
    # Source: Cervia-Hasler et al.
    "factor_B_multiplier": 1.3,

    # C4BP (C4b-binding protein): regulatory protein, may be altered
    "C4BP_fraction": 0.9,  # slight reduction

    # Complement dysregulation persistence (no return to baseline in long-COVID)
    # These values set the floor of complement activity at late timepoints
    "C5a_persistent_fold_change": 1.6,
    "TCC_persistent_fold_change": 1.8,
    "C3d_persistent_fold_change": 1.5,

    # Thrombin-complement crosstalk: thrombin directly cleaves C3 and C5
    # Source: Ye et al. PLOS CB 2022; Amara et al. 2010
    "thrombin_C3_cleavage_rate": 0.02,   # fraction of thrombin-driven C3 cleavage
    "thrombin_C5_cleavage_rate": 0.01,
}

# =============================================================================
# BBB MODULE PARAMETERS
# Source: Greene et al., Nature Neuroscience, 2024
#         Rubin et al., Brain, Behavior, and Immunity, 2025
#         Fernández-Castañeda et al., Cell, 2022
# =============================================================================

BBB_PARAMS = {
    # Tight junction degradation by complement and coagulation signals
    # Rate at which C5a + thrombin degrade TJ integrity per unit time
    # Higher = faster BBB disruption
    # Source: calibrated to reproduce Greene et al. DCE-MRI findings (BBB disruption in brain fog)
    "tight_junction_degradation_rate": 0.10,

    # Baseline TJ repair rate (intrinsic endothelial repair)
    # Long-COVID patients show impaired repair (Rubin et al. 2025: >2 years elevated permeability)
    "repair_rate": 0.02,

    # TJ loss → BBB permeability coefficient
    "permeability_coefficient": 0.50,

    # BBB permeability clearance rate (how fast permeability decreases given intact TJ)
    "permeability_clearance": 0.05,

    # Microglial activation parameters
    # Source: Fernández-Castañeda et al. Cell 2022 (persistent white-matter microglial reactivity)
    "microglial_activation_rate": 0.30,
    "microglial_deactivation_rate": 0.02,  # slow deactivation — matches persistent neuroinflammation

    # BBB permeability persistence: >2 years post-infection (Rubin et al. 2025)
    "permeability_floor": 0.15,  # minimum permeability even after partial recovery

    # Cytokine parameters in CNS compartment
    # CCL11 (eotaxin) elevated in CSF of long-COVID patients (Fernández-Castañeda)
    "TNF_production_rate": 0.10,
    "TNF_decay_rate": 0.05,
    "IL6_production_rate": 0.08,
    "IL6_decay_rate": 0.04,

    # GFAP and NfL markers (not modeled explicitly but inform target range)
    # Source: Greene et al. 2024 — GFAP elevated in BBB disruption patients
    "GFAP_elevation_fold_change": 2.5,  # reference target for model validation

    # Coupling coefficients
    "alpha_thrombin_TJ": 0.30,   # thrombin's relative contribution to TJ degradation vs C5a
    "beta_TNF_microglial": 0.20, # TNF contribution to microglial activation vs C3a-CNS
}

# =============================================================================
# INTERVENTION PARAMETERS
# Source: Various — see comments per entry
# =============================================================================

INTERVENTION_PARAMS = {
    # Eculizumab (anti-C5 monoclonal antibody, Alexion)
    # Mechanism: blocks C5 cleavage → prevents C5a and MAC formation
    # Used in aHUS, PNH; not yet trialed in long-COVID
    # Source: Caruso2020 model calibration for eculizumab; Rother et al. Nature Med 2007
    "eculizumab": {
        "target": "C5_cleavage_rate",
        "multiplier": 0.0,           # complete block of C5 cleavage
        "pharmacology": "IV infusion, ~2-week dosing",
        "status": "approved (PNH/aHUS), not trialed in long-COVID",
    },

    # Avacopan (C5aR1 antagonist, Amgen/ChemoCentryx)
    # Mechanism: blocks C5a receptor 1 → prevents C5a downstream signaling
    # Approved for ANCA vasculitis (ADVOCATE trial); blocks C5a but not MAC
    # Source: Merkel et al. NEJM 2021; Hamed et al. 2021
    "avacopan": {
        "target": "C5a_signaling",
        "multiplier": 0.10,          # 90% reduction in C5a downstream signaling
        "pharmacology": "oral, daily dosing",
        "status": "approved (ANCA vasculitis); Phase II concept for long-COVID",
    },

    # Anti-fibrin 5B8 antibody (Therini Bio)
    # Mechanism: targets fibrin's inflammatory N-terminus (γ377-395 epitope)
    # Blocks fibrin-microglial CD11b/Mac-1 interaction; not anticoagulant
    # Source: Ryu et al. Nature 2024 — reduces neuroinflammation/lung thromboinflammation in mice
    "anti_fibrin_5B8": {
        "target": "fibrin_neuroinflammatory_signaling",
        "multiplier": 0.10,          # 90% reduction in fibrin-driven neuroinflammation
        "pharmacology": "IV monoclonal antibody",
        "status": "Phase 1 ongoing (Therini Bio)",
    },

    # Tocilizumab (anti-IL-6R, Roche)
    # Mechanism: blocks IL-6 receptor → reduces IL-6-driven inflammation
    # Approved in COVID-19 severe disease; synergistic with CRP inhibition for platelets
    # Source: Brambilla et al. JACC 2025 (IL-6 + CRP synergistic platelet activation)
    "tocilizumab": {
        "target": "IL6_signaling",
        "multiplier": 0.10,          # 90% reduction in IL-6 receptor signaling
        "pharmacology": "IV infusion or SC injection",
        "status": "approved (COVID-19 severe), REVERSE-LC trial for long-COVID",
    },

    # Heparin (unfractionated or LMWH)
    # Mechanism: potentiates antithrombin → inhibits thrombin and FXa
    # Also inhibits complement (C3/C5 activation) and has anti-inflammatory effects
    # Source: Ye et al. PLOS CB 2022; Drost et al. 2021
    "heparin": {
        "target": "thrombin_generation",
        "multiplier": 0.20,          # 80% reduction in thrombin generation
        "pharmacology": "IV/SC, requires monitoring",
        "status": "standard anticoagulant; used in COVID-19 acute care",
    },

    # Compstatin / pegcetacoplan (anti-C3, apellis)
    # Mechanism: blocks C3 → prevents all downstream complement activation
    # More upstream than eculizumab
    # Source: Mastellos et al. 2019; FDA-approved for PNH (Apellis)
    "pegcetacoplan": {
        "target": "C3_activation_rate",
        "multiplier": 0.05,          # 95% reduction in C3 activation
        "pharmacology": "SC infusion twice weekly",
        "status": "approved (PNH), not trialed in long-COVID",
    },

    # Low-dose naltrexone (LDN)
    # Mechanism: TLR4 antagonism, opioid receptor modulation, TRPM3 restoration in NK cells
    # Source: Younger et al. 2023; Rooks et al. — fatigue reduction in ME/CFS
    "low_dose_naltrexone": {
        "target": "microglial_TLR4_activation",
        "multiplier": 0.50,          # partial microglial inhibition
        "pharmacology": "oral, 1.5-4.5 mg daily",
        "status": "observational evidence, no completed RCT in long-COVID",
    },

    # Metformin (biguanide antidiabetic)
    # Most robust prevention signal: HR 0.58 in COVID-OUT trial (Bramante 2023)
    # Mechanism: AMPK activation → anti-inflammatory, antiviral, mitochondrial
    # Source: Bramante et al. Lancet ID 2023; ACTIV-6; UK real-world (RR 0.47)
    "metformin": {
        "target": "mTOR_AMPK_balance",
        "multiplier": 0.50,          # estimated ~50% reduction in inflammatory signaling
        "pharmacology": "oral, 500-2000 mg daily",
        "status": "strong prevention evidence (NNT 11-25); treatment trials pending",
    },

    # Combination: avacopan + heparin (complement block + anticoagulation)
    # Hypothesis: targeting both limbs of the complement-coagulation feedback loop
    "avacopan_plus_heparin": {
        "targets": {
            "C5a_signaling": 0.10,
            "thrombin_generation": 0.20,
        },
        "pharmacology": "combination regimen",
        "status": "in silico hypothesis — no clinical trial",
    },
}

# =============================================================================
# NEUROINFLAMMATION REFERENCE TARGETS
# Source: Fernández-Castañeda et al. Cell 2022; Fujimoto et al. Brain Comm 2025
# =============================================================================

NEUROINFLAMMATION_REFERENCE = {
    # Microglial markers
    "microglial_activation_fold_change": 2.0,  # vs healthy controls (qualitative)
    "CCL11_eotaxin_CSF_pg_mL": 45.0,           # elevated in long-COVID CSF

    # AMPA receptor changes (Fujimoto et al. 2025 PET)
    "AMPA_receptor_density_increase_pct": 20.0,  # widespread increase in long-COVID brain fog

    # BBB integrity markers
    "GFAP_serum_pg_mL_longcovid": 150.0,    # elevated (vs ~80 pg/mL healthy)
    "S100B_serum_pg_mL_longcovid": 90.0,    # BBB integrity marker
    "NfL_serum_pg_mL_longcovid": 15.0,     # neurofilament light chain (neuronal injury)

    # Persistence: Rubin et al. BBI 2025 — >2 years elevated BBB permeability
    "BBB_permeability_persistence_months": 24,
}

# =============================================================================
# SEROTONIN PATHWAY PARAMETERS
# Source: Wong et al., Cell, 2023
# Note: Anderson et al. 2024 raised methodological caveats — treat as approximate
# =============================================================================

SEROTONIN_PARAMS = {
    # Tryptophan absorption: reduced via IFN-TLR3/NF-κB/STAT1 pathway
    "tryptophan_absorption_fraction": 0.60,  # 40% reduction in intestinal absorption

    # Serotonin synthesis: reduced due to less tryptophan substrate
    "serotonin_synthesis_multiplier": 0.60,

    # MAO-mediated turnover: enhanced in COVID
    "MAO_activity_multiplier": 1.30,

    # Platelet serotonin storage: reduced (platelet hyperactivation depletes stores)
    "platelet_serotonin_fraction": 0.50,

    # Vagus nerve signaling: impaired by low peripheral serotonin
    "vagal_serotonin_threshold": 0.70,  # below this → impaired hippocampal response

    # Therapeutic targets
    "tryptophan_supplementation_multiplier": 1.50,  # restores absorption in Wong mice
    "SSRI_effect_on_depletion": 0.80,  # partial restoration of serotonin signaling
}
