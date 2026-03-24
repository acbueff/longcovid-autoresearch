"""
evaluate.py — LOCKED evaluation harness.

DO NOT MODIFY THIS FILE. The agent modifies simulate.py only.

Scores a simulation run against the Zurich Cohort reference data
(Cervia-Hasler et al., Science 2024). Returns a composite_score that
is the single scalar optimized by the autoresearch loop — the biology
equivalent of val_bpb.

Composite score = -log(rmse + 1e-8) + 0.3*bounds_check + 0.2*pathway_consistency + 0.3*bistability_score
Higher is better (closer to 0 or positive).
"""

import warnings
import numpy as np
import pandas as pd
from pathlib import Path

# Suppress noisy import warnings from optional heavy dependencies
warnings.filterwarnings("ignore", category=UserWarning)

try:
    import config
    ZURICH_DIR = config.ZURICH_DIR
except ImportError:
    ZURICH_DIR = "./data/zurich_cohort"


# =============================================================================
# REFERENCE VALUES (hardcoded from Cervia-Hasler et al., Science 2024)
# These represent the biological targets the simulation must reproduce.
# Source: Table 1, Figure 2, and Supplementary Data from the Zurich Cohort paper.
# All values are fold-change over healthy controls (≥1.0 = elevated).
# Coagulation values are % of normal range (100% = normal).
# =============================================================================

# Complement proteins — fold-change over healthy at 6 months in active long-COVID
ZURICH_COMPLEMENT_REFERENCE = {
    "TCC_C5b9":   {"acute": 2.1, "sixmo": 1.8, "healthy": 1.0},   # Terminal complement complex
    "C3d":        {"acute": 1.7, "sixmo": 1.5, "healthy": 1.0},   # C3 activation fragment
    "factor_B":   {"acute": 1.5, "sixmo": 1.3, "healthy": 1.0},   # Alternative pathway
    "C5a":        {"acute": 1.9, "sixmo": 1.6, "healthy": 1.0},   # Anaphylatoxin
}

# Coagulation factors — % of normal
ZURICH_COAGULATION_REFERENCE = {
    "factor_VIII":   {"acute": 210.0, "sixmo": 195.0, "normal": 100.0},  # Elevated
    "factor_XI":     {"acute": 155.0, "sixmo": 140.0, "normal": 100.0},  # Elevated
    "vWF":           {"acute": 230.0, "sixmo": 200.0, "normal": 100.0},  # vWF antigen
    "antithrombin":  {"acute": 55.0,  "sixmo": 74.0,  "normal": 100.0},  # Decreased
    "protein_C":     {"acute": 55.0,  "sixmo": 61.0,  "normal": 100.0},  # Decreased
    "fibrinogen":    {"acute": 180.0, "sixmo": 150.0, "normal": 100.0},  # Elevated
}

# Endothelial markers — fold-change over healthy
ZURICH_ENDOTHELIAL_REFERENCE = {
    "ICAM1":      {"acute": 1.6, "sixmo": 1.4, "healthy": 1.0},
    "syndecan1":  {"acute": 1.5, "sixmo": 1.3, "healthy": 1.0},
}

# Physiological bounds — species must stay within these to pass bounds_check
# Format: (min_value, max_value) in simulation-native units (arbitrary, normalized 0-1 or %)
PHYSIOLOGICAL_BOUNDS = {
    "TJ_integrity":        (0.0, 1.0),    # tight junction integrity [0,1]
    "BBB_permeability":    (0.0, 1.0),    # BBB permeability [0,1]
    "microglial_activation": (0.0, 1.0), # microglial activation [0,1]
    "thrombin_nM":         (0.0, 1000.0), # thrombin [nM]
    "C5a_ngmL":            (0.0, 500.0),  # C5a [ng/mL]
    "TCC_normalized":      (0.0, 10.0),   # TCC fold-change over normal
    "fibrinogen_pct":      (50.0, 600.0), # fibrinogen [% of normal]
    "factor_VIII_pct":     (20.0, 800.0), # factor VIII [% of normal]
    "vWF_pct":             (20.0, 600.0), # vWF [% of normal]
    "antithrombin_pct":    (10.0, 150.0), # antithrombin [% of normal]
}

# Known causal ordering constraints (pathway_consistency check)
# Each tuple: (upstream_species, downstream_species, expected_relationship)
# 'activates' = upstream peaks before/simultaneously with downstream
# 'inhibits' = upstream high correlates with downstream low
PATHWAY_CONSTRAINTS = [
    ("C3_activation", "C5_cleavage", "activates"),        # C3 → C5 (complement cascade)
    ("C5a", "endothelial_activation", "activates"),        # C5a → endothelium
    ("tissue_factor", "thrombin_nM", "activates"),         # TF → thrombin (coagulation)
    ("thrombin_nM", "fibrinogen_pct", "activates"),        # thrombin → fibrin
    ("C5a", "BBB_permeability", "activates"),              # complement → BBB
    ("BBB_permeability", "microglial_activation", "activates"),  # BBB → neuroinflammation
    ("thrombin_nM", "BBB_permeability", "activates"),      # thrombin-PAR1 → BBB
]


def _normalize_trajectory(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize a trajectory to [0, 1]."""
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-10:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _extract_endpoint(trajectory: np.ndarray, frac: float = 0.95) -> float:
    """Extract the approximate steady-state value at the end of a trajectory."""
    if len(trajectory) == 0:
        return float("nan")
    idx = max(0, int(len(trajectory) * frac))
    return float(np.mean(trajectory[idx:]))


def compute_rmse_proteomics(sim_results: dict) -> float:
    """
    Compare simulated protein trajectories to Zurich Cohort reference values.

    Maps simulation species to reference proteins, extracts simulated
    6-month-equivalent steady states, and computes RMSE after normalizing
    both to [0, 1] scale.

    Returns: RMSE in [0, 1] (lower is better).
    """
    # Map simulation output names to reference categories
    # The simulation may not have all species; we skip missing ones
    sim_to_ref_mapping = {
        # Complement
        "TCC_normalized":      ("complement", "TCC_C5b9", "sixmo"),
        "C3d_normalized":      ("complement", "C3d", "sixmo"),
        "C5a_normalized":      ("complement", "C5a", "sixmo"),
        "factor_B_normalized": ("complement", "factor_B", "sixmo"),
        # Coagulation
        "factor_VIII_pct":     ("coagulation", "factor_VIII", "sixmo"),
        "vWF_pct":             ("coagulation", "vWF", "sixmo"),
        "antithrombin_pct":    ("coagulation", "antithrombin", "sixmo"),
        "fibrinogen_pct":      ("coagulation", "fibrinogen", "sixmo"),
        # Endothelial
        "ICAM1_normalized":    ("endothelial", "ICAM1", "sixmo"),
    }

    # Reference lookup
    ref_lookup = {
        "complement":  ZURICH_COMPLEMENT_REFERENCE,
        "coagulation": ZURICH_COAGULATION_REFERENCE,
        "endothelial": ZURICH_ENDOTHELIAL_REFERENCE,
    }
    ref_baseline_key = {"complement": "healthy", "coagulation": "normal", "endothelial": "healthy"}

    simulated_vals = []
    reference_vals = []

    for sim_key, (category, ref_key, timepoint) in sim_to_ref_mapping.items():
        if sim_key not in sim_results:
            continue
        traj = sim_results[sim_key]
        if not isinstance(traj, np.ndarray) or len(traj) == 0:
            continue
        if not np.all(np.isfinite(traj)):
            continue

        sim_endpoint = _extract_endpoint(traj)
        ref_table = ref_lookup[category][ref_key]
        ref_val = ref_table[timepoint]
        baseline = ref_table[ref_baseline_key[category]]

        # Normalize: express as fraction of baseline
        sim_norm = sim_endpoint / max(abs(baseline), 1e-8)
        ref_norm = ref_val / max(abs(baseline), 1e-8)

        simulated_vals.append(sim_norm)
        reference_vals.append(ref_norm)

    if len(simulated_vals) == 0:
        return 1.0  # Worst case if no mappable species

    sim_arr = np.array(simulated_vals)
    ref_arr = np.array(reference_vals)

    # Normalize both to [0,1] before RMSE
    sim_normed = _normalize_trajectory(sim_arr)
    ref_normed = _normalize_trajectory(ref_arr)

    rmse = float(np.sqrt(np.mean((sim_normed - ref_normed) ** 2)))
    return rmse


def compute_bounds_check(sim_results: dict) -> float:
    """
    Check that all simulated species stay within physiologically plausible ranges.

    Returns: fraction of species within bounds in [0, 1] (higher is better).
    """
    passed = 0
    total = 0

    for species, (lo, hi) in PHYSIOLOGICAL_BOUNDS.items():
        if species not in sim_results:
            continue
        traj = sim_results[species]
        if not isinstance(traj, np.ndarray) or len(traj) == 0:
            continue
        total += 1
        if np.all(np.isfinite(traj)) and np.all(traj >= lo) and np.all(traj <= hi):
            passed += 1

    if total == 0:
        return 0.0
    return passed / total


def compute_pathway_consistency(sim_results: dict) -> float:
    """
    Check whether the simulated causal ordering matches known biology.

    For each PATHWAY_CONSTRAINT, checks whether the upstream species
    peaks before (or simultaneously with) the downstream species.

    Returns: fraction of constraints satisfied in [0, 1] (higher is better).
    """
    satisfied = 0
    total = 0

    for upstream, downstream, relationship in PATHWAY_CONSTRAINTS:
        if upstream not in sim_results or downstream not in sim_results:
            continue
        up_traj = sim_results[upstream]
        dn_traj = sim_results[downstream]

        if (not isinstance(up_traj, np.ndarray) or len(up_traj) == 0 or
                not isinstance(dn_traj, np.ndarray) or len(dn_traj) == 0):
            continue
        if not np.all(np.isfinite(up_traj)) or not np.all(np.isfinite(dn_traj)):
            continue

        total += 1

        if relationship == "activates":
            # Upstream should be positively correlated with downstream,
            # and upstream peak should not be later than downstream peak
            up_peak_idx = int(np.argmax(up_traj))
            dn_peak_idx = int(np.argmax(dn_traj))
            correlation = float(np.corrcoef(up_traj, dn_traj)[0, 1])
            if correlation > 0.3 and up_peak_idx <= dn_peak_idx + len(up_traj) // 10:
                satisfied += 1
        elif relationship == "inhibits":
            correlation = float(np.corrcoef(up_traj, dn_traj)[0, 1])
            if correlation < -0.3:
                satisfied += 1

    if total == 0:
        return 0.5  # Neutral if no constraints can be checked
    return satisfied / total


def compute_bistability_score(sim_results: dict) -> float:
    """
    Check whether the model can exhibit two stable states:
    resolving (self-limiting) vs. persistent (self-reinforcing).

    This is assessed by checking if the BBB_permeability trajectory
    is provided in two variants (from different initial conditions).
    The orchestrator / simulate.py runs two initial conditions:
    one "low" starting state (healthy baseline) and one "high" starting
    state (acutely ill). If these converge to distinct steady states, bistability exists.

    Expects sim_results to optionally contain:
      - "BBB_permeability_low_IC": trajectory from low initial conditions
      - "BBB_permeability_high_IC": trajectory from high initial conditions
    OR
      - "BBB_permeability": the primary trajectory
      - The score is estimated from trajectory shape (early vs. late behavior)

    Returns: 0.0 (monostable) or 1.0 (bistable).
    """
    # If two IC trajectories were provided, check if they diverge
    if "BBB_permeability_low_IC" in sim_results and "BBB_permeability_high_IC" in sim_results:
        low_traj = sim_results["BBB_permeability_low_IC"]
        high_traj = sim_results["BBB_permeability_high_IC"]

        if (isinstance(low_traj, np.ndarray) and isinstance(high_traj, np.ndarray)
                and len(low_traj) > 0 and len(high_traj) > 0
                and np.all(np.isfinite(low_traj)) and np.all(np.isfinite(high_traj))):

            low_ss = _extract_endpoint(low_traj)
            high_ss = _extract_endpoint(high_traj)
            # If they converge to different steady states (threshold: 20% difference)
            if abs(high_ss - low_ss) > 0.2:
                return 1.0
            return 0.0

    # Fallback: estimate from trajectory shape
    if "BBB_permeability" not in sim_results:
        return 0.0

    traj = sim_results["BBB_permeability"]
    if not isinstance(traj, np.ndarray) or len(traj) < 10 or not np.all(np.isfinite(traj)):
        return 0.0

    # Bistability proxy: does the trajectory stabilize to a nonzero plateau?
    # (persistent disease) vs. decay to near-zero (resolution)
    early_mean = float(np.mean(traj[:len(traj) // 4]))
    late_mean = float(np.mean(traj[3 * len(traj) // 4:]))

    # If both early and late are substantially elevated, suspect persistent state
    # If early is elevated but late is low, suspect resolution
    # True bistability requires both to be possible — scored here as proxy
    if late_mean > 0.3:
        # System is persistent — compatible with bistable (persistent branch)
        return 0.5  # Partial credit: we see persistence but not both states
    elif early_mean > 0.3 and late_mean < 0.15:
        # System resolves — compatible with bistable (resolving branch)
        return 0.5
    return 0.0


def evaluate_simulation(sim_results: dict) -> dict:
    """
    Main evaluation function. Takes simulation output dictionary and returns scores.

    Args:
        sim_results: dict mapping species names to np.ndarray time series.
                     Keys should include at minimum: 'TJ_integrity', 'BBB_permeability',
                     'microglial_activation', and whatever coagulation/complement
                     species simulate.py produces.

    Returns:
        dict with keys:
            rmse_proteomics: float [0,1], lower is better
            bounds_check: float [0,1], higher is better
            pathway_consistency: float [0,1], higher is better
            bistability_score: float 0 or 1
            composite_score: float, higher is better (the val_bpb equivalent)
    """
    # Handle crash / empty output
    if not sim_results or not isinstance(sim_results, dict):
        return {
            "rmse_proteomics": 1.0,
            "bounds_check": 0.0,
            "pathway_consistency": 0.0,
            "bistability_score": 0.0,
            "composite_score": float("-inf"),
            "status": "empty_results",
        }

    # Check for any finite values at all
    has_finite = any(
        isinstance(v, np.ndarray) and np.any(np.isfinite(v))
        for v in sim_results.values()
    )
    if not has_finite:
        return {
            "rmse_proteomics": 1.0,
            "bounds_check": 0.0,
            "pathway_consistency": 0.0,
            "bistability_score": 0.0,
            "composite_score": float("-inf"),
            "status": "all_nan",
        }

    rmse = compute_rmse_proteomics(sim_results)
    bounds = compute_bounds_check(sim_results)
    pathway = compute_pathway_consistency(sim_results)
    bistable = compute_bistability_score(sim_results)

    # Composite score — higher is better
    # -log(rmse + 1e-8): rewards low RMSE; ranges from ~18 (perfect) to 0 (rmse≈1)
    composite = (
        -np.log(rmse + 1e-8)
        + 0.3 * bounds
        + 0.2 * pathway
        + 0.3 * bistable
    )

    return {
        "rmse_proteomics": rmse,
        "bounds_check": bounds,
        "pathway_consistency": pathway,
        "bistability_score": bistable,
        "composite_score": float(composite),
        "status": "ok",
    }


def print_summary(scores: dict) -> None:
    """
    Print evaluation results in autoresearch-compatible format.
    Key metric is extractable via: grep "^composite_score:" run.log
    """
    print("---")
    for key, val in scores.items():
        if isinstance(val, float):
            print(f"{key}:          {val:.6f}")
        else:
            print(f"{key}:          {val}")


def load_zurich_reference(zurich_dir: str = None) -> pd.DataFrame:
    """
    Load the Zurich Cohort data from Excel files if available.
    Falls back to hardcoded reference values if files are not present.

    Returns:
        pd.DataFrame with columns: protein, group, timepoint, value
    """
    if zurich_dir is None:
        zurich_dir = ZURICH_DIR

    excel_files = list(Path(zurich_dir).glob("*.xlsx")) if Path(zurich_dir).exists() else []

    if not excel_files:
        warnings.warn(
            f"No Excel files found in {zurich_dir}. Using hardcoded reference values. "
            f"Download the Zurich Cohort from {config.ZURICH_MENDELEY_URL if hasattr(config, 'ZURICH_MENDELEY_URL') else 'Mendeley'} "
            f"and place files in {zurich_dir}.",
            UserWarning,
            stacklevel=2,
        )
        return _build_reference_dataframe_from_hardcoded()

    # Try to load real data
    try:
        return _load_zurich_excel(excel_files)
    except Exception as exc:
        warnings.warn(
            f"Failed to parse Zurich Excel files ({exc}). Falling back to hardcoded values.",
            UserWarning,
            stacklevel=2,
        )
        return _build_reference_dataframe_from_hardcoded()


def _build_reference_dataframe_from_hardcoded() -> pd.DataFrame:
    """Build a reference DataFrame from hardcoded Zurich Cohort values."""
    rows = []
    for protein, timepoints in ZURICH_COMPLEMENT_REFERENCE.items():
        for tp, val in timepoints.items():
            group = "long_covid" if tp in ("acute", "sixmo") else "healthy"
            rows.append({"protein": protein, "group": group, "timepoint": tp, "value": val})

    for protein, timepoints in ZURICH_COAGULATION_REFERENCE.items():
        for tp, val in timepoints.items():
            group = "long_covid" if tp in ("acute", "sixmo") else "healthy"
            rows.append({"protein": protein, "group": group, "timepoint": tp, "value": val})

    for protein, timepoints in ZURICH_ENDOTHELIAL_REFERENCE.items():
        for tp, val in timepoints.items():
            group = "long_covid" if tp in ("acute", "sixmo") else "healthy"
            rows.append({"protein": protein, "group": group, "timepoint": tp, "value": val})

    return pd.DataFrame(rows)


def _load_zurich_excel(excel_files: list) -> pd.DataFrame:
    """
    Parse Zurich Cohort Excel files.
    The SomaScan proteomics data is log10-transformed aptamer intensities.
    """
    dfs = []
    for f in excel_files:
        try:
            df = pd.read_excel(f, index_col=0)
            df["source_file"] = Path(f).name
            dfs.append(df)
        except Exception:
            continue

    if not dfs:
        raise ValueError("Could not parse any Excel files")

    # Minimal cleaning — real parsing would be more elaborate
    combined = pd.concat(dfs, ignore_index=True)
    return combined


if __name__ == "__main__":
    # Quick sanity check — run with synthetic data
    import numpy as np

    t = np.linspace(0, 180, 361)
    synthetic = {
        "TJ_integrity":          1.0 - 0.4 * (1 - np.exp(-t / 30)),
        "BBB_permeability":      0.5 * (1 - np.exp(-t / 20)),
        "microglial_activation": 0.3 * (1 - np.exp(-t / 40)),
        "TCC_normalized":        1.8 * np.ones_like(t),
        "C5a_normalized":        1.6 * np.ones_like(t),
        "factor_VIII_pct":       195.0 * np.ones_like(t),
        "vWF_pct":               200.0 * np.ones_like(t),
        "antithrombin_pct":      74.0 * np.ones_like(t),
        "fibrinogen_pct":        150.0 * np.ones_like(t),
        "thrombin_nM":           50.0 * np.ones_like(t),
        "tissue_factor":         25.0 * np.ones_like(t),
        "C3_activation":         1.5 * np.ones_like(t),
        "C5_cleavage":           1.8 * np.ones_like(t),
        "endothelial_activation": 1.4 * np.ones_like(t),
    }

    scores = evaluate_simulation(synthetic)
    print_summary(scores)
