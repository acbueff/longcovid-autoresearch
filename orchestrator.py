"""
orchestrator.py — Autoresearch loop controller.

Runs the propose-simulate-evaluate cycle programmatically.
This is for parameter sweeps and automated inner-loop optimization
without requiring the LLM agent.

For LLM-driven research, use program.md directly with Claude Code.

Usage:
    python orchestrator.py [--max-experiments N] [--dry-run] [--tag TAG]
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from config import RESULTS_TSV, RUN_LOG, MAX_OUTER_ITERATIONS, SIMULATION_TIME_BUDGET

RESULTS_HEADER = ["commit", "composite_score", "rmse", "bounds_pass", "bistability", "status", "description"]

# =============================================================================
# MAST CELL PROPOSAL LIBRARY
# These proposal strings are injected into the agent's context to guide
# experimentation focused on the mast cell activation axis.
# =============================================================================

MC_PROPOSALS = [
    # Phase 2b: integrate MC module
    "Add mast_cell_module import and call run_mast_cell_module() with C5a/C3a/thrombin forcing; "
    "pipe MC_histamine_BBB_factor and MC_tryptase_TJ_factor into bbb_ode_system.",

    "Tune mast cell receptor weights (C5aR1_weight, C3aR_weight, PAR1_weight) so that "
    "MC_R_act late-state is 0.4-0.6 under long-COVID C5a levels (~0.65 nM).",

    "Add tryptase feedforward: multiply C5a_nM_traj by (1 + 0.01*MC_tryptase_nM) before "
    "passing to complement module; verify tryptase_feedback_boundedness_check passes.",

    "Test MC stabiliser intervention: apply apply_mc_stabilizer(params, 'cromolyn') and "
    "check whether BBB_permeability endpoint decreases by ≥15%.",

    "Test famotidine 40mg BID: apply apply_famotidine(params, dose_mg=40) and verify "
    "MC_histamine_nM late-state decreases and BBB_permeability improves.",

    "Test dual H1H2 blockade: apply apply_h1h2_dual_blockade(params) and compare "
    "composite_score versus famotidine-only.",

    "Add MC autocrine C3 secretion to complement forcing: MC_C3_release_nM adds to "
    "C3_activation_rate_multiplier; this closes the tryptase-C3a feedforward loop.",

    "Vary cells_per_mL_tissue (1e3 to 1e5) and check how perivascular density affects "
    "bistability_score — low density should produce monostable resolution.",

    "Add GRK desensitisation dynamics: reduce PAR1_weight by 50% after day 3 to model "
    "chronic thrombin-driven PAR1 downregulation.",

    "Test omalizumab: apply apply_omalizumab(params) and compare MC_DG late-state "
    "versus baseline — expect ~25% degranulation reduction.",
]

# Ensembl IDs for Geneformer in silico perturbation — mast cell genes
# Source: HGNC, Ensembl GRCh38; all confirmed MC-expressed in tissue atlases
MC_GENES_TO_PERTURB = {
    # Identity / lineage
    "KIT":    "ENSG00000157404",   # c-Kit (SCF receptor); master MC survival/proliferation
    "TPSAB1": "ENSG00000172236",   # Tryptase alpha/beta 1; dense granule serine protease
    "TPSB2":  "ENSG00000172244",   # Tryptase beta 2; functional isoform (active enzyme)
    "CMA1":   "ENSG00000173894",   # Chymase 1; converts Ang I → Ang II; cleaves SCF
    "CPA3":   "ENSG00000163751",   # Carboxypeptidase A3; co-stored with tryptase
    # IgE / allergen axis (less relevant here but included for completeness)
    "FCER1A": "ENSG00000179639",   # FcεRIα; high-affinity IgE receptor
    # Complement receptors
    "C3AR1":  "ENSG00000171860",   # C3a receptor 1
    "C5AR1":  "ENSG00000197405",   # C5a receptor 1 (CD88)
    # Histamine biology
    "HRH1":   "ENSG00000196639",   # Histamine H1 receptor (vascular)
    "HRH2":   "ENSG00000183044",   # Histamine H2 receptor (CNS/gastric)
    "HRH4":   "ENSG00000134489",   # Histamine H4 receptor (MC autocrine)
    # Thrombin receptor
    "F2R":    "ENSG00000181104",   # PAR1 (protease-activated receptor 1)
    "F2RL1":  "ENSG00000164251",   # PAR2 (tryptase receptor on endothelia)
    # Mediator synthesis
    "HDC":    "ENSG00000140287",   # Histidine decarboxylase; histamine synthesis
    "PTGDS":  "ENSG00000107317",   # Prostaglandin D2 synthase; PGD2 production
}


def parse_scores_from_log(log_path: str) -> dict | None:
    """
    Parse evaluation scores from run.log.
    grep-compatible format: 'key: value'
    """
    if not Path(log_path).exists():
        return None

    scores = {}
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if ":" in line:
                key, _, val = line.partition(":")
                key = key.strip()
                val = val.strip()
                if key in ("composite_score", "rmse_proteomics", "bounds_check",
                           "bistability_score", "pathway_consistency", "status"):
                    try:
                        scores[key] = float(val) if key != "status" else val
                    except ValueError:
                        scores[key] = val

    return scores if "composite_score" in scores else None


def get_current_commit(repo_dir: str = ".") -> str:
    """Get the current git commit hash (7 chars)."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=repo_dir
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def run_simulation_subprocess(timeout: int = None) -> tuple[bool, str]:
    """
    Run simulate.py as a subprocess, capturing output to RUN_LOG.

    Returns:
        (success, log_path)
    """
    if timeout is None:
        timeout = SIMULATION_TIME_BUDGET + 60  # budget + overhead

    log_path = RUN_LOG
    cmd = [sys.executable, "simulate.py"]

    try:
        with open(log_path, "w") as log_file:
            result = subprocess.run(
                cmd,
                stdout=log_file,
                stderr=log_file,
                timeout=timeout,
            )
        return result.returncode == 0, log_path
    except subprocess.TimeoutExpired:
        return False, log_path
    except Exception as exc:
        with open(log_path, "a") as f:
            f.write(f"\nOrchestrator error: {exc}\n")
        return False, log_path


def log_to_results_tsv(
    results_file: str,
    commit: str,
    scores: dict | None,
    status: str,
    description: str,
) -> None:
    """Append an experiment result to results.tsv."""
    row = {
        "commit": commit,
        "composite_score": f"{scores.get('composite_score', 0.0):.6f}" if scores else "0.000000",
        "rmse": f"{scores.get('rmse_proteomics', 0.0):.6f}" if scores else "0.000000",
        "bounds_pass": f"{scores.get('bounds_check', 0.0):.4f}" if scores else "0.0000",
        "bistability": f"{scores.get('bistability_score', 0.0):.1f}" if scores else "0.0",
        "status": status,
        "description": description,
    }

    file_exists = Path(results_file).exists()
    with open(results_file, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_HEADER, delimiter="\t")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def git_commit(message: str, dry_run: bool = False) -> str | None:
    """Commit current changes to simulate.py. Returns commit hash."""
    if dry_run:
        print(f"[dry-run] Would commit: {message}")
        return "dryrun0"

    try:
        subprocess.run(["git", "add", "simulate.py"], check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", message],
            check=True, capture_output=True
        )
        return get_current_commit()
    except subprocess.CalledProcessError as exc:
        print(f"Git commit failed: {exc}")
        return None


def git_reset(dry_run: bool = False) -> bool:
    """Discard current changes (git reset --hard HEAD~1)."""
    if dry_run:
        print("[dry-run] Would reset to previous commit")
        return True

    try:
        subprocess.run(["git", "reset", "--hard", "HEAD~1"], check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError as exc:
        print(f"Git reset failed: {exc}")
        return False


def initialize_branch(tag: str, dry_run: bool = False) -> bool:
    """Initialize the autoresearch branch."""
    branch_name = f"autoresearch/{tag}"
    if dry_run:
        print(f"[dry-run] Would create branch: {branch_name}")
        return True

    try:
        subprocess.run(["git", "checkout", "-b", branch_name], check=True, capture_output=True)
        print(f"Created branch: {branch_name}")
        return True
    except subprocess.CalledProcessError:
        # Branch might already exist
        try:
            subprocess.run(["git", "checkout", branch_name], check=True, capture_output=True)
            print(f"Checked out existing branch: {branch_name}")
            return True
        except subprocess.CalledProcessError:
            print(f"Failed to create/checkout branch: {branch_name}")
            return False


def print_dashboard(results_file: str, n_recent: int = 10) -> None:
    """Print a summary dashboard of recent experiments."""
    if not Path(results_file).exists():
        print("No results yet.")
        return

    rows = []
    with open(results_file) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rows.append(row)

    if not rows:
        print("No experiments logged yet.")
        return

    print(f"\n{'='*70}")
    print(f"AUTORESEARCH DASHBOARD — {len(rows)} experiments total")
    print(f"{'='*70}")

    # Best experiment
    try:
        best = max(rows, key=lambda r: float(r.get("composite_score", "-999")))
        print(f"\nBest: commit={best['commit']}, composite={best['composite_score']}, "
              f"status={best['status']}\n  → {best['description']}")
    except (ValueError, KeyError):
        pass

    # Recent experiments
    print(f"\nRecent {min(n_recent, len(rows))} experiments:")
    print(f"{'Commit':>10}  {'Score':>10}  {'RMSE':>8}  {'Status':>8}  Description")
    print("-" * 70)
    for row in rows[-n_recent:]:
        print(f"{row.get('commit','?'):>10}  "
              f"{row.get('composite_score','?'):>10}  "
              f"{row.get('rmse','?'):>8}  "
              f"{row.get('status','?'):>8}  "
              f"{row.get('description','')[:40]}")
    print()


def run_autoresearch_loop(
    max_experiments: int = MAX_OUTER_ITERATIONS,
    dry_run: bool = False,
    tag: str | None = None,
    description: str = "automated parameter sweep",
) -> None:
    """
    Main autoresearch loop for non-LLM parameter sweeps.

    This implements the inner loop: run → evaluate → keep/discard.
    The outer loop (structural proposals) requires the LLM agent.
    """
    if tag is None:
        tag = datetime.now().strftime("%b%d").lower()

    print(f"Starting autoresearch loop — tag={tag}, max_experiments={max_experiments}")
    print(f"Dry run: {dry_run}")

    # Initialize branch
    initialize_branch(tag, dry_run=dry_run)

    # Initialize results.tsv
    if not Path(RESULTS_TSV).exists():
        with open(RESULTS_TSV, "w") as f:
            f.write("\t".join(RESULTS_HEADER) + "\n")

    best_score = float("-inf")
    n_crashes = 0
    n_experiments = 0

    print("\nRunning baseline (no modifications to simulate.py)...")
    commit = get_current_commit()

    for experiment_num in range(1, max_experiments + 1):
        print(f"\n[{experiment_num}/{max_experiments}] Running experiment...")

        # Run simulation
        t_start = time.time()
        success, log_path = run_simulation_subprocess()
        elapsed = time.time() - t_start
        print(f"  Simulation completed in {elapsed:.1f}s, success={success}")

        # Parse scores
        if success:
            scores = parse_scores_from_log(log_path)
        else:
            scores = None

        if scores is None:
            status = "crash"
            n_crashes += 1
            print(f"  CRASH (n_crashes={n_crashes}). Check {log_path}")
            log_to_results_tsv(RESULTS_TSV, commit, None, "crash", description)

            if n_crashes > 3:
                print("Too many crashes. Stopping.")
                break
            continue

        composite = scores.get("composite_score", float("-inf"))
        print(f"  composite_score: {composite:.6f}")
        print(f"  rmse_proteomics: {scores.get('rmse_proteomics', 'N/A')}")
        print(f"  bounds_check:    {scores.get('bounds_check', 'N/A')}")

        # Keep or discard
        if composite > best_score:
            print(f"  IMPROVED: {composite:.6f} > {best_score:.6f}. Keeping.")
            best_score = composite
            status = "keep"
        else:
            print(f"  No improvement: {composite:.6f} <= {best_score:.6f}. Discarding.")
            status = "discard"
            if not dry_run:
                git_reset(dry_run=dry_run)

        log_to_results_tsv(RESULTS_TSV, commit, scores, status, description)
        n_experiments += 1

        # Print dashboard every 5 experiments
        if n_experiments % 5 == 0:
            print_dashboard(RESULTS_TSV)

        # In a real LLM loop, the agent would now propose the next change.
        # For this automated loop, we just re-run (useful for parameter sweep scripts).
        # To add parameter perturbations here, modify simulate.py programmatically.

    print("\nAutoresearch loop complete.")
    print_dashboard(RESULTS_TSV)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Long-COVID autoresearch loop controller"
    )
    parser.add_argument("--max-experiments", type=int, default=MAX_OUTER_ITERATIONS,
                        help="Maximum number of experiments to run")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run without git operations")
    parser.add_argument("--tag", type=str, default=None,
                        help="Branch tag (default: current date)")
    parser.add_argument("--dashboard", action="store_true",
                        help="Print results dashboard and exit")
    args = parser.parse_args()

    if args.dashboard:
        print_dashboard(RESULTS_TSV)
        return

    run_autoresearch_loop(
        max_experiments=args.max_experiments,
        dry_run=args.dry_run,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
