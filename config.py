# config.py — All environment-specific settings. Update when deploying to target machine.
# This is the only file that needs updating when moving between machines.

import os

# === PATHS (update these on target machine) ===
DATA_DIR = "./data"                          # Where downloaded datasets live
ZURICH_DIR = f"{DATA_DIR}/zurich_cohort"    # Mendeley download location
SCRNA_DIR = f"{DATA_DIR}/scrna_gse159812"   # GEO download location
SBML_CACHE = f"{DATA_DIR}/sbml_models"      # Cached BioModels SBML files
RESULTS_DIR = "./results"                   # Experiment outputs
GENEFORMER_CACHE = f"{DATA_DIR}/geneformer" # Model weights cache

# === COMPUTE (update these on target machine) ===
DEVICE = "cpu"          # "cpu", "cuda", "cuda:0", etc.
GPU_MEMORY_GB = 0       # 0 for CPU-only, 24 for RTX 3090/4090, 80 for A100
NUM_WORKERS = 4         # Dataloader workers

# === SIMULATION BUDGETS ===
SIMULATION_TIME_BUDGET = 300     # seconds per inner-loop simulation run
MAX_INNER_ITERATIONS = 100       # parameter optimization iterations per proposal
MAX_OUTER_ITERATIONS = 50        # proposals before human checkpoint

# === AUTORESEARCH ===
RESULTS_TSV = "results.tsv"
RUN_LOG = "run.log"

# === SIMULATION DEFAULTS ===
DEFAULT_DURATION_DAYS = 180      # 6-month simulation window
DEFAULT_DT_DAYS = 0.5            # half-day time steps
DEFAULT_SOLVER = "BDF"           # stiff ODE solver

# === BIOMODELS IDs ===
BIOMD_COAGULATION_HOCKIN = 335   # Hockin-Mann extrinsic coagulation
BIOMD_COAGULATION_WAJIMA = 339   # Wajima full pathway
BIOMD_COMPLEMENT_LIU = 303       # Liu2011 classical/lectin complement
BIOMD_COMPLEMENT_CARUSO = "MODEL2206230002"  # Caruso2020 alternative + terminal

# === ZURICH COHORT DOWNLOAD ===
ZURICH_MENDELEY_URL = "https://data.mendeley.com/datasets/dvf6yvrg4x/1"
# After manual download from Mendeley, place Excel files in ZURICH_DIR

# === SCRNA-SEQ ===
SCRNA_GEO_ACCESSION = "GSE159812"  # Yang et al. 2021, brain COVID
# Download with: python -c "from src.data.scrna_loader import download_geo; download_geo()"

# === ENSURE DIRECTORIES EXIST ===
for _dir in [DATA_DIR, ZURICH_DIR, SCRNA_DIR, SBML_CACHE, RESULTS_DIR, GENEFORMER_CACHE]:
    os.makedirs(_dir, exist_ok=True)
