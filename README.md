# Long-COVID Autoresearch

An LLM-guided autoresearch loop for building a multi-scale causal model of long-COVID,
connecting complement dysregulation and coagulation to neuroinflammation via
blood-brain barrier disruption. Adapts Karpathy's autoresearch pattern for
computational biology.

**Core hypothesis**: The self-reinforcing complement-coagulation-**mast cell**-BBB feedback cycle
drives persistent neuroinflammation in long-COVID. Mast cells are the missing amplification node:
activated by C5a (0.65 nM in long-COVID, exceeding the 0.47 nM EC50) and thrombin (PAR1),
they release tryptase which cleaves C3/C5 directly — creating a positive feedforward loop that
sustains complement dysregulation independently of the initial viral trigger.
Identifying the minimal intervention that breaks this cycle — computationally, before expensive
clinical trials — is the goal.

---

## The three-file philosophy (adapted for biology)

| File | Role | Who modifies |
|---|---|---|
| `evaluate.py` | **Locked.** Scores simulation output against Zurich Cohort reference data. Defines `composite_score` — the single scalar the loop optimizes. | No one (human locks it) |
| `simulate.py` | **Agent-editable.** Full multi-scale ODE simulation: coagulation + complement SBML models + de novo BBB module. | LLM agent |
| `program.md` | **Human-editable.** Research instructions, biological knowledge, experiment strategy. | Human researcher |
| `results.tsv` | Experiment log (not committed). | Both |

The LLM edits `simulate.py`, runs it, sees the `composite_score`, keeps or discards.
Repeat. This is exactly Karpathy's autoresearch loop — just with ODEs instead of transformers.

---

## Quick start

```bash
# 1. Install dependencies (requires Python 3.11+)
pip install -e .
# or with uv:
uv sync

# 2. Verify imports
python -c "import evaluate; import simulate; print('imports OK')"

# 3. Run the baseline simulation
python simulate.py

# 4. Run tests (no external dependencies needed)
python -m pytest tests/ -x --tb=short

# 5. Start the agent loop (with Claude Code)
# Open program.md in Claude and say:
# "Have a look at program.md and let's kick off a new autoresearch experiment!"
```

### With real data (optional — code degrades gracefully without it)

```bash
# Download Zurich Cohort (manual — requires Mendeley account)
# URL: https://data.mendeley.com/datasets/dvf6yvrg4x/1
# Place Excel files in: ./data/zurich_cohort/

# Download brain scRNA-seq (manual — from NCBI GEO)
# GEO: GSE159812 (Yang et al. 2021)
# Place h5ad file in: ./data/scrna_gse159812/
```

---

## Design philosophy

**Why ODE simulation?** Cervia-Hasler et al. (Science 2024) provides quantitative
biomarker trajectories — fold-changes at acute and 6-month timepoints. These numbers
directly parameterize ODE models in a way that qualitative descriptions cannot.
The Hockin-Mann coagulation model (BIOMD335) and Liu2011 complement model (BIOMD303)
are peer-reviewed, published SBML models we load via BasiCO.

**Why autoresearch?** The BBB module does not exist as a validated SBML model.
It must be built from scratch. Rather than a one-time literature search,
the LLM iterates: proposes a mechanistic hypothesis, implements it, scores it against
real patient data, and keeps or discards. The result is not just a model — it's a
trajectory of scientific reasoning, committed to git.

**Why human-in-the-loop?** Biology is different from LLM training. Structural model
changes (adding a new ODE module) may make the model numerically unstable, biologically
implausible, or overfit to one patient group. Human review at structural checkpoints (G1-G4)
prevents the loop from optimizing its way into pathology.

---

## Repository structure

```
longcovid-autoresearch/
├── README.md                    # this file
├── pyproject.toml               # uv-managed dependencies
├── config.py                    # all environment-specific settings (update this on target machine)
├── program.md                   # agent research instructions
│
├── evaluate.py                  # LOCKED scoring harness (Zurich Cohort reference)
├── simulate.py                  # AGENT-EDITABLE multi-scale ODE simulation
├── orchestrator.py              # automated outer-loop controller
├── results.tsv                  # experiment log (not committed)
│
├── src/
│   ├── data/
│   │   ├── zurich_loader.py     # Zurich Cohort SomaScan proteomics loader
│   │   ├── biomodels_loader.py  # BioModels SBML loading via BasiCO
│   │   └── scrna_loader.py      # Brain scRNA-seq (GSE159812) loader
│   ├── causal/
│   │   ├── discovery.py         # PC + DAGMA + bootstrap ensemble causal discovery
│   │   ├── dag_utils.py         # DAG manipulation utilities
│   │   └── evaluation.py        # DAG quality metrics (BIC, stability, pathway consistency)
│   ├── mechanistic/
│   │   ├── coagulation.py       # Hockin-Mann/Wajima SBML wrappers
│   │   ├── complement.py        # Liu2011/Caruso2020 complement wrappers
│   │   ├── bbb_module.py        # De novo BBB ODE module (tight junction + permeability + microglia)
│   │   ├── mast_cell_module.py  # Mast cell 4-ODE module (C5aR1/C3aR/PAR1 → Ca²⁺ → DG → histamine/tryptase)
│   │   ├── neuroinflammation.py # Microglial M1/M2 dynamics
│   │   ├── coupling.py          # Inter-module coupling equations
│   │   └── covid_params.py      # Published COVID-adapted parameter values
│   ├── foundation/
│   │   ├── geneformer_perturb.py # Geneformer in silico perturbation wrapper
│   │   └── scrna_analysis.py     # scRNA-seq preprocessing for foundation models
│   └── uq/
│       ├── conformal.py          # MAPIE conformal prediction wrappers
│       └── surrogate.py          # Neural ODE surrogate model
│
├── tests/                       # pytest test suite
├── notebooks/                   # Jupyter notebooks for exploration
├── docs/
│   ├── research_review.md       # Comprehensive literature review (long-COVID mechanisms + ML)
│   └── research_plan.md         # Execution plan (phases, loop definitions, tool specifics)
└── autoresearch/                # Karpathy's original autoresearch (read-only reference)
```

---

## Running on different hardware

### CPU only (development)
```python
# config.py:
DEVICE = "cpu"
GPU_MEMORY_GB = 0
```
Everything runs on CPU. Geneformer will be slow (minutes per perturbation batch).
All ODE simulation works on CPU.

### Single RTX 3090/4090 (recommended for Geneformer)
```python
# config.py:
DEVICE = "cuda:0"
GPU_MEMORY_GB = 24
```
Forward batch size of 32 for Geneformer fits in 24GB.
Neural ODE surrogate training runs comfortably.

### A100 80GB (for large-scale perturbation sweeps)
```python
# config.py:
DEVICE = "cuda:0"
GPU_MEMORY_GB = 80
```
Enables Geneformer fine-tuning and perturbation sweeps across thousands of genes.

---

## What needs updating when moving to target machine

Edit `config.py`:

1. `DATA_DIR` — path to dataset storage (needs ~100GB free)
2. `DEVICE` — "cpu" or "cuda:0" or "cuda"
3. `GPU_MEMORY_GB` — available VRAM
4. `NUM_WORKERS` — CPU dataloader workers
5. `SIMULATION_TIME_BUDGET` — adjust if machine is much faster/slower than baseline

Everything else reads from `config.py`.

---

## Composite score

`composite_score = -log(rmse + 1e-8) + 0.3*bounds_check + 0.2*pathway_consistency + 0.3*bistability_score`

**Higher is better.** This is the `val_bpb` equivalent — the single scalar the loop optimizes.

| Score range | Interpretation |
|---|---|
| `< 0` | Poor: high RMSE, few bounds satisfied |
| `0–3` | Baseline: simulation runs without crashing |
| `3–5` | Decent: reasonable protein trajectories |
| `5–7` | Good: matches Zurich quantitative targets |
| `> 7` | Excellent: bistability detected, all bounds satisfied |

---

## References

- Cervia-Hasler et al. *Science* 2024 — Zurich Cohort, complement as top long-COVID biomarker
- Greene et al. *Nature Neuroscience* 2024 — DCE-MRI confirmed BBB disruption in brain fog
- Thomas et al. *Nature Cardiovascular Research* 2024 — endothelial dysfunction markers
- Rubin et al. *Brain, Behavior, and Immunity* 2025 — >2yr elevated BBB permeability
- Ye et al. *PLOS Computational Biology* 2022 — COVID-adapted coagulation ODE model
- Baillie et al. *Med* 2024 — long-COVID C5a ~0.65 nM exceeds mast cell activation threshold
- Fukuoka et al. *Allergol Int* 2008 — tryptase-mediated C3/C5 cleavage kinetics
- Wechsler et al. *JACI* 2022 — active tryptase AUC = 0.84 for PASC (mast cell biomarker)
- Momtazmanesh et al. *Sci Rep* 2023 — famotidine 40 mg BID improves cognition (p < 0.001)
- Scher et al. *Nature Neuroscience* 2023 — 17 mast cells/mm² perivascular in human dura
- Karpathy autoresearch: `github.com/karpathy/autoresearch` (architectural inspiration)
- Talk2BioModels: `github.com/VirtualPatientEngine/AIAgents4Pharma` (SBML + LLM interface)
- Full literature review: [docs/research_review.md](docs/research_review.md)
- Execution plan: [docs/research_plan.md](docs/research_plan.md)

## Therapeutic simulation targets

| Intervention | Mechanism | Status |
|---|---|---|
| Eculizumab | C5 block (C5a + MAC) | Approved PNH/aHUS |
| Avacopan | C5aR1 antagonist | Approved ANCA vasculitis |
| Anti-fibrin 5B8 | Fibrin neuroinflammatory epitope | Phase 1 (Therini Bio) |
| Tocilizumab | IL-6 receptor block | Approved COVID-19 |
| Heparin | Antithrombin potentiation | Standard anticoagulant |
| **Famotidine** | **H2R antagonist (mast cell)** | **Cognitive RCT data (Momtazmanesh 2023)** |
| Dual H1/H2 blockade | Cetirizine + famotidine | Preclinical hypothesis |
| Cromolyn | Mast cell stabiliser | Preclinical hypothesis |
| Omalizumab | Anti-IgE (indirect MC effect) | Approved allergic asthma |
