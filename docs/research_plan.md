# Autoresearch for long-COVID: an LLM-guided plan to model complement-coagulation-BBB-neuroinflammation

**The most impactful computational contribution to long-COVID research is an integrated causal model connecting complement dysregulation and coagulation to neuroinflammation via blood-brain barrier disruption — and no existing framework automates the iterative discover-simulate-evaluate cycle needed to build it.** This plan adapts Karpathy's autoresearch loop for computational biology, combining causal discovery on publicly available proteomics data, mechanistic ODE simulation via COPASI/BasiCO, and foundation-model perturbation predictions from Geneformer into a single LLM-orchestrated pipeline. The plan is executable today: all core data is openly available (Zurich Cohort on Mendeley, BioModels SBML models, GEO scRNA-seq), all key tools have Python APIs, and the architecture builds on Talk2BioModels — an existing LangGraph-based LLM-SBML interface that already solves the hardest integration problem.

---

## The autoresearch loop adapted for mechanistic biology

Karpathy's autoresearch operates on a devastatingly simple principle: the LLM edits one file (`train.py`), runs a locked evaluation (`prepare.py`), and keeps or discards changes based on a scalar metric (`val_bpb`). The loop runs indefinitely, using git as memory, producing ~12 experiments/hour. For computational biology, this maps to a **propose-simulate-evaluate** cycle where the LLM proposes parameter or structural changes to a mechanistic model, runs a simulation, and evaluates fit against experimental data.

The critical adaptation is that biology requires a **bilevel architecture** rather than a flat loop. The Scientific Generative Agent (SGA, ICML 2024, `github.com/PingchuanMa/SGA`) provides the right theoretical framing: the **outer level** (LLM) proposes discrete hypotheses — which species to include, which pathway connections to add, what structural form an equation takes — while the **inner level** (gradient-based or Bayesian optimizer) tunes continuous parameters (rate constants, initial concentrations) within each hypothesis. This prevents the LLM from wasting iterations on parameter tuning it cannot do well, while leveraging its strength in structural reasoning.

The orchestration layer is **LangGraph**, already proven with Talk2BioModels (`github.com/VirtualPatientEngine/AIAgents4Pharma`). Talk2BioModels wraps BasiCO/COPASI with LLM-callable tools for loading SBML models, running simulations, scanning parameters, and analyzing results. The autoresearch loop wraps this existing tool suite with an outer propose-evaluate controller.

### Core loop definition

```
OUTER LOOP (LLM-driven, ~2-4 iterations/day with human review):
  1. LLM reviews: current DAG structure, simulation fit metrics, 
     top-K best configurations, gap analysis
  2. LLM PROPOSES one of:
     (a) Add/remove species or reaction to mechanistic model
     (b) Modify DAG edge based on causal discovery output
     (c) Change boundary conditions or compartment coupling
     (d) Run Geneformer perturbation to predict downstream effects
  3. HUMAN REVIEW: Approve/reject/modify proposal (checkpoint)
  4. Execute approved proposal

  INNER LOOP (automated, ~50-200 iterations/proposal):
    4a. BasiCO parameter sweep or BayBE optimization
    4b. Run ODE simulation with candidate parameters
    4c. Evaluate against locked experimental reference data
    4d. If metric improved → KEEP; else → DISCARD
    4e. Record to results.tsv (git commit)
    
  5. LLM analyzes inner loop results, updates gap analysis
  6. Return to step 1
```

### Files and roles (mapped from autoresearch)

| Autoresearch file | Biology equivalent | Role |
|---|---|---|
| `train.py` | `model.xml` (SBML) + `simulate.py` | The editable model and simulation runner |
| `prepare.py` | `evaluate.py` | Locked evaluation against Zurich Cohort data |
| `program.md` | `program.md` | Research instructions, constraints, pathway biology |
| `results.tsv` | `results.tsv` | Experiment log with metrics per commit |
| `val_bpb` | Composite score (see metrics below) | Scalar optimization target |

---

## Phase 1 — causal scaffold from proteomics (weeks 1–4)

The first deliverable is a data-driven causal DAG over the complement-coagulation-endothelial axis, learned from the Zurich Cohort proteomics data. This DAG becomes the structural prior for the mechanistic model.

### Data acquisition (week 1)

**Primary dataset: Zurich Cohort (Cervia-Hasler et al., Science 2024)**
- URL: `https://data.mendeley.com/datasets/dvf6yvrg4x/1` (CC BY 4.0, open download)
- **5 Excel files**: SomaScan proteomics (>6,500 proteins, log10-transformed) at acute and 6-month timepoints for 113 COVID patients + 39 healthy controls; mass spectrometry at 6 months; aptamer annotations with UniProt/Entrez IDs
- **4 RDS files**: scRNA-seq of sorted monocytes (Seurat), flow cytometry, VirScan
- Analysis code: `github.com/BorgwardtLab/LongCOVID`
- Key proteins for subsetting: complement (C2, C5, Factor B, C5b-C6, C7, TCC), coagulation (Factor VIII, XI, fibrinogen-β, protein C, antithrombin III), endothelial (vWF, ADAMTS13, thrombospondin-1, ICAM-1), tissue injury (hemopexin, S100A8/A9)

**Supplementary proteomics: Talla et al. (Nature Communications 2023)**
- Olink Explore 1536 panel, 55 PASC patients + controls
- Code: `github.com/aifimmunology/PASC-proteomics-talla-vasaikar-et-al`
- Supplementary Data S2/S3 available with the paper

**Brain/BBB scRNA-seq: Yang et al. (Nature 2021)**
- GEO: GSE159812 — 65,309 single-nucleus transcriptomes, frontal cortex + choroid plexus, 8 COVID patients + 14 controls
- Includes endothelial cells, microglia, astrocytes with complement upregulation (C1S, C3)
- Interactive browser: `twc-stanford.shinyapps.io/scRNA_Brain_COVID19`

**Parallel track — RECOVER PIC-SURE access**: Submit dbGaP Data Access Request for clinical data. RECOVER does not currently release proteomics through PIC-SURE; biospecimen access requires Ancillary Studies Oversight Committee proposal. Python API: `pip install git+https://github.com/hms-dbmi/pic-sure-python-client.git`. Timeline: 1–4 weeks for dbGaP, longer for biospecimens.

### Causal discovery implementation (weeks 2–4)

**Step 1: Subset and preprocess** the Zurich SomaScan data to ~50–80 proteins spanning complement, coagulation, endothelial activation, and inflammation. Include binary long-COVID outcome labels. Standardize continuous variables.

**Step 2: Run multiple causal discovery algorithms** programmatically and aggregate:

- **causal-learn** (`pip install causal-learn`, MIT license): Run PC algorithm with Fisher-z test at α=0.05, then GES with BIC scoring. Clean Python API: `cg = pc(data, alpha=0.05, indep_test='fisherz')`. This is the primary discovery engine.
- **DAGMA** (`pip install dagma`, Apache 2.0): Continuous optimization, 10× faster than NOTEARS. `model = DagmaLinear(loss_type='l2'); W_est = model.fit(X, lambda1=0.02)`. Use for effect-size estimation after structure learning.
- **DAGBagM** (`devtools::install_github("jie108/dagbagM")`, R): Critical for mixed continuous protein abundances + binary clinical outcomes. Bootstrap aggregation with `hc_boot_parallel()` gives robust DAGs. Proven on CPTAC ovarian cancer proteomics with 260 protein nodes.
- **PCnt** (`devtools::install_github("zhu-yh1/PC-NOTEARS/PCnt")`, R): Hybrid PC+NOTEARS that was the top performer on biological benchmarks (Perturb-seq, eQTL). Run as `PC_nt(data, lambda=0.01, alpha=0.05)`.
- **gCastle** (`pip install gcastle`, Apache 2.0): Use for GPU-accelerated runs and for its built-in `MetricsDAG` evaluation.

**Step 3: Aggregate DAGs** using bootstrap frequency. An edge appears in the consensus DAG if it is present in ≥3/5 algorithms or ≥70% of bootstrap replicates. Weight edges by average effect size from DAGMA/PCnt.

**Step 4: Inject biological prior knowledge** as whitelist/blacklist constraints. Whitelist: complement C3→C5 activation, thrombin→fibrin, TF→FXa. Blacklist: edges contradicting known pathway directionality. Both DAGBagM and causal-learn support these constraints programmatically.

### Autoresearch loop for Phase 1

The LLM iterates over causal discovery hyperparameters and variable subsets:

```
PROPOSE: LLM selects {algorithm, alpha, lambda, variable_subset}
EXECUTE: Run causal discovery, produce adjacency matrix
EVALUATE: 
  - BIC score on held-out data (lower = better)
  - Edge stability across 100 bootstrap resamples (higher = better)
  - Pathway consistency score: fraction of edges concordant with 
    KEGG/Reactome prior knowledge (0-1 scale)
  - Composite = -BIC_normalized + 0.3*stability + 0.2*pathway_consistency
DECIDE: Keep if composite improved; discard otherwise
HUMAN CHECKPOINT: Review consensus DAG before proceeding to Phase 2
```

**Evaluation metrics for causal models** (implemented via gCastle `MetricsDAG`): Structural Hamming Distance (SHD), F1-directed, false discovery rate (FDR), true positive rate (TPR). When no ground truth is available, use **BIC**, **cross-validated log-likelihood**, and **Structural Intervention Distance (SID)** for causal meaningfulness.

---

## Phase 2 — mechanistic ODE model assembly (weeks 3–8)

### Available SBML building blocks

Four validated models from BioModels form the mechanistic core, all loadable via BasiCO:

**Coagulation cascade:**
- **Hockin-Mann (BIOMD0000000335)**: 34 ODEs, 42 rate constants. Extrinsic pathway from tissue factor through thrombin generation. `load_biomodel(335)` in BasiCO.
- **Wajima (BIOMD0000000339)**: Both extrinsic and intrinsic pathways, protein C/S system, warfarin effects. More comprehensive. `load_biomodel(339)`.
- **Chatterjee (BIOMD0000000365)**: Extends Hockin-Mann with intrinsic pathway, platelet activation, FXII pathway. `load_biomodel(365)`.

**Complement activation:**
- **Liu2011 (BIOMD0000000303)**: Classical/lectin pathway. C1→C4→C2→C3 convertase→C3 cleavage, with C4BP regulation. `load_biomodel(303)`.
- **Caruso2020 (MODEL2206230002)**: Alternative pathway + terminal pathway (MAC formation), calibrated for PNH/eculizumab. `load_biomodel('MODEL2206230002')`.

**Critical gap — no BBB/neuroinflammation SBML model exists.** This module must be built de novo. The required components, based on the literature:
- Cytokine-driven tight junction disruption: TNF-α, IL-1β, IL-6 → NF-κB → MMP-2/9 → degradation of ZO-1, claudin-5, occludin
- Complement-mediated endothelial permeability: C5a → C5aR signaling → barrier function loss; MAC (C5b-9) deposition
- Thrombin-PAR1 signaling on brain endothelial cells
- BBB permeability as a continuous variable (0 = intact, 1 = fully disrupted) governing neuroinflammatory mediator flux

### Model assembly strategy

Use **BasiCO** (`pip install copasi-basico`) as the simulation engine and **sbmodelr** (`github.com/copasi/sbmodelr`) to couple compartmental models:

```python
from basico import *

# Load coagulation module
load_biomodel(335)  # Hockin-Mann
coag_result = run_time_course(duration=600, intervals=100)

# Load complement module  
load_biomodel(303)  # Liu2011 classical/lectin
comp_result = run_time_course(duration=600, intervals=100)

# Parameter sweeps for COVID-19 adaptation
set_scan_settings(
    subtask=T.TIME_COURSE,
    scan_items=[{'type': 'scan', 'parameter': 'Values[TF_concentration]',
                 'min': 1, 'max': 50, 'num_steps': 20}])
```

**COVID-19 parameter adaptation**: Increase tissue factor (TF) 2–5× above baseline, decrease antithrombin III by 30–50%, increase fibrinogen 2×, increase C3/C5 activation rates. These modifications reflect the hypercoagulable, complement-activated state documented in Cervia-Hasler et al.

**Coupling strategy**: The complement output (C5a concentration, MAC formation rate) feeds into the coagulation module (endothelial TF expression) and the BBB module (permeability). Thrombin output from coagulation feeds back to complement (thrombin cleaves C3/C5 directly) and to BBB (PAR1 signaling). This creates the self-reinforcing thromboinflammatory cycle that is the central modeling target.

### Autoresearch loop for Phase 2

```
PROPOSE: LLM suggests one of:
  (a) Add a coupling equation between modules
  (b) Modify a rate constant range for COVID-19 adaptation
  (c) Add/remove a species from the BBB module
  (d) Change ODE functional form (e.g., Hill vs. mass-action)
SIMULATE: BasiCO runs time-course (5-10 min budget per run)
EVALUATE:
  - RMSE of simulated protein trajectories vs. Zurich Cohort 
    acute→6-month data (lower = better)
  - Steady-state complement/coagulation levels within 
    physiological bounds (binary pass/fail)
  - Qualitative behavior: does the model exhibit bistability 
    (self-sustaining vs. resolving) as observed clinically?
  - Composite = -log(RMSE) + 0.5*bounds_pass + 0.3*bistability_score
INNER OPTIMIZATION: BayBE or BasiCO parameter scan optimizes 
  continuous parameters within each structural proposal
HUMAN CHECKPOINT: Review model structure after each module coupling
```

### Talk2BioModels integration

The LLM interacts with SBML models through Talk2BioModels' existing tool suite. A typical autoresearch iteration looks like natural language commands that Talk2BioModels translates to BasiCO API calls:

```
LLM: "Load the Hockin-Mann coagulation model (BIOMD335). 
      Set tissue factor concentration to 25 pM (COVID-adapted). 
      Run a 600-second time course. 
      Plot thrombin concentration over time."
→ Talk2BioModels executes via BasiCO
→ Returns DataFrame + plot
→ LLM compares thrombin peak timing to clinical reference
→ LLM proposes next parameter adjustment
```

This eliminates the need to build a custom LLM-simulation interface from scratch. The gap is closing the loop — adding the outer autoresearch controller that tracks experiments, maintains the results.tsv, and implements keep/discard logic. This controller should be built as a **LangGraph workflow** with nodes for propose, simulate, evaluate, and decide.

---

## Phase 2b — mast cell module integration (weeks 5–8)

### Why a dedicated phase

The mast cell module is not a simple parameter change — it introduces a **new topological node** that closes the complement-coagulation feedback loop through a biologically distinct mechanism. The feedforward through tryptase (C3/C5 cleavage) creates a second positive loop that can sustain complement dysregulation independently of continued viral trigger. This warrants a dedicated integration phase between the BBB assembly (Phase 2) and Geneformer perturbation (Phase 3).

### Implementation

The 4-ODE mast cell module is implemented in `src/mechanistic/mast_cell_module.py`:

- **State variables**: R_act (receptor activation, weighted C5aR1/C3aR/PAR1), Ca_i (intracellular Ca²⁺, μM), DG (degranulation fraction), H (free histamine, nM)
- **Derived mediators**: tryptase (nM), heparin (U/mL), MC C3 autocrine (nM)
- **Coupling outputs**: `get_MC_complement_feedback()`, `get_MC_coagulation_effect()`, `get_MC_BBB_effect()`, `get_MC_neuro_effect()`
- **Therapeutic functions**: `apply_famotidine()`, `apply_h1h2_dual_blockade()`, `apply_mc_stabilizer()`, `apply_omalizumab()`

### Autoresearch loop for Phase 2b

```
PROPOSE: LLM selects one of the MC_PROPOSALS from orchestrator.py
SIMULATE: run_simulation() with mast cell module wired into simulate.py
EVALUATE:
  - mc_activation_threshold_check: MC_R_act late-state > 0.30 (C5a > 0.47 nM EC50)
  - tryptase_feedback_boundedness_check: amplification ratio < 10
  - composite_score includes 0.1*mc_activation + 0.1*mc_tryptase_bounded
HUMAN CHECKPOINTS (from program.md):
  G3b — after first wiring of run_mast_cell_module() in simulate.py
  G3c — after first famotidine intervention simulation
```

### Clinical validation benchmarks for Phase 2b

| Target metric | Reference value | Source |
|---|---|---|
| MC_R_act late-state | 0.4–0.7 (MCAS subtype) | Baillie 2024 (C5a 0.65 nM > EC50 0.47 nM) |
| Active tryptase AUC | 0.84 (PASC vs. recovered) | Wechsler et al. JACI 2022 |
| Famotidine MMSE/MoCA | p < 0.001 improvement | Momtazmanesh et al. Sci Rep 2023 |
| MC-off subtype (no tryptase) | MC_R_act < 0.1 when cells_per_mL=1e3 | Lenning 2024 (negative n=48) |
| Tryptase t½ | 20–30 min (active enzyme) | Schwartz et al. 1987 |
| C3a feedforward delay | 20 min | Fukuoka et al. 2008 |
| C5a feedforward delay | 40 min | Fukuoka et al. 2008 |

### Updated intervention menu for Phase 4 (including MC targets)

| Intervention | Mechanism | MC relevance | Implementation |
|---|---|---|---|
| Eculizumab | Anti-C5 mAb | Reduces MC activation via C5aR1 | `covid_params.py` |
| Avacopan | C5aR1 antagonist | Directly blocks MC C5aR1 | `covid_params.py` |
| Anti-fibrin 5B8 | Fibrin neuroinflammation | Secondary MC via fibrin-MC crosstalk | `covid_params.py` |
| Tocilizumab | Anti-IL-6R | Reduces MC C3 autocrine (TNF/IL-4 fold) | `covid_params.py` |
| Heparin | Antithrombin | Partially offset by MC heparin release | `covid_params.py` |
| **Famotidine** | **H2R antagonist** | **Blocks MC histamine CNS effects** | `mast_cell_module.apply_famotidine()` |
| **Dual H1/H2** | **H1R + H2R block** | **Broader MC histamine block** | `mast_cell_module.apply_h1h2_dual_blockade()` |
| **Cromolyn** | **MC stabiliser** | **Prevents degranulation** | `mast_cell_module.apply_mc_stabilizer()` |
| **Omalizumab** | **Anti-IgE** | **Indirect MC effect** | `mast_cell_module.apply_omalizumab()` |

---

## Phase 3 — foundation model perturbation predictions (weeks 5–10)

### Geneformer V2 setup

**Repository**: `https://huggingface.co/ctheodoris/Geneformer` (Apache 2.0)
**Model**: 20-layer, **~95M parameters**, pretrained on 104M single cells, 4096-token context window
**Compute**: Runs on a single **RTX 3090/4090** (24GB VRAM) for inference and in silico perturbation. The model is small (~1GB in FP32). Forward batch size of 32 fits comfortably. An **A100** is recommended for large-scale perturbation sweeps (>10K cells) or fine-tuning.

**Workflow for complement/coagulation perturbation:**

```python
from geneformer import TranscriptomeTokenizer, InSilicoPerturber

# Step 1: Tokenize endothelial scRNA-seq data (e.g., from GSE159812)
tk = TranscriptomeTokenizer({"cell_type": "cell_type"}, nproc=4)
tk.tokenize_data("path/to/endothelial_h5ad/", "tokenized_output/", "bbb_endo")

# Step 2: In silico perturbation — delete complement genes
isp = InSilicoPerturber(
    perturb_type="delete",
    genes_to_perturb=["ENSG00000125730",  # C3
                       "ENSG00000106804",  # C5  
                       "ENSG00000000971",  # CFH
                       "ENSG00000178568"],  # THBD
    model_type="Pretrained",
    filter_data={"cell_type": ["Endothelial"]},
    cell_states_to_model={"state_key": "disease", 
                          "start_state": "COVID", 
                          "goal_state": "healthy"},
    max_ncells=2000,
    forward_batch_size=32,
    emb_layer=-1
)
isp.perturb_data("ctheodoris/Geneformer", "tokenized_output/", 
                  "perturbation_results/", "complement_perturb")
```

**Critical caveat**: Nature Methods (August 2025, Ahlmann-Eltze et al.) showed that current foundation models including Geneformer and scGPT **do not outperform simple linear baselines** for gene perturbation prediction. This means Geneformer predictions should be treated as **hypothesis-generating priors**, not ground truth. The autoresearch loop should validate Geneformer-predicted downstream effects against the mechanistic ODE model and available experimental data.

### Integration into the autoresearch loop

Geneformer serves as an **oracle for structural hypotheses**: when the LLM needs to decide which downstream genes are affected by deleting C5 in endothelial cells, it queries Geneformer rather than relying solely on pathway databases. The predicted gene shifts inform which species to add to the BBB ODE module.

```
PROPOSE: LLM identifies a knowledge gap (e.g., "what happens 
         downstream of C5a receptor activation in brain endothelium?")
EXECUTE: Run Geneformer in silico perturbation for C5/CFH deletion
EVALUATE: 
  - Embedding shift magnitude (cosine distance, pre→post perturbation)
  - Top 50 genes with largest expression rank changes
  - Overlap with known BBB tight junction genes (ZO-1, CLDN5, OCLN)
  - Concordance with Reactome C5a signaling pathway (Jaccard index)
INTEGRATE: LLM proposes new ODE species/reactions based on top hits
HUMAN CHECKPOINT: Review proposed model additions before implementation
```

### scRNA-seq data for endothelial perturbation

The Yang et al. dataset (GSE159812) provides brain endothelial cell transcriptomes from COVID patients, but **no Perturb-seq data exists for complement/coagulation genes in endothelial cells**. This means Geneformer predictions are zero-shot. scGPT (`pip install scgpt`, `github.com/bowang-lab/scGPT`) requires GEARS-formatted perturbation training data and thus cannot be applied directly without fine-tuning on available perturbation datasets (K562, RPE1) and attempting cross-cell-type transfer. **Geneformer is the recommended starting point** due to its simpler API and pretrained perturbation capabilities.

---

## Phase 4 — integrated model and therapeutic target ranking (weeks 8–14)

### Model integration architecture

The integrated model has three coupled compartments:

```
PLASMA COMPARTMENT          PERIVASCULAR MC            BBB COMPARTMENT           CNS COMPARTMENT
├─ Complement ODEs          ├─ Receptor activation     ├─ Endothelial cell       ├─ Microglia activation
│  (Liu2011 + Caruso2020)   │  (C5aR1/C3aR/PAR1)      │  state model            │  (de novo ODEs)
├─ Coagulation ODEs         ├─ Calcium dynamics        ├─ Tight junction          ├─ Cytokine diffusion
│  (Hockin-Mann/Wajima)     │  (IP3R/CRAC)             │  integrity ODEs         │  (TNF-α, IL-1β, IL-6)
├─ Platelet activation      ├─ Degranulation           ├─ Permeability           ├─ Neuronal damage
│  (Chatterjee extension)   │  (histamine/tryptase)    │  function               │  markers
└─ Cytokine production      └─ Heparin/C3 autocrine   └─ Leukocyte              └─ Complement in CNS
                                                           transmigration             (local C3/C1q)

Coupling edges (from Phase 1 causal DAG + Phase 2b mast cell):
  Complement C5a ──→ MC C5aR1 activation ──→ degranulation
  Complement C3a ──→ MC C3aR activation ──→ degranulation (additive)
  Thrombin ──→ MC PAR1 activation ──→ degranulation (+ GRK desensitisation)
  MC tryptase ──→ C3/C5 cleavage ──→ MORE complement (feedforward loop)
  MC C3 autocrine ──→ tryptase substrate (sustains loop without viral input)
  MC histamine (H1R) ──→ BBB tight junction disruption ↑
  MC tryptase (PAR2) ──→ MMP-9 → TJ protein cleavage ↑
  MC heparin ──→ partial thrombin inhibition (counterweight)
  Complement C5a ──→ BBB permeability ↑
  Complement MAC ──→ Endothelial activation ──→ TF expression ↑
  Thrombin ──→ C3/C5 cleavage (bypass) ──→ More complement
  Thrombin ──→ PAR1 on endothelium ──→ BBB permeability ↑
  BBB permeability ──→ Plasma proteins enter CNS ──→ Neuroinflammation
  Microglial TNF-α ──→ MC C3 secretion ×8.5 (TNF-driven autocrine)
  Microglial cytokines ──→ Further BBB damage (positive feedback)
```

### Therapeutic intervention simulation

The model's primary value is predicting which interventions most effectively break the self-reinforcing thromboinflammatory cycle. Target interventions to simulate:

- **Complement inhibitors**: Eculizumab (anti-C5, blocks MAC formation) — set C5 cleavage rate to zero. Avacopan (C5aR1 antagonist) — block C5a signaling only.
- **Anti-fibrin therapy**: Set fibrin polymerization rate to zero or reduce by 90%.
- **Combined complement + anticoagulation**: Simultaneously block C5 and add heparin (reduce thrombin generation by 80%).
- **Anti-IL-6**: Tocilizumab — reduce IL-6-mediated BBB disruption.
- **Each intervention simulated as**: parameter modification → 6-month time course → measure: (1) time to BBB permeability normalization, (2) peak neuroinflammatory cytokine level in CNS, (3) whether bistable switch flips from "persistent" to "resolving" state.

### Autoresearch loop for intervention ranking

```
PROPOSE: LLM selects intervention type and magnitude from a 
         predefined menu of 20 therapeutic strategies
SIMULATE: BasiCO runs 6-month time course with intervention 
         applied at day 30 (modeling delayed treatment)
EVALUATE:
  - BBB recovery time (days to permeability < 0.2)
  - CNS cytokine AUC (area under curve, lower = better)
  - Bistability flip probability (from parameter sensitivity)
  - Composite therapeutic score = w1*recovery + w2*cytokine + w3*flip
RANK: Maintain ranked list of interventions by composite score
ITERATE: LLM proposes combination therapies based on top singles
HUMAN CHECKPOINT: Review intervention ranking and clinical plausibility
```

---

## Uncertainty quantification throughout the loop

Every simulation output carries uncertainty bands computed via **MAPIE** (`pip install mapie`, BSD-3) or **crepes** (`pip install crepes`, BSD-3). The approach:

1. **Train a surrogate model** (random forest or neural ODE via `torchdiffeq`) mapping parameter vectors to simulation outputs (thrombin peak, BBB permeability trajectory, complement activation time).
2. **Calibrate with conformal prediction**: `MapieRegressor(surrogate, method='plus', cv=5)` produces prediction intervals at any confidence level.
3. **Use interval width as an exploration signal**: Parameters with wide prediction intervals are high-value targets for the next simulation run (active learning).
4. **Semi-online calibration** (via crepes): As new simulation results arrive, update the calibration set without retraining the surrogate.

For time-series UQ specifically, the **conformal PID controller** (`github.com/aangelopoulos/conformal-time-series`) dynamically adjusts prediction quantiles to maintain desired coverage as the simulation progresses through time.

**Neural ODE surrogates** (`pip install torchdiffeq`) replace expensive multi-compartment ODE solves when the autoresearch loop needs rapid inner-loop iterations. Train on ~500-1000 full simulations, then use the surrogate for exploration, falling back to the full model for validation of promising candidates. DeepXDE (`pip install deepxde`) provides physics-informed alternatives that embed ODE constraints directly into the neural network.

---

## Software architecture and compute requirements

### Minimal viable stack (single GPU, local)

```
Python environment:
├── copasi-basico          # ODE simulation engine
├── causal-learn           # Causal discovery (PC, GES)
├── dagma                  # Fast DAG learning
├── gcastle                # DAG metrics + GPU algorithms
├── mapie                  # Conformal prediction UQ
├── crepes                 # Additional conformal methods  
├── torchdiffeq            # Neural ODE surrogates
├── geneformer             # Foundation model perturbation
├── langchain + langgraph  # LLM orchestration
├── scanpy + anndata       # scRNA-seq processing
├── bayesian-optimization  # Inner loop parameter tuning
├── baybe                  # Bayesian experiment design
└── pysb                   # PySB rule-based MC signalling (optional; for BioNetGen BNGL export)

Hardware minimum: 
  - 1× RTX 3090/4090 (24GB) for Geneformer inference
  - 32GB RAM for proteomics processing
  - 100GB disk for datasets + model checkpoints
```

### Cloud HPC configuration (for Phase 4 scale-up)

```
  - 1× A100 80GB for Geneformer fine-tuning + large perturbation sweeps
  - 8-core CPU node for PhysiBoSS agent-based simulations
  - Parameter sweep parallelism via BasiCO + multiprocessing
  - Total estimated cloud cost: ~$500-1000 for full pipeline
```

### Key repo URLs consolidated

| Component | URL | Install |
|---|---|---|
| Talk2BioModels | `github.com/VirtualPatientEngine/AIAgents4Pharma` | pip install from repo |
| BasiCO | `github.com/copasi/basico` | `pip install copasi-basico` |
| causal-learn | `github.com/py-why/causal-learn` | `pip install causal-learn` |
| DAGMA | `github.com/kevinsbello/dagma` | `pip install dagma` |
| PCnt | `github.com/zhu-yh1/PC-NOTEARS` | R: `install_github()` |
| DAGBagM | `github.com/jie108/dagbagM` | R: `install_github()` |
| gCastle | `github.com/huawei-noah/trustworthyAI/tree/master/gcastle` | `pip install gcastle` |
| Geneformer | `huggingface.co/ctheodoris/Geneformer` | pip from HF |
| PhysiBoSS | `github.com/PhysiBoSS/PhysiBoSS` | C++ build |
| MAPIE | `github.com/scikit-learn-contrib/MAPIE` | `pip install mapie` |
| torchdiffeq | `github.com/rtqichen/torchdiffeq` | `pip install torchdiffeq` |
| DeepXDE | `github.com/lululxvi/deepxde` | `pip install deepxde` |
| SGA | `github.com/PingchuanMa/SGA` | clone + install |
| Zurich data | `data.mendeley.com/datasets/dvf6yvrg4x/1` | Direct download |
| Brain scRNA-seq | GEO: GSE159812 | GEO download |
| BioModels coagulation | BIOMD0000000335, 339, 365 | `load_biomodel()` |
| BioModels complement | BIOMD0000000303, MODEL2206230002 | `load_biomodel()` |
| BioNetGen/BNGL | `github.com/RuleWorld/bionetgen` | For MC rule-based model (optional) |
| PySB | `pysb.org` / `github.com/pysb/pysb` | Python rule-based systems biology |

---

## Human-in-the-loop checkpoints and approval gates

The plan defines **9 explicit approval checkpoints** where the LLM pauses and presents findings for human review:

| Gate | Phase | Decision | Criteria |
|---|---|---|---|
| **G1** | End of Phase 1 | Approve consensus causal DAG | DAG passes biological plausibility review; key complement→coagulation→endothelial edges present |
| **G2** | Phase 2 start | Approve SBML model selection | Confirm Hockin-Mann + Liu2011 as base models; approve COVID parameter ranges |
| **G3** | Phase 2 mid | Approve BBB module design | Review de novo ODE equations for tight junction disruption |
| **G3b** | Phase 2b | Approve MC module wiring | MC_R_act > 0.3 in steady state; tryptase bounded; mc_activation_threshold_check passes |
| **G3c** | Phase 2b | Approve first MC intervention | Famotidine reduces MC_histamine_nM; BBB_permeability endpoint decreases; consistent with Momtazmanesh 2023 |
| **G4** | Phase 2 end | Approve coupled model | Full 4-compartment model (plasma+MC+BBB+CNS) reproduces qualitative clinical trajectory |
| **G5** | Phase 3 | Approve Geneformer predictions | Review top gene hits for biological plausibility; MC genes (KIT, TPSAB1, C5AR1) show expected shifts |
| **G6** | Phase 4 mid | Approve intervention shortlist | Review top 5 therapeutic interventions including MC-targeted agents for clinical relevance |
| **G7** | Phase 4 end | Approve final model and ranking | Full model with UQ passes all validation criteria; MC subtype produces distinct tryptase trajectory |

Between checkpoints, the inner loop runs autonomously. The LLM logs every experiment to `results.tsv` with git commits. The human can inspect the log at any time but only needs to actively review at gates.

---

## What makes this plan novel and why existing tools are not enough

No existing system performs autonomous closed-loop biological ODE simulation optimization with an LLM. **Talk2BioModels** has the simulation interface but is human-in-the-loop chat. **AI Scientist v2** has the autonomous loop but targets ML experiments, not biological simulation. **SGA** has the right bilevel optimization theory but was demonstrated on physics, not biology. The **BioResearcher** framework (`github.com/XMUDM/BioResearcher`) automates dry-lab bioinformatics but executes protocols once rather than iterating. The **FutureHouse Robin** system orchestrates multi-agent scientific discovery but relies on wet-lab execution.

This plan bridges these gaps by composing existing pieces: LangGraph orchestration from Talk2BioModels, bilevel propose-optimize structure from SGA, tree-search experiment management from AIDE (`github.com/WecoAI/aideml`), and the keep/discard simplicity from Karpathy's autoresearch. The biological novelty — coupling complement, coagulation, and BBB disruption models into a single ODE system and using causal discovery to constrain the structure — has not been attempted computationally.

The key risk is the **BBB module**, which must be built from scratch since no SBML model exists. The mitigation strategy is to start with a minimal 3-ODE BBB module (cytokine input → tight junction integrity → permeability output) and let the autoresearch loop elaborate it based on Geneformer predictions and causal DAG edges. This bottom-up construction, guided by data rather than exhaustive literature review, is exactly what the autoresearch paradigm enables.

## Conclusion

This plan transforms an intractable multi-scale modeling problem into a structured sequence of automatable steps, each with clear inputs, outputs, and evaluation criteria. The most important immediate actions are downloading the Zurich Cohort data from Mendeley, installing BasiCO and causal-learn, and building the LangGraph autoresearch controller on top of Talk2BioModels' existing tool suite. Within 14 weeks, the pipeline should produce a ranked list of therapeutic interventions — complement inhibitors, anti-fibrin agents, mast-cell-targeted agents (famotidine, cromolyn, dual H1/H2 blockade), or combinations — predicted to most effectively break the thromboinflammatory cycle driving long-COVID neuroinflammation. The model's predictions, with conformal uncertainty bands, would directly inform clinical trial design for interventions like eculizumab or avacopan in neurological long-COVID, and provide the first computational basis for stratifying patients into MC-dominant versus non-MC subtypes before treatment — an area where no computational guidance currently exists.

The addition of the mast cell module (Phase 2b) represents a critical upgrade: it closes the complement loop through tryptase-mediated C3/C5 cleavage, explains why circulating C5a levels in long-COVID (0.65 nM, Baillie 2024) persistently exceed the MC activation threshold (0.47 nM EC50), and provides a biologically grounded mechanism for the cognitive improvements seen with famotidine (Momtazmanesh 2023). No existing long-COVID computational model includes this node.