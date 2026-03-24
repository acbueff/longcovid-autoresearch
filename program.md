# program.md — Research instructions for the long-COVID autoresearch agent

This is the instruction file for the LLM agent running the long-COVID autoresearch loop.
Read this file carefully before starting. It is the biology equivalent of Karpathy's `program.md`.

---

## Setup

To start a new experiment run, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g., `mar24`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current main.
3. **Read the in-scope files** — read all three in order:
   - `evaluate.py` — locked evaluation harness. Understand the scoring functions. **Do not modify.**
   - `simulate.py` — the file you will modify. Study its structure carefully.
   - `src/mechanistic/covid_params.py` — parameter reference. You may read but not modify.
4. **Verify environment**: Run `python -c "import evaluate; import simulate; print('imports OK')"`.
   If this fails, read the error and fix the import issue before proceeding.
5. **Initialize results.tsv**: Create with just the header row:
   `commit\tcomposite_score\trmse\tbounds_pass\tbistability\tstatus\tdescription`
6. **Establish baseline**: Run the unmodified simulation and record the baseline score.
7. **Confirm and go**: Confirm the baseline score looks reasonable (should not be `-inf`).

---

## Domain knowledge — long-COVID biology primer

### The self-reinforcing thromboinflammatory cycle

The core pathological mechanism is a **positive feedback loop**:

```
Complement activation
    ↓ C5a + MAC (C5b-9)
Endothelial activation → TF expression ↑
    ↓
Coagulation cascade → Thrombin ↑
    ↓ (thrombin directly cleaves C3/C5 — bypass activation)
More complement activation   ←── (closes the loop)
    ↓
BBB disruption (TJ degradation via C5a + thrombin-PAR1)
    ↓
CNS complement + fibrinogen enter brain
    ↓
Microglial activation → TNF/IL-6 production
    ↓ (CNS cytokines further degrade BBB)
More BBB disruption  ←── (second positive feedback loop)
```

The model must reproduce this bistable behavior: some patients resolve, others persist.

### Quantitative targets (from Cervia-Hasler et al., Science 2024)

These are the values `evaluate.py` scores against. At 6 months, active long-COVID patients show:

**Complement** (fold-change over healthy):
- TCC/C5b-9: ~1.8x
- C3d: ~1.5x
- Factor B: ~1.3x
- C5a: ~1.6x

**Coagulation** (% of normal):
- Factor VIII: 195%
- vWF: 200%
- Antithrombin III: 74% (depleted)
- Protein C: 61% (depleted)
- Fibrinogen: 150%

**BBB/neurological** (from Greene et al., Nat Neurosci 2024; Rubin et al., BBI 2025):
- BBB permeability: elevated >2 years
- GFAP: ~2.5x elevated
- NfL: elevated (neuronal injury)

### Key mechanistic constraints

1. **C3 activates before C5** (cascade ordering — enforced by `evaluate.py`)
2. **Thrombin generation follows tissue factor exposure** (not before)
3. **BBB disruption follows complement activation** (not simultaneously)
4. **Microglial activation follows BBB disruption** (requires permeability to rise first)
5. **The model should be bistable**: run from healthy IC → resolution; run from COVID IC → persistence

### Six intervention targets (for Phase 4)

1. Eculizumab: complete C5 block (`C5_cleavage_rate` × 0.0)
2. Avacopan: 90% C5aR1 block (`C5a_signaling` × 0.1)
3. Anti-fibrin 5B8: 90% fibrin neuroinflammatory block
4. Tocilizumab: 90% IL-6 receptor block
5. Heparin: 80% thrombin generation reduction
6. **Famotidine** (H2R antagonist, 40 mg BID): reduces histamine-driven BBB disruption and CNS effects; `apply_famotidine(params, dose_mg=40)` in `mast_cell_module.py`

---

## Mast cell biology constraints

**Mast cells are the missing amplification node.** They sit at the intersection of complement and coagulation, acting as both sensors and amplifiers of the thromboinflammatory cycle.

### Key facts for the model

1. **Receptor pharmacology (critical for parameter tuning)**
   - C5aR1 EC50 for Ca²⁺ = **0.47 nM** (Baillie 2024); long-COVID C5a ≈ **0.65 nM** — MCs ARE activated
   - C3aR EC50 = **23.57 nM** — much lower potency; dominated by C5aR1 at physiological concentrations
   - PAR1 (thrombin) EC50 ≈ **0.1 nM** — very potent, but subject to GRK desensitisation within 30 min
   - GRK2/3 desensitisation: PAR1 signalling declines ~50% within 30 min of sustained thrombin (model with exponential decay of PAR1_weight)

2. **Mediator kinetics (set time constants correctly)**
   - Histamine: peaks 5–6 min post-degranulation; t½ ≈ **12 min** (6%/min elimination); Vd = 59 L
   - Tryptase: peaks **15 min**; active enzyme t½ ≈ 20–30 min
   - Tryptase → C3a: detectable at **20 min**; → C5a: at **40 min** (Fukuoka 2008)
   - These delays are fast relative to the day-scale simulation — model them as feedforward gain, not explicit delay ODEs

3. **Tryptase-complement feedforward (the amplification loop)**
   - Tryptase directly cleaves C3 (→ C3a) and C5 (→ C5a): `tryptase_C3_cleavage_kcat = 0.015`, `tryptase_C5_cleavage_kcat = 0.005`
   - This loop MUST be bounded: degranulation saturates (DG → 1) and PAR1 desensitises
   - If `tryptase_feedback_boundedness_check` fails, reduce `tryptase_C3/C5_cleavage_kcat`

4. **Perivascular density (tissue-specific)**
   - Dura perivascular: **17 cells/mm²** (Scher et al. 2023 Nature Neuroscience)
   - This is high relative to other CNS regions — justifies strong local MC effect on BBB
   - `cells_per_mL_tissue = 1e4` is a reasonable default; vary between 1e3 and 1e5 to test density sensitivity

5. **MC C3 autocrine production**
   - Basal: **17 ng/10⁶ cells/6 days** ≈ 2.83 ng/10⁶ cells/day
   - **7–10× amplified** by TNF-α/IL-4 (midpoint 8.5×)
   - This provides a substrate for the tryptase-C3 feedforward even without systemic C3

6. **MCAS subtype consideration**
   - NOT all long-COVID patients have MC activation — Wechsler 2022 AUC = 0.84 (good but not universal)
   - Lenning 2024 (n=48): no significant tryptase elevation (p = 0.93) — represents non-MCAS subtype
   - The model should be able to produce BOTH phenotypes by varying `cells_per_mL_tissue`

7. **Famotidine clinical anchor**
   - Momtazmanesh 2023 (Sci Rep): famotidine 40 mg BID × 4 weeks → improved MMSE and MoCA (p < 0.001)
   - This is the primary clinical validation target for MC interventions
   - The model must show histamine reduction improving neurological outcomes

### What NOT to do

- **Do not set C5aR1_EC50_nM below 0.1 nM** — this is supraphysiological and will cause numeric overflow in Hill functions
- **Do not ignore GRK desensitisation** — PAR1 is not tonically activated; GRK limits chronic thrombin signalling
- **Do not model tryptase with a positive feedback gain > 10** — the loop must saturate before tryptase_feedback_boundedness_check flags it

---

## Experimentation

**The goal**: maximize `composite_score` (printed at end of every run, parseable by grep).

### What you CAN modify:
- `simulate.py` — **everything** is fair game:
  - ODE equations (bbb_ode_system function body)
  - Rate constants (BBB_K_DEGRADE, BBB_K_REPAIR, etc.)
  - Initial conditions (TJ0, PERM0, MICRO0, etc.)
  - Module structure (add new state variables, new ODE modules)
  - Coupling equations (compute_bbb_forcing function)
  - Feedback loops (add return coupling from neuro → coagulation, etc.)
  - Solver settings (method, rtol, atol, max_step)
  - COVID parameter overrides passed to each module

### What you CANNOT modify:
- `evaluate.py` — locked. It defines the metric.
- `config.py` — paths and budgets.
- `src/data/` — data loaders.
- `src/mechanistic/covid_params.py` — reference parameter values.

### Time budget
Default: `SIMULATION_TIME_BUDGET = 300` seconds (5 minutes) per simulation run.
Set `check_bistability=False` in `run_simulation()` to speed up single runs.

### Exploration strategy

Each experiment should change ONE thing at a time. Proposed progression:

**Phase A — Parameter tuning** (first 10 experiments):
- Adjust `BBB_K_DEGRADE` up/down by 2x
- Adjust `BBB_K_REPAIR` (this controls whether disease self-resolves or persists)
- Adjust coupling scales (COAG_TO_BBB_SCALE, COMP_C5A_SCALE)
- Tune PERM0 / TJ0 (initial conditions matching COVID onset)

**Phase B — Coupling improvements** (experiments 10-25):
- Add return coupling from neuroinflammation → coagulation (TNF upregulates TF)
- Add C5a-driven endothelial TF upregulation (increasing tissue factor)
- Add thrombin → complement feedback (thrombin directly cleaves C3/C5)
- Implement the full Caruso2020 complement model (alternative + terminal pathway)

**Phase C — Structural elaboration** (experiments 25+):
- Add platelet activation as an intermediate module
- Add serotonin depletion pathway (tryptophan → serotonin → vagus)
- Add microglial polarization (M1/M2 dynamic) from neuroinflammation.py
- Test Hill-function vs. mass-action kinetics for complement activation

**Phase D — Mast cell integration** (after G3 checkpoint):
- Import and wire `run_mast_cell_module()` from `src/mechanistic/mast_cell_module.py`
- Connect outputs: `MC_histamine_BBB_factor` → `bbb_ode_system`, `MC_tryptase_nM` → C5a forcing
- Tune `cells_per_mL_tissue` to reproduce Wechsler 2022 tryptase AUC = 0.84 in MCAS subtype
- Test famotidine 40 mg BID: `apply_famotidine(params, dose_mg=40)` — target MMSE/MoCA improvement
- Test dual H1H2 blockade: `apply_h1h2_dual_blockade(params)` — compare vs. famotidine alone
- Test MC stabiliser: `apply_mc_stabilizer(params, 'cromolyn')` — expect ~60% DG reduction
- See `MC_PROPOSALS` in `orchestrator.py` for additional structured hypotheses

---

## Experiment loop

```
LOOP FOREVER (until human checkpoint or manual stop):

1. Read current simulate.py and latest results.tsv
2. Propose ONE change (explain reasoning briefly)
3. Edit simulate.py
4. git add simulate.py && git commit -m "experiment: <description>"
5. Run: python simulate.py > run.log 2>&1
6. Check results: grep "^composite_score:" run.log
7. If empty → CRASH. Run: tail -n 50 run.log
   Fix the bug and re-run. If unfixable after 2 attempts, skip and git reset.
8. Log to results.tsv:
   <commit>\t<composite_score>\t<rmse>\t<bounds_pass>\t<bistability>\t<status>\t<description>
9. If composite_score improved → KEEP (stay on this commit)
10. If equal or worse → DISCARD (git reset --hard HEAD~1)
11. GOTO 1
```

---

## Human checkpoints

Unlike pure autoresearch, this loop is **HUMAN-IN-THE-LOOP**.
**STOP** and present findings to the human at these checkpoints:

**G1 — After first 5 experiments**
Present: baseline score, initial direction, any surprises.

**G2 — After any structural model change**
(adding a new ODE module, removing a species, changing coupling topology)
Present: what changed, why, what the score did.

**G3 — Every 10 experiments**
Present: results.tsv summary, current best score, proposed next direction.
Include: `python orchestrator.py --dashboard`

**G3b — After wiring the mast cell module**
(adding `run_mast_cell_module()` to `simulate.py` for the first time)
Present: MC_R_act steady-state, MC_DG trajectory, whether `mc_activation_threshold_check` passes,
and whether the tryptase feedforward is bounded.

**G3c — After first MC intervention simulation**
Present: famotidine vs. baseline composite_score comparison,
histamine trajectory reduction, BBB_permeability endpoint change.
Compare against Momtazmanesh 2023 (MMSE/MoCA p < 0.001) as qualitative anchor.

**G4 — Before running any intervention simulation**
(complement inhibition, anticoagulation, MC stabilisers, etc.)
Present: model validation status, biological plausibility assessment,
which intervention you propose testing first and why.

Between checkpoints, iterate autonomously on parameter tuning and small modifications.

At each checkpoint, present:
- Current best `composite_score`
- Top 3 experiments with descriptions
- Proposed next structural change and reasoning
- Any biological concerns or unexpected behavior

---

## Output format

After each simulation, `simulate.py` prints:

```
---
composite_score:          3.141592
rmse_proteomics:          0.234567
bounds_check:             0.833333
pathway_consistency:      0.750000
bistability_score:        0.500000
status:                   ok
```

Extract with: `grep "^composite_score:" run.log`

**Composite score interpretation**:
- ~ `-18` to `0`: poor (rmse near 1)
- `> 3`: decent (rmse < 0.05, some bounds passing)
- `> 5`: good (rmse < 0.01, most bounds passing, bistability detected)
- `> 6`: excellent (near-quantitative match to Zurich Cohort data)

---

## Results TSV format

```
commit	composite_score	rmse	bounds_pass	bistability	status	description
a1b2c3d	2.341234	0.543210	0.6667	0.5	keep	baseline
b2c3d4e	3.214321	0.234567	0.8333	0.5	keep	reduce BBB_K_REPAIR to 0.01
c3d4e5f	2.100000	0.600000	0.5000	0.0	discard	increase BBB_K_DEGRADE to 0.5 (overcorrected)
```

Note: do not commit results.tsv. Leave it untracked.

---

## Simplicity criterion

All else being equal, simpler is better. A 0.01 composite_score improvement that adds
20 lines of spaghetti coupling is probably not worth it. A 0.01 improvement from
removing a parameter and getting equivalent results is a win.

When evaluating whether to keep a change:
- Large improvement (>0.5 composite) with moderate complexity: **keep**
- Small improvement (<0.1) with high complexity: **discard**
- Any improvement with reduced complexity: **always keep**

---

## Getting unstuck

If stuck after 5 failed experiments:
1. Re-read `evaluate.py` — ensure you understand exactly what it scores
2. Check the pathway_consistency score — if low, the causal ordering is wrong
3. Check the bounds_check score — if low, some species are out of range
4. Look at the bistability_score — if 0, the model is monostable (needs more feedback)
5. Print the simulation output manually: `python simulate.py` and inspect the trajectories
6. Ask: is the coupling between modules working at all? Add print statements to verify.
7. Consider reverting to a known-good state and trying a different direction

---

## Reference links

- Cervia-Hasler et al., Science 2024: complement is the top long-COVID biomarker
- Greene et al., Nature Neuroscience 2024: BBB disruption with DCE-MRI
- Thomas et al., Nature Cardiovascular Research 2024: endothelial dysfunction markers
- Rubin et al., Brain Behavior & Immunity 2025: >2 years BBB elevation
- Ye et al., PLOS Comp Biol 2022: COVID-adapted coagulation ODE model
- Hockin-Mann (BIOMD335): coagulation SBML base model
- Liu2011 (BIOMD303): complement SBML base model
- Baillie et al., Med 2024: long-COVID C5a ~0.65 nM exceeds MC activation threshold (0.47 nM)
- Fukuoka et al., Allergol Int 2008: tryptase cleaves C3/C5 — C3a at 20 min, C5a at 40 min
- Wechsler et al., JACI 2022: active tryptase AUC = 0.84 for PASC diagnosis
- Momtazmanesh et al., Sci Rep 2023: famotidine 40 mg BID improves MMSE/MoCA (p < 0.001)
- Theoharides et al., JACI 2021: mast cells in COVID-19 neurological complications
- Scher et al., Nature Neuroscience 2023: 17 perivascular mast cells/mm² in human dura
