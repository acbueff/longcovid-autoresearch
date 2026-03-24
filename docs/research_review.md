# Long-COVID multi-scale simulation: a comprehensive research review for ML-driven causal intervention discovery

**A machine learning approach to building multi-scale simulated patients for long-COVID can now leverage an unprecedented convergence of biological foundation models, causal inference frameworks, and detailed mechanistic knowledge of disease pathophysiology.** The field has matured significantly through 2025-2026: complement dysregulation and fibrin amyloid microclots have emerged as central, measurable drivers of vascular pathology; serotonin depletion and BBB disruption provide quantifiable neurological targets; and tools like Geneformer, AlphaFold3, and VCWorld now enable LLM-orchestrated biological simulation at molecular through patient scales. Major gaps remain—no existing model integrates viral persistence, immune dysregulation, coagulopathy, and neuroinflammation into a unified patient simulation—creating a clear opportunity for an ML-driven multi-scale approach. This review covers the biological mechanisms, computational frameworks, datasets, and ML methods needed to build such a system.

---

## Part I: Long-COVID pathophysiology — the biological substrate for simulation

### The cardiovascular-microclotting axis offers the most computationally tractable disease module

The fibrin amyloid microclot hypothesis, developed primarily by **Etheresia Pretorius and Douglas Kell** (Stellenbosch/Liverpool), provides a mechanistically detailed and partially quantified model of long-COVID vascular pathology. Their foundational work (*Biochemical Journal*, 2022) established that SARS-CoV-2 spike protein (S1 subunit) directly binds fibrinogen and induces amyloid misfolding—bypassing thrombin entirely—to create fibrinolysis-resistant microclots ranging from submicron to ~200 μm. These microclots entrap **α2-antiplasmin** (explaining fibrinolysis resistance), serum amyloid A, and inflammatory cytokines including IL-6, creating self-sustaining pathology invisible to standard blood tests because inflammatory molecules are sequestered inside insoluble aggregates (Pretorius et al., *Cardiovascular Diabetology*, 2021).

Independent validation has strengthened this framework. **Schofield and Toh** (*Blood Advances*, 2024) demonstrated that amyloid-fibrinogen aggregates predict DIC (OR=51) and ICU mortality (OR=5.4). **Thierry et al.** (*Journal of Medical Virology*, 2025) showed structural association between microclots and neutrophil extracellular traps (NETs), linking thromboinflammation mechanisms. Quantitative detection methods are advancing: flow cytometry-based "flow clotometry" (Turner et al., *Heliyon*, 2023) and 3D holo-tomographic mapping (Bergaglio et al., *ACS Chemical & Biomedical Imaging*, 2024) now enable more standardized measurement, though controversy persists about whether microclots are causally pathogenic versus epiphenomenal (Hunt et al. critique vs. Kell/Pretorius rebuttal, *RPTH*, 2024).

**Platelet hyperactivation** operates through multiple signaling pathways amenable to computational modeling. **Brambilla et al.** (*JACC: Basic to Translational Science*, 2025) demonstrated that **IL-6 and CRP synergistically activate platelets**—neither alone is sufficient—and that blocking CRP (via Fcγ-receptor inhibitor) and IL-6 (tocilizumab) reversed activation. Key signaling cascades include: FcγRIIa→Syk kinase (immune complex-mediated), C5a→C5aR axis, αIIbβ3 integrin inside-out signaling, and P2X7 purinergic signaling. Platelet markers remain elevated up to **one year post-infection**: P-selectin (CD62P), CD63, CD36, tissue factor, and platelet-leukocyte aggregates.

**Complement activation** represents perhaps the most important recent discovery. The landmark **Cervia-Hasler et al.** paper (*Science*, 2024) analyzed **6,596 proteins** in 113 COVID-19 patients longitudinally, finding that active long-COVID at 6 months showed elevated terminal complement complex (C5b-9), C3d, Factor B, and C5a, alongside thromboinflammation markers (vWF, Factor VIII, Factor XI). Machine learning confirmed complement proteins as top diagnostic biomarkers. Independently, **Baillie et al.** (*Med*, 2024) validated this in 166 patients, finding a combination of iC3b, TCC, Ba, and C5a achieved predictive **AUC of 0.785** for long-COVID. The complement-coagulation crosstalk creates reinforcing feedback: C5b-9 membrane insertion triggers vWF release, which recruits platelets; Factor XI elevation amplifies thrombin generation; C3a/C5a activate endothelium and immune cells.

**Endothelial dysfunction** links these systems. **Thomas et al.** (*Nature Cardiovascular Research*, 2024) showed SARS-CoV-2 causes endotheliitis via CCL2 upregulation, leading to cardiac dysfunction through oxidative stress-driven post-translational modification of cardiac proteins. Biomarkers persist over one year: **vWF up to 200%** of normal, **Factor VIII at 195-196%**, ICAM-1 elevated, and glycocalyx shedding marker syndecan-1 elevated. These quantitative values—alongside coagulation factor measurements (antithrombin at 45-74% of normal, Protein C at 61%)—provide direct parameterization data for computational coagulation models.

### Mast cells are the missing amplification node connecting complement to thromboinflammation

A critical gap in existing long-COVID models is the absence of **mast cells (MCs)** — tissue-resident innate immune sentinels that uniquely bridge complement dysregulation, coagulation, and neuroinflammation through a self-sustaining feedforward loop. MCs are not passive bystanders: they are simultaneously activated *by* the complement and coagulation products elevated in long-COVID, and they *release mediators* that further amplify both cascades.

**Receptor pharmacology establishes direct activation in long-COVID.** The C5a anaphylatoxin receptor C5aR1 is expressed on mast cells with a Kd of ~1 nM and a Ca²⁺ mobilisation EC50 of **0.47 nM** (Gerard & Gerard 1994; Baillie et al. *Med*, 2024). Critically, **Baillie et al. (2024)** measured circulating C5a of approximately **0.65 nM** in long-COVID patients — exceeding the activation threshold. This means complement-driven mast cell activation is not a hypothetical; it is occurring in the patient population. The C3a receptor (C3aR) is lower potency (EC50 ~23.57 nM) but provides additive input. PAR1 (thrombin receptor), expressed on mast cells, has an EC50 of ~0.1 nM — making mast cells exquisitely sensitive to the elevated thrombin characteristic of long-COVID coagulopathy. GRK2/3-mediated desensitisation limits chronic PAR1 activation (~50% reduction within 30 min), preventing runaway signalling.

**The tryptase-complement feedforward loop is the mechanistic core.** Mast cell degranulation releases **tryptase** (10–35 pg/cell; peaks at 15 min) and **histamine** (2–3 pg/cell; peaks at 5–6 min). Tryptase is a serine protease that directly cleaves both C3 (→ C3a detectable at 20 min) and C5 (→ C5a detectable at 40 min) (Fukuoka et al. *Allergol Int*, 2008; Selvan et al. 1990). This creates a **positive feedforward loop**: complement → MC degranulation → tryptase → more C3a/C5a → more complement activation. Importantly, this loop is self-sustaining even without continued viral trigger — once complement is elevated enough to cross the 0.47 nM EC50 threshold, tryptase provides an ongoing substrate for complement amplification.

**MC C3 autocrine production amplifies the loop further.** Mast cells themselves synthesise and secrete C3 protein: **17 ng/10⁶ cells/6 days** at basal levels, amplified **7–10× by TNF-α/IL-4** (midpoint 8.5×) (Schwartz et al. 1996). This means activated MCs provide additional C3 substrate for tryptase cleavage — the loop feeds its own substrate. In the perivascular dura, where **Scher et al.** (*Nature Neuroscience*, 2023) found **17 mast cells/mm²**, this autocrine C3 production is particularly relevant to BBB disruption.

**Perivascular mast cells directly attack the blood-brain barrier.** Perivascular and meningeal mast cells are uniquely positioned to disrupt the neurovascular unit. Histamine (via H1R on astrocytes and endothelia) increases paracellular permeability of tight junctions. Tryptase (via PAR2 on endothelia) triggers MMP-9 secretion, which cleaves occludin and claudin-5 — the structural tight junction proteins. Heparin (co-stored in MC granules) is released simultaneously, providing a partial anticoagulant counterweight but insufficient to fully oppose the coagulation-complement cascade at the mast cell interface.

**Clinical validation supports the MCAS subtype.** **Wechsler et al.** (*Journal of Allergy and Clinical Immunology*, 2022) measured serum tryptase in PASC patients and found **active tryptase achieves AUC = 0.84** for PASC diagnosis — comparable to the best complement biomarkers. An optimal cutoff of ~7 μg/L serum active tryptase distinguished PASC from recovered controls. However, **Lenning et al.** (2024, n=48, p=0.93) found no significant tryptase elevation in a smaller cohort — suggesting MC activation characterises a distinct **MCAS subtype** of long-COVID rather than the entire population. This heterogeneity must be captured by the computational model: varying perivascular MC density or EC50 parameters can switch the model between MCAS and non-MCAS phenotypes.

**Famotidine provides clinical validation of the histamine axis.** **Momtazmanesh et al.** (*Scientific Reports*, 2023) conducted a randomised trial of famotidine 40 mg BID in long-COVID patients and found significant improvement in both MMSE and MoCA cognitive scores (p < 0.001). While famotidine is an H2 receptor antagonist, this result confirms that histamine-mediated signalling contributes to neurological symptoms — and that pharmacological blockade is clinically accessible. Dual H1/H2 blockade is biologically preferable given that H1R and H2R activate different downstream pathways (vascular permeability and CNS/gastric effects respectively).

**Computational modelling implications.** The mast cell node requires a compact ODE formulation: receptor activation (C5aR1/C3aR/PAR1 → weighted Hill activations), calcium dynamics (IP3R-dependent ER release + CRAC channel influx), degranulation kinetics (Ca²⁺-triggered SNARE-mediated exocytosis), and histamine PK (fast elimination, t½ ≈ 12 min). Tryptase and heparin are computed as derived outputs from degranulation fraction. The module is implemented in `src/mechanistic/mast_cell_module.py` with four coupled ODEs (R_act, Ca_i, DG, H) and coupling interface functions for complement, coagulation, BBB, and neuroinflammation modules. Validated intervention functions include `apply_famotidine()`, `apply_h1h2_dual_blockade()`, and `apply_mc_stabilizer()`.

**Patient subtyping note.** The MC-dominant endotype likely overlaps with, but is not identical to, the "inflammatory/complement" subtype identified in the Zurich Cohort. Tryptase elevation as a model output could serve as a discriminating biomarker for patient stratification — distinguishing patients likely to respond to anti-MC therapies (famotidine, cromolyn, omalizumab) from those whose dominant driver is complement-coagulation without MC amplification.

### Neurological mechanisms center on BBB disruption, serotonin depletion, and microglial reactivity

**Neuroinflammation** follows a well-characterized cascade. **Fernández-Castañeda et al.** (*Cell*, 2022), led by **Michelle Monje** and **Akiko Iwasaki**, demonstrated that even mild respiratory infection causes persistent white-matter-selective microglial reactivity, impaired hippocampal neurogenesis, decreased oligodendrocytes and myelin loss, with elevated **CCL11 (eotaxin)** in CSF. The pattern closely mirrors chemotherapy-induced "chemo brain." **Fujimoto et al.** (*Brain Communications*, 2025) provided striking confirmation using PET imaging: widespread increase in **AMPA receptor density** in 30 long-COVID patients versus 80 controls, linked to cognitive impairment—establishing brain fog as a measurable biological condition.

**Blood-brain barrier disruption** has been directly demonstrated. **Greene et al.** (*Nature Neuroscience*, 2024) used dynamic contrast-enhanced MRI to show BBB breakdown in long-COVID brain fog patients, with transcriptomic analysis revealing coagulation system dysregulation in PBMCs and increased adhesion of immune cells to brain endothelium. Key biomarkers include: **GFAP** (astrocyte activation), **S100β** (BBB integrity), **NfL** (neuronal injury), and notably **TGFβ** as a brain fog-specific marker. **Rubin et al.** (*Brain, Behavior, and Immunity*, 2025) showed BBB permeability remains elevated **more than 2 years post-infection**. Autopsy findings revealed fibrinogen extravasation and pathological "string vessels" (ghost vessels without endothelial cells), directly linking coagulation pathology to brain parenchymal damage.

The **serotonin depletion hypothesis** offers a particularly modelable mechanism. **Wong et al.** (*Cell*, 2023) identified serotonin as the most depleted metabolite in 1,540 PASC patients, driven by three interferon-triggered mechanisms: diminished intestinal tryptophan absorption (via TLR3/NF-κB/STAT1 downregulation of amino acid transporters), platelet hyperactivation reducing serotonin storage, and enhanced MAO-mediated turnover. Peripheral serotonin reduction impairs **vagus nerve signaling**, disrupting hippocampal memory responses. In mice, tryptophan supplementation and fluoxetine reversed cognitive impairment—providing validated intervention targets. A methodological caveat exists: Anderson et al. (2024) raised concerns about centrifugation conditions potentially inflating control group values.

**Dysautonomia** connects to autoimmune mechanisms. Functional autoantibodies against G-protein-coupled receptors (GPCRs)—including β1/β2-adrenergic, α1-adrenergic, and muscarinic M3/M4 receptors—have been detected in long-COVID patients (Wallukat et al., 2021; Gunning et al., 2019). Critically, the **Iwasaki lab (Yale, 2025 preprint)** provided the first causal demonstration: IgG transferred from long-COVID patients to healthy mice caused heightened pain sensation and dizziness.

**Vagus nerve dysfunction** provides another intervention target. **Lladós et al.** (*Clinical Microbiology and Infection*, 2024) documented vagus nerve thickening on ultrasound (cross-sectional area 2.4 vs. 1.9 mm² in controls) and reduced esophageal-gastric-intestinal peristalsis in 34% of patients. Pilot transcutaneous VNS studies (Zheng et al., *Frontiers in Neurology*, 2024) showed improvements in cognition, anxiety, and fatigue in 24 patients.

### Viral persistence, immune exhaustion, and mitochondrial dysfunction form the upstream drivers

**Viral persistence** is now well-documented. The NIH autopsy study by **Stein et al.** (*Nature*, 2022) mapped SARS-CoV-2 across **84 anatomical locations**, with viral RNA persisting in non-respiratory tissues (heart, liver, kidney, GI tract, brain) for over 7 months, including evidence of active replication (subgenomic RNA) in brain tissue. **David Walt's** (Harvard) ultra-sensitive Simoa assay detects circulating spike protein months after infection.

**Immune dysregulation** manifests as T cell exhaustion (PD-1, CTLA-4, TIM-3, LAG-3 upregulation on CD8+ T cells; Yin et al., *Nature Immunology*, 2024), persistent monocyte abnormalities (CD16+ monocytes carrying S1 protein up to 15 months; Patterson et al.), and latent virus reactivation (**67% of long-COVID patients** show EBV reactivation evidence versus 10% of recovered controls). **Cortisol** is consistently reduced, indicating HPA axis dysfunction (Klein et al., *Nature*, 2023).

**Mitochondrial dysfunction** creates a vicious metabolic cycle: viral proteins (ORF9b) interfere with mitochondrial import → ROS generation → mtDNA damage and leakage → cGAS-STING/NLRP3 inflammasome activation → chronic inflammation → further mitochondrial injury. Novel biomarkers include **peroxiredoxin-3** (PRDX3) and reduced circulating cell-free mitochondrial DNA (Paul et al., *GeroScience*, 2024). **Kauppila et al.** (*PNAS*, 2025) confirmed oxidative stress as a shared characteristic of ME/CFS and long-COVID.

The **gut microbiome** connects to neurological symptoms through the gut-brain axis: ACE2 dysfunction reduces tryptophan absorption (feeding into serotonin depletion), depleted butyrate-producing bacteria (*Faecalibacterium prausnitzii*, *Bifidobacterium*) impair gut barrier integrity, and LPS translocation activates systemic inflammation crossing the BBB to activate microglia.

---

## Part II: Datasets, biomarkers, and clinical trial landscape

### Five major datasets anchor the computational research infrastructure

The **RECOVER Initiative** (NIH, $1.15B+) enrolled ~90,000 participants with data across clinical observations, EHR (60+ million records across ~40 health systems), biospecimens (plasma, PBMC, CSF), imaging, and digital health. Data access via PIC-SURE platform with periodic snapshots. Key publications include the RECOVER-Adult Long COVID Research Index (Geng et al., *JAMA*, 2024: 13,647 participants, 11 symptoms, threshold score ≥11).

The **UK Biobank** (500,000 adults) offers unique longitudinal pre/post-COVID data including repeat brain and cardiac MRI in ~2,000 participants, whole-genome sequencing for the full cohort, linked SARS-CoV-2 testing data, and the landmark Douaud et al. study showing measurable brain structure changes after infection.

**N3C** (National COVID Cohort Collaborative) provides 23+ million de-identified records from 240+ organizations, with an ML-based XGBoost model for identifying long-COVID patients (*Lancet Digital Health*, 2022) and target trial emulation capabilities (445,738 patients analyzed for Paxlovid prevention).

**OpenSAFELY** covers ~24 million people in English GP records, identifying 55,465 people with recorded long-COVID, though significant under-ascertainment exists (0.21% clinically coded vs. much higher population survey estimates).

The **Zurich Cohort** (Cervia-Hasler et al.) merits special attention for computational researchers: 113 patients + 39 controls with SomaScan proteomics (**6,500+ proteins**), mass spectrometry, flow cytometry, single-cell RNA-seq, and VirScan data—openly available on Mendeley Data with analysis code on GitHub.

### Patient subtyping studies reveal four to five reproducible clusters

**Su et al.** (*Cell*, 2022) identified four immune endotypes from longitudinal multi-omics of 300+ patients: pre-existing type 2 diabetes, EBV reactivation, circulating SARS-CoV-2 RNA fragments with autoantibodies, and CMV-specific bystander T cell activation. EHR-based analyses (RECOVER/N3C) identified four clinical endotypes: cardiac/renal, respiratory/sleep/anxiety, musculoskeletal/neurologic, and digestive/respiratory. **Woodruff et al.** (2023) distinguished inflammatory versus non-inflammatory subtypes, while **Ai et al.** (2024) identified 5 molecular subtypes via similarity network fusion. A blood biomarker systematic review (*Molecular Diagnostics & Therapeutics*, 2024) converged on three subtypes: immunological/inflammatory, endothelial/vascular, and metabolic/clotting dysfunction.

### Clinical trials have yielded critical positive and negative results

- **Metformin for prevention**: The strongest positive signal. COVID-OUT trial (Bramante et al., *Lancet Infectious Diseases*, 2023) showed **41% lower risk** of long-COVID (HR 0.58) and **63% lower risk** when started within 3 days. Replicated in ACTIV-6 (RR 0.50) and UK real-world data (RR 0.47). NNT of 11-25.
- **Paxlovid for treatment**: Negative in multiple RCTs for established long-COVID. STOP-PASC (Stanford, *JAMA Internal Medicine*, 2024) and PAX-LC (Yale, *Lancet Infectious Diseases*, 2025) both failed primary endpoints.
- **BC007/Rovunaptabin** (autoantibody neutralization): Positive Phase IIa signal (n=30, significant fatigue improvement, *p*=0.0004 for Bell score). Larger BLOC Phase II (114+ patients, 14 centers) pending.
- **Low-dose naltrexone**: Promising observational data (fatigue Hedges' g = -0.74) but no completed RCTs. Shown to restore TRPM3 ion channel function in NK cells.
- **RECOVER-NEURO** (brain training, tDCS): Negative (*JAMA Neurology*, 2025).
- **Baricitinib** (JAK inhibitor): REVERSE-LC trial ongoing, 550 participants, results expected 2027.
- **Famotidine** (H2R antagonist): Momtazmanesh et al. (*Scientific Reports*, 2023) — famotidine 40 mg BID × 4 weeks improved MMSE and MoCA (p < 0.001) in long-COVID cognitive impairment. Mechanistic rationale: H2R blockade reduces histamine-driven neurological and vascular effects from mast cell degranulation. Low cost, widely available, excellent safety profile — priority for MC-endotype patients.

---

## Part III: Computational modeling — building blocks for a simulated patient

### Existing multi-scale frameworks provide proven infrastructure but lack long-COVID integration

The computational disease modeling landscape offers mature tools at each biological scale, but **no existing model integrates viral persistence, immune dysregulation, coagulopathy, and neuroinflammation** into a unified long-COVID patient simulation. This represents the core innovation opportunity.

**PhysiCell** (Macklin lab, open-source C++) provides the most directly relevant cellular-scale backbone. The **PhysiCell COVID-19 Coalition** (pc4covid19) built a model with 8 cell types and 11 substrates simulating SARS-CoV-2 dynamics in epithelial tissue, including immune response, pyroptosis, and lymph node dynamics. **PhysiBoSS** extends this by integrating Boolean signaling networks (via MaBoSS) with PhysiCell agent-based simulation, already applied to COVID-19 using COVID-19 Disease Maps.

At the molecular/pathway scale, **COPASI** handles ODE/stochastic simulation of biochemical networks using SBML-standard models stored in the BioModels database. The coagulation cascade has well-established ODE models: the **Hockin-Mann model** (~34 species), **Wajima model** (intrinsic + extrinsic pathways + anticoagulant therapy), and **Chatterjee et al.** (*PLOS Computational Biology*, 2010) with platelet activation and contact pathway. COVID-adapted versions exist: **Ye et al.** (*PLOS Computational Biology*, 2022) built a multiscale model coupling coagulation ODEs with platelet adhesion and blood flow, parameterized with COVID-specific values (antithrombin at 45%, Factor VIII at 470%). **Coagulo-Net** (Qian et al., *Neural Networks*, 2024) demonstrated physics-informed neural networks enhancing coagulation modeling.

For neuroinflammation, **Vaughan et al.** (*Journal of Neuroinflammation*, 2018) developed the first ODE model of microglial M1/M2 dynamics fitted to clinical CSF data. This is directly adaptable for long-COVID by incorporating viral persistence signals and BBB disruption mechanics.

At whole-patient scale, **HumMod** offers >9,000 variables covering cardiovascular, respiratory, renal, neural, endocrine, and metabolic physiology—though it lacks immune system and coagulation modules. **PK-Sim** (Open Systems Pharmacology, open-source) handles PBPK drug modeling, already validated for rivaroxaban and apixaban in COVID patients (Terrier et al., 2023).

**Digital twins remain nascent in healthcare.** A 2025 scoping review in *npj Digital Medicine* found only **12% of 149 studies** fully met NASEM digital twin criteria. **Unlearn.AI** leads in clinical trial digital twins (EMA-qualified PROCOVA method), but focuses on predicting placebo responses, not physiological simulation. **Laubenbacher, Sluka, and Glazier** (*Science*, 2021) proposed the most relevant architecture: medical digital twins for viral infection spanning subcellular through organ scales—but this remains a vision, not an implementation.

### A proposed multi-scale architecture for the long-COVID simulated patient

Based on the available tools, data, and biological knowledge, a practical architecture would integrate five computational layers:

- **Molecular/pathway layer** (COPASI/SBML): COVID-adapted coagulation cascade ODEs (building on Ye et al.), complement activation dynamics, cytokine signaling (NFκB, JAK-STAT, interferon pathways), and serotonin metabolism—all parameterizable from published quantitative biomarker data
- **Cellular layer** (PhysiCell/PhysiBoSS): Agent-based immune cells (exhausted T cells, hyperactivated platelets, dysfunctional monocytes, reactive microglia) with Boolean intracellular signaling, governed by local cytokine concentrations and cell-cell contacts
- **Tissue/organ layer** (custom PDE/CFD): Vascular endothelium with microclot formation dynamics, BBB model with tight junction permeability, neural tissue with microglial activation gradients
- **Whole-patient layer** (HumMod-derived + PBPK): Cardiovascular hemodynamics, multi-organ pharmacokinetics, immune compartments (blood, lymph nodes, tissue), drug intervention simulation
- **Clinical/population layer** (SimPy + generative models): Virtual patient cohort generation, discrete-event clinical trajectory simulation, in silico trial execution

Key integration standards include **SBML** for biochemical models, **SED-ML** for simulation experiments, **COMBINE/OMEX** archives for packaging, and **CellML** for cellular models.

---

## Part IV: ML methods forming the computational backbone

### Graph neural networks can model the long-COVID interaction landscape

GNNs are natural architectures for the complex protein-protein and drug-protein interaction networks underlying long-COVID. **MGPPI** (Zhao et al., *Frontiers in Genetics*, 2024) uses multiscale GCN for explainable PPI prediction and has successfully predicted SARS-CoV-2 spike-ACE2 interactions with binding site identification via Grad-WAM. **Distance-aware GAT** (Lim et al., *J. Chem. Inf. Model.*, 2019) achieves **AUROC 0.968** on DUD-E for drug-target interaction. For long-COVID specifically, GNNs can model: the coagulation cascade as a graph where nodes are factors and edges represent activation cascades; inflammatory signaling networks (complement, IL-6/JAK/STAT, NFκB); and drug-target networks connecting candidates to long-COVID targets (complement C5, fibrinogen, coagulation factors, GPCRs).

Implementation stack: **PyTorch Geometric** or **DGL** for graph operations, **TorchDrug** for drug discovery pipelines (hierarchical architecture supporting molecular property prediction, de novo design, and biomedical knowledge graph reasoning), and **DeepChem** (30+ model architectures, MoleculeNet benchmarks) for molecular property prediction.

### Causal inference bridges observational data to interventional predictions

The **PC-NOTEARS hybrid** (PCnt; Zhu et al., *Bioinformatics*, 2024) emerges as the recommended causal discovery method: it merges PC algorithm's global search with NOTEARS's continuous optimization, matching or surpassing both on biological benchmarks (Perturb-seq, gene regulatory networks) while providing quantitative causal effect estimates. Standard PC algorithm was found to be a **consistent top performer** across biological benchmarks—outperforming newer continuous optimization methods.

For interventional reasoning, **Pearl's do-calculus** (implemented in **DoWhy** library, PyWhy ecosystem) enables computing P(y|do(x)) from observational data when identifiability conditions hold. The **Causal Hierarchy Theorem** proves that association (L1), intervention (L2), and counterfactual (L3) layers almost always separate—meaning observational data alone virtually always underdetermines interventional distributions, motivating the integration of causal structure with mechanistic simulation.

Practical causal inference from long-COVID EHR data should combine: **propensity score methods** for treatment effect estimation, **G-methods** (marginal structural models) for time-varying confounders, and **DAGBagM** for DAG learning from mixed continuous/binary proteogenomic data with bootstrap aggregation. **DoWhy's** 4-step pipeline (Model → Identify → Estimate → Refute) with its refutation API (placebo tests, bootstrap, sensitivity analysis) provides rigorous causal claims. **EconML** extends this with heterogeneous treatment effect estimators (Double ML, Causal Forests).

### Reinforcement learning enables dynamic treatment optimization

Dynamic Treatment Regimes (DTRs) formalize sequential clinical decisions as MDPs: observe patient state → choose action → observe outcome → adjust. Key methodological considerations for long-COVID:

**Offline RL** is essential since active experimentation on patients is infeasible. **Conservative Q-Learning** (Kaushik et al., 2022, applied to sepsis) handles distribution shift from observational data. **TR-GAN** (Sun et al., *J. Biomedical Informatics*, 2023) uses adversarial networks to generate counterfactual treatment trajectories. However, critical reexamination (Luo et al., 2024) showed RL algorithms for DTRs can be surpassed by random baselines under certain off-policy evaluation methods, and the **EpiCare** benchmark (NeurIPS 2024) found existing OPE methods unreliable for longitudinal care—highlighting the need for careful evaluation.

Key researchers: **Susan Murphy** (Harvard, pioneer of mHealth sequential decisions, 32,000+ citations) and **Finale Doshi-Velez** (Harvard, batch RL for treatment policies). Their collaborative guidelines paper (*Nature Medicine*, 2018, Gottesman et al.) remains the authoritative reference for safe RL in healthcare.

For long-COVID, RL could optimize: sequential treatment strategies (anticoagulants → anti-inflammatories → antivirals) adapting to biomarker trajectories; dosing schedules across the chronic time course; and personalized treatment based on patient subtype.

### Diffusion models generate novel therapeutic candidates

**DiffSBDD** (Schneuing et al., *Nature Computational Science*, 2025) demonstrates SE(3)-equivariant diffusion for structure-based drug design: a single pretrained model supports de novo generation, property optimization, scaffold hopping, fragment growing, and inpainting—all conditioned on protein binding pockets. **DiffGui** (*Nature Communications*, 2025) adds bond diffusion and property guidance (binding affinity, drug-likeness), outperforming predecessors and validated with wet-lab experiments. **MDRL** (*J. Cheminformatics*, 2025) integrates diffusion with RL for multi-target optimization—directly relevant to polypharmacological approaches for long-COVID's multi-pathway pathology.

### Uncertainty quantification is non-negotiable for biological simulation

**CUQDyn1/CUQDyn2** (*PLOS Computational Biology*, 2025) provide conformal prediction algorithms specifically designed for nonlinear dynamical models of biological systems, outperforming Bayesian methods for large-scale models while providing non-asymptotic coverage guarantees. For molecular predictions, **Deep Ensembles + conformal prediction wrappers** offer the best practical approach. A hybrid Bayesian-conformal method (Shahbazi et al., 2026) achieves 94.3% coverage with 21% narrower intervals—after finding that Bayesian methods alone severely under-covered at only 14.1%.

---

## Part V: Foundation models and LLMs as simulation accelerators

### Biological foundation models provide pre-trained knowledge for every scale

At the protein level, **ESM3** (EvolutionaryScale, *Science*, Jan 2025) is a 98B-parameter multimodal model jointly reasoning over sequence, structure, and function—generating proteins ~500 million years of evolutionary divergence from known sequences. **ESM-C** (Dec 2024) provides a more practical 300M-6B parameter drop-in replacement with state-of-the-art representations. For long-COVID, ESM models can predict spike protein mutation effects, model complement protein interactions, and design therapeutic antibodies. BioNTech/InstaDeep already fine-tuned ESM on spike proteins to flag all 16 variants of concern before WHO designation.

**AlphaFold3** (May 2024, *Nature*; open-sourced Nov 2024) predicts joint 3D structures of protein-ligand, protein-protein, and protein-nucleic acid complexes with 50% more accuracy than best traditional methods on PoseBusters. It directly enables modeling spike-ACE2 interactions, complement cascade protein complexes, autoantibody-target binding, and drug candidate screening. Limitations include poor handling of large conformational changes (>5Å RMSD) and binding affinity ranking.

At the cellular level, **Geneformer** (Theodoris et al., *Nature*, 2023; V2 trained on ~104M transcriptomes) is particularly powerful for long-COVID: its **in silico perturbation** capability identifies disease-driving genes and therapeutic targets with zero or few disease-specific training examples. It has been experimentally validated—discovering novel transcription factors in cardiomyocytes and validated therapeutic targets for cardiomyopathy. For long-COVID, it can identify genes driving chronic immune activation, endothelial dysfunction, or microclotting from limited patient scRNA-seq data. **scGPT** (*Nature Methods*, 2024; 33M+ cells) handles cell type annotation, multi-batch integration, and perturbation response prediction—ideal for integrating multi-site long-COVID cohort data.

**C2S-Scale** (Google Research, 2025) bridges LLMs and biology by converting gene expression into text "cell sentences" processable by standard language models (410M to 27B parameters, 50M+ cells). It outperforms GPT-4o on biological interpretation tasks and enables natural-language querying of cellular states.

### LLMs can orchestrate and enhance multi-scale biological simulations

The question of whether LLMs can build or enhance biological simulations now has concrete positive evidence:

**VCWorld** (2025) combines structured biological knowledge graphs with LLM reasoning (Gemini 2.5 Flash) to create a biological "world model" that predicts drug perturbation responses at gene level with transparent, traceable reasoning paths. **Talk2Biomodels** (*BMC Bioinformatics*, 2025) enables natural-language interaction with SBML kinetic models—users describe simulations in English and the LLM agent configures and runs them. **MicroVerse** (*ACS Synthetic Biology*, 2025) demonstrates LLMs generating functional 3D biological simulation code (C# for Unity) from natural language descriptions.

For scaling, **AgentTorch** (MIT Media Lab, AAMAS 2025) scales LLM-guided agent simulations to millions of agents, creating a digital twin of NYC with 8.4M agents. Its "LLM archetypes" methodology balances behavioral sophistication with computational efficiency—directly applicable to population-scale long-COVID modeling.

The autonomous scientific discovery paradigm is advancing rapidly. **Coscientist** (Boiko et al., *Nature*, 2023) autonomously designs and executes chemical experiments using GPT-4. **The AI Scientist v2** (Sakana AI, 2025) produced the first entirely AI-generated peer-review-accepted paper using progressive agentic tree-search. **ChemCrow** (*Nature Machine Intelligence*, 2024) integrates 18 chemistry tools with GPT-4. Biology-specific agents include **BioDiscoveryAgent** (2024) for genetic perturbation experiments and **ProtAgents** (2024) combining LLMs with RL for protein design.

### A practical LLM-orchestrated architecture for long-COVID simulation

Integrating these capabilities, a layered architecture emerges:

**Layer 1 — Molecular**: AlphaFold3 for structural predictions of spike-ACE2, complement complexes, coagulation factors, autoantibody targets; ESM3/ESM-C for protein representations and mutation effect prediction; diffusion models (DiffSBDD) for therapeutic candidate generation against identified targets.

**Layer 2 — Cellular**: Geneformer for in silico perturbation screening of long-COVID therapeutic targets; scGPT for integrating multi-site single-cell data and predicting immune cell state transitions; VCWorld for drug perturbation response prediction.

**Layer 3 — Tissue/Organ**: PhysiBoSS agent-based models using LLM archetypes (AgentTorch) for immune response, vascular dynamics, and neuroinflammation; ODE models (COPASI) for coagulation cascade and cytokine signaling.

**Layer 4 — Patient**: PBPK models (PK-Sim) for drug pharmacokinetics; HumMod-derived cardiovascular/metabolic physiology; PyHealth for clinical trajectory modeling.

**Orchestration Layer**: An LLM agent (following the AI Scientist/Coscientist pattern) that reads long-COVID literature via RAG, generates mechanistic hypotheses, configures multi-scale simulation parameters using biological knowledge (Talk2Biomodels), interprets results, and designs validation experiments.

---

## Part VI: From simulation to intervention — the translational bridge

### Most promising intervention targets emerging from the literature

Based on this comprehensive review, **five intervention targets stand out** for in silico testing:

1. **Complement C3/C5 inhibition**: Cervia-Hasler and Baillie data establish complement as a top causal driver. Compstatin (anti-C3) and eculizumab (anti-C5) showed promise in acute COVID. No long-COVID trials yet—an ideal candidate for in silico testing first.
2. **Anti-fibrin immunotherapy (5B8 antibody)**: Ryu et al. (*Nature*, 2024) showed a monoclonal antibody targeting fibrin's inflammatory domain protected against microglial activation, neuronal injury, and lung thromboinflammation in mice. Humanized version (Therini Bio) now in Phase 1. Computational modeling of fibrin-immune interaction could accelerate development.
3. **Serotonin pathway restoration**: The Wong et al. mechanism (tryptophan supplementation, SSRIs) is computationally modelable through the tryptophan-kynurenine-serotonin pathway and vagal signaling.
4. **Autoantibody neutralization (BC007/Rovunaptabin)**: Positive Phase IIa signal. Computational modeling of GPCR autoantibody binding could identify optimal neutralization strategies and patient selection criteria.
5. **Dual anticoagulation + anti-inflammation**: The synergistic platelet activation by IL-6+CRP (Brambilla 2025) suggests targeting both inflammation and coagulation simultaneously; PBPK models can optimize dosing.

### Bridging in silico to wet lab validation requires staged experimental design

The path from simulation to clinical impact should follow a **verification cascade**: (1) validate molecular-level predictions against published structural data (AlphaFold3 predictions vs. cryo-EM structures), (2) test cellular predictions against in vitro assays (perturbation responses in patient-derived PBMCs), (3) compare tissue-level simulations against organoid models (iPSC-derived endothelial cells, BBB organoids from Wicks et al., *Scientific Reports*, 2020), (4) validate patient-level predictions against longitudinal cohort data (RECOVER, Zurich), and (5) use in silico trial predictions to design more efficient real clinical trials using Unlearn.AI-style digital twin augmentation.

---

## Conclusion: converging capabilities create a window for transformative research

The long-COVID research landscape in 2025-2026 has reached an inflection point where biological understanding, computational tools, and ML capabilities are sufficiently mature to attempt a multi-scale simulated patient—something infeasible even two years ago. Three convergences make this particularly timely. First, the **quantitative characterization** of long-COVID pathophysiology now provides parameterizable data: complement levels (Cervia-Hasler), coagulation factor deviations (Ye et al.), biomarker trajectories (RECOVER), and imaging-confirmed BBB disruption (Greene et al.). Second, **biological foundation models** (Geneformer V2 at 104M transcriptomes, ESM3 at 98B parameters, AlphaFold3 for complexes) provide pre-trained biological knowledge that eliminates the need to learn fundamental biology from scratch. Third, **LLM-orchestrated simulation** (VCWorld, Talk2Biomodels, AgentTorch) demonstrates that language models can configure, run, and interpret multi-scale biological models.

The most impactful near-term contribution would be an **integrated causal model** connecting the complement-coagulation-endothelial axis to neuroinflammation through BBB disruption—two domains with quantitative data, validated computational sub-models, and high-value therapeutic targets (complement inhibitors, anti-fibrin therapy) lacking clinical trial evidence. Causal discovery (PCnt on RECOVER proteomics) combined with mechanistic simulation (PhysiBoSS + adapted coagulation ODEs) and foundation model-derived perturbation predictions (Geneformer) could identify which interventions in this pathway most effectively break the self-reinforcing thromboinflammatory cycle—providing testable hypotheses for in silico trials before committing to expensive real-world experiments. The key technical challenge is scale bridging with calibrated uncertainty: connecting molecular binding affinities to cellular behavior to organ-level phenotypes while honestly quantifying what the simulation does and does not know at each transition.