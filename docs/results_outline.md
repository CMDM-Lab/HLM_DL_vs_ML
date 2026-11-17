# Results outline — HLM half-life, ML vs DL

*Journal of Cheminformatics, empirical research article. Every number below is
read back from a saved result file; the source is named in brackets.*

---

## Thesis

**The benchmark you choose decides whether deep learning wins.** On held-out
compounds from the same chemical space, classical ML beats every deep model;
on a genuinely external set the order inverts, and the inversion is explained
by the generality of the molecular representation, not by model class. Neither
a random nor a scaffold split predicts which family will transfer.

## The argument in three moves

| | Claim | Verdict |
|---|---|---|
| **1. In-domain** | With equal tuning budgets, classical ML wins, and all eight families fail on the same compounds | DL loses |
| **2. At scale** | No deep family's learning curve is steeper, so more data does not reverse move 1 | DL still loses |
| **3. Out of domain** | On NCATS the ranking inverts; pretrained ChemBERTa goes from last to first | **DL wins** |

Move 3 is what converts a negative result into a methodological claim: a single
internal split — random *or* scaffold — is not sufficient evidence for choosing
a model class.

---

## R1. Dataset and its provenance  → **Fig. 1**, **Table 1**

**Claim.** The benchmark rests on a re-curated, fully auditable dataset, and
the assay metadata needed to interpret it is largely absent from ChEMBL.

- ChEMBL_37, 95,009 raw t½ records → 13,301 human liver microsomal → **2,603**
  compounds (strict) and **6,959** (permissive), via 25 pre-declared steps
  R1–R19 with a per-record removal log
  [`recuration_v2_funnel_strict.csv`; **not** the v1 file of the same stem]
- 462 assays, 459 publications, 2005–2025
  [`step6_provenance_summary_v2_strict.csv`]
- **Zero of 462 assays mention albumin, BSA or HSA**, and none reports a
  microsomal protein concentration. Incubation time is given for 139 (30.1%);
  substrate concentration for 99.6%, but only because the strict window
  requires it — across the 1,975-assay pre-filter pool it is 40.5%
  — *answers Reviewer 2 directly*
- Median t½ 29.0 min; unstable <0.5 h 50.3%, moderate 20.6%, stable ≥1 h 29.0%
- 1,408 Bemis–Murcko scaffolds, 253 cover half the set
- **No single property explains the endpoint: max ρ² = 2.15%** (HBD ρ = +0.147),
  6 of 10 significant after Holm [`step6_property_target_corr_v2_strict.csv`]

**One assay removed under a pre-declared rule.** `CHEMBL3882749` holds 147
molecules with only 3 distinct half-life values; 126 of its compounds reached
step R19 and were removed there. (The +0.216 r² inflation quoted earlier was
measured on the superseded 1,554-compound set and is not carried over.)

## R2. A measurement ceiling, computed not assumed  → **Fig. 2a**

**Claim.** The achievable r² is bounded by assay reproducibility, and the best
model is already close to it.

- 106 compounds measured in >1 independent HLM assay → σ = **0.825 ln-units**
  → **ceiling r² = 0.581** [`step6_ceiling_v2_strict.csv`]
- Median replicate disagreement 1.07-fold, but **18.9% of pairs differ >3-fold**
- Best observed 0.498 = **86% of the ceiling**

*Methods must state:* the 0.534 ceiling quoted earlier used σ from the old
1,554-compound set and does not transfer; recomputing on v2_strict is required.

## R3. Equal-budget benchmark, in domain  → **Fig. 2a,b**, **Table 2**

**Claim.** Given identical wall-clock tuning, classical ML wins — and the win
is not an artefact of unequal search.

- 400 combinations (8 families × 2 regimes × 5 repeats × 5 folds), one NVIDIA
  L4, **14.75 h**; no holdout, every compound tested exactly once per
  repeat × regime, per Ash et al. (2025)
- **Budget honoured: overrun mean 1.012×, worst family 1.028×**

| family | random r² | scaffold r² | penalty | configs in 120 s |
|---|---|---|---|---|
| SVR | **0.498 ± 0.027** | **0.369 ± 0.058** | 0.129 | 27.7 ± 2.0 |
| RF | 0.482 ± 0.026 | 0.345 ± 0.053 | 0.137 | 29.2 ± 10.1 |
| LGBM | 0.482 ± 0.029 | 0.343 ± 0.073 | 0.139 | 98.1 ± 56.5 |
| MLP | 0.469 ± 0.033 | 0.329 ± 0.065 | 0.140 | 37.4 ± 13.7 |
| DMPNN | 0.433 ± 0.032 | 0.297 ± 0.077 | 0.135 | 6.5 ± 1.8 |
| kNN | 0.430 ± 0.038 | 0.278 ± 0.070 | 0.152 | 341.5 ± 128.4 |
| ChemBERTa | 0.408 ± 0.042 | 0.275 ± 0.073 | 0.132 | 4.8 ± 1.0 |
| GCN | 0.393 ± 0.037 | 0.258 ± 0.084 | 0.135 | 7.7 ± 2.6 |

- Classical − deep = **+0.047 r²** (95% CI +0.041 to +0.054, p = 1.8 × 10⁻¹³,
  25 paired folds); SVR − MLP = +0.029 (CI +0.018 to +0.039)
- **The 71× spread in configurations tried does not predict accuracy**
  (ρ = +0.38, p = 0.35): kNN searched 341 configs for 0.430, ChemBERTa 4.8
  for 0.408 — *answers Reviewer 2's equal-HPO demand*
- **Scaffold penalty is uniform** (0.129–0.152; deep 0.136, classical 0.139):
  no evidence deep models degrade more gracefully

## R4. Why everything plateaus  → **Fig. 2c,d**

**Claim.** The limit is the data and the endpoint, not the architecture.

- **Mean off-diagonal residual correlation = 0.911** (0.841 ChemBERTa–kNN to
  0.981 SVR–LGBM) across all 2,603 compounds — from k-NN to a pretrained
  transformer, *the same compounds are mispredicted*
- Error falls monotonically with applicability domain (mean |error| 1.005 at
  NN ≤0.3, n = 87 → 0.655 at NN >0.8, n = 997) but **even the most in-domain
  compounds carry 0.655 ln-units of error**
- Error is **U-shaped in the target**: 1.121 at the fastest decile, 0.495
  mid-range, 1.128 at the slowest — **2.3×**, worst exactly where medicinal
  chemists decide

## R5. More data does not reverse it  → **Fig. 3a,b**

**Claim.** Every family is still improving, but no deep family is catching up.

- 8 families × 5 sizes (445 → 4,453) × 5 folds on v2_permissive, hyperparameters
  **frozen from the median-performing fold** of the main run so that only n varies
- All eight still rising at n = 4,453
- **r² per doubling: classical 0.0928 vs deep 0.0838** (Welch p = 0.237);
  ChemBERTa has the *shallowest* slope (0.0691)
- SVR is top at **every** size (0.157 at n = 445 → 0.446 at n = 4,453)

## R6. Out of domain the order inverts  → **Fig. 3c,d**, **Table 3**

**Claim.** On a genuinely external set, deep models win, and representation
generality — not model class — sets the order.

- NCATS (PubChem AID 1963597): 903 → **894** compounds via the same `dissect()`
  standardisation; **335 (37.5%) right-censored at 120 min, kept and flagged**
- **Median nearest-neighbour Tanimoto 0.288; 90% below 0.4** — extrapolation,
  not a harder split
- Primary metrics Spearman over all 894 and AUC at the ceiling, *not* r²:
  all eight families have negative r² on the uncensored subset

| | internal rank | external ρ (95% CI) | AUC | shift |
|---|---|---|---|---|
| ChemBERTa | 7 | **+0.456** (+0.403, +0.509) | **0.728** | **+6** |
| DMPNN | 5 | +0.429 (+0.373, +0.484) | 0.703 | +3 |
| GCN | 8 | +0.348 (+0.289, +0.406) | 0.664 | +5 |
| SVR | 1 | +0.339 (+0.279, +0.395) | 0.643 | −3 |
| kNN | 6 | +0.128 (+0.064, +0.195) | 0.557 | −2 |

- **Deep − classical = +0.129 Spearman** (CI +0.090 to +0.166) and **+0.073 AUC**
  (CI +0.048 to +0.096), 2,000 paired bootstrap resamples
- ChemBERTa − SVR = +0.118 Spearman (CI +0.060 to +0.175)
- **Internal ranking anti-correlates with external: ρ = −0.405**; the scaffold
  split does no better (−0.381) — *scaffold splitting is not a proxy for
  extrapolation*
- Mean external ρ by representation: ECFP4 0.263 (5 families) < graph 0.388 <
  pretrained SMILES 0.456 — while internal r² runs the other way
  (0.472 / 0.413 / 0.408)

## R7. What the accuracy costs  → **Table 4**

- CPU relative cost per fit: MLP 1× / GCN 7.4× / D-MPNN 19.3× / **ChemBERTa 94.6×**
- L4 speed-up: MLP 2.4× / GCN 8.4× / D-MPNN 20.7× / **ChemBERTa 40.3×** —
  the speed-up tracks parallelism, not depth; on the L4 ChemBERTa costs only
  5.5× an MLP
- Whole campaign 14.75 GPU-hours ≈ US$13 — **the finding, not the compute, was
  the expensive part**

---

## Figure and table inventory

| | Content | Status |
|---|---|---|
| Fig. 1 | Dataset characterisation (v2_strict) | done |
| Fig. 2 | Benchmark: accuracy, search, residual agreement, error profile | done |
| Fig. 3 | Scale and transfer: learning curves, slopes, inversion, representation | done |
| Table 1 | Curation funnel R1–R19 | from `recuration_v2_funnel_strict.csv` |
| Table 2 | Per-family accuracy, trials, time | from `benchmark_summary_v2_strict.csv` |
| Table 3 | Internal vs external ranking | from `leg10_internal_vs_external.csv` |
| Table 4 | Training cost, CPU vs L4 | from `vm_trial_gpu_vs_cpu.csv` |
| S1–S4 | Assay provenance, removal log, paired tests, bootstrap contrasts | saved |

## Reviewer demands → where answered

| Demand | Where |
|---|---|
| R1: no seed optimisation; HPO on validation only | R3 methods; 5×5 CV, no holdout |
| R1: outliers dropped from training only | R1 — no outlier dropping at all |
| R1: Ash et al. protocol | R3 design + paired CIs |
| R2: equal HPO for classical ML | R3, the 71× table |
| R2: chemical space / applicability domain | R1, R4, R6 |
| R2: assay provenance, albumin | R1 — zero of 462 assays |

## Limitations to state explicitly

1. Esaki et al. curated **CL_int, not t½**, and argue t½ "depends on
   experimental conditions" while CL_int is normalised — our endpoint is the
   one they consider less suitable.
2. Learning-curve hyperparameters transfer from v2_strict (n ≈ 1,665) to
   v2_permissive (n ≈ 4,453).
3. Censoring is endemic: the 1-minute floor in `CHEMBL3882749` and the
   120-minute ceiling in NCATS are the same pathology at opposite ends.
4. One external set, one endpoint, one GPU model — the inversion is
   demonstrated, not proven general.
