# Step 2 — Data splitting and cross-validation design

Script `src/04_make_splits.py` · log `logs/step2_splits.log`
Artefacts `data/cv_splits.json` (authoritative), `data/cv_splits.csv` (wide, convenient),
`results/step2_split_diagnostics.csv` (per-fold checks).

---

## 1. Why repeated cross-validation rather than a holdout

Reviewer 1 wrote that "the choice of a single train-test split is insufficient to
determine differences between methods" and directed the authors to follow "the 5x5 cross
validation procedure described therein" in **Ash et al.** — Ash JR, Wognum C,
Rodríguez-Pérez R, Aldeghi M, Cheng AC, Clevert D-A, Engkvist O, Fang C, Price DJ,
Hughes-Oliver JM, Walters WP, *Practically Significant Method Comparison Protocols for
Machine Learning in Small Molecule Drug Discovery*, **J Chem Inf Model 2025, 65,
9398–9411**, doi 10.1021/acs.jcim.5c01609 (code at
`github.com/polaris-hub/polaris-method-comparison`).

Verified against the published PDF held in the read-only directory at
`HLM/Practically Significant Method Comparison Protocols for Machine Learning in Small
Molecule Drug Discovery.pdf`.

The arithmetic for preferring repeated CV is independent of that citation. A 10 % holdout
is 155 compounds. For a model at *r*² = 0.66, the Fisher-*z* 95 % confidence interval on
*r*² is:

| Test-set size | 95 % CI on *r*² | Half-width |
|---|---|---|
| 155 (a 10 % holdout) | 0.564 – 0.739 | **±0.088** |
| 311 (one CV fold) | 0.594 – 0.718 | ±0.062 |
| 1,554 (all folds pooled) | 0.632 – 0.687 | ±0.027 |

The gap between the best and worst model family in the existing leakage-free benchmark is
0.661 − 0.605 = **0.056**, smaller than the ±0.088 uncertainty a 155-compound holdout
carries. Such a holdout **cannot** discriminate between the models this paper is about.
Twenty-five folds give a distribution and support paired tests across families on
identical partitions.

**Decision: repeated 5 × 5 cross-validation over all 1,554 compounds, no holdout.**

## 2. Design

| | |
|---|---|
| Repeats × folds | 5 × 5 = 25 evaluation folds per regime |
| Regimes | `random` (stratified) and `scaffold` (Bemis–Murcko grouped) |
| Total folds | 50 |
| Stratification | 10 equal-frequency bins of ln t½ |
| Scaffold grouping | `StratifiedGroupKFold`, so no scaffold is ever shared between train and test |
| Inner validation | 20 % of each outer training partition, split by the same mechanism |
| Fold sizes | train 993–995, valid 249, test 310–312 |
| Base seed | 20261024 (repeat *r* uses seed + *r*) |

Hyperparameter search and early stopping may see only `valid`. `test` is untouched until
final scoring. This is the direct remedy for the two procedural errors Reviewer 1
identified — hyperparameters selected on test data, and seeds chosen for best test
performance. Seeds here are fixed in advance and never tuned.

Both regimes use the **same** 25-fold structure, so random and scaffold results are
paired and the difference between them is itself a measurable quantity — which is one of
the three axes on which deep learning is given a chance to win.

## 3. Verification

Every check in `results/step2_split_diagnostics.csv`, over all 50 folds:

| Check | Result |
|---|---|
| Each fold partitions all 1,554 compounds exactly once | **True** |
| Maximum train ∩ test overlap | **0** |
| Maximum valid ∩ test overlap | **0** |
| Scaffold regime: maximum shared scaffolds train/test | **0** |
| Random regime: mean shared scaffolds train/test | 107.9 |
| Test-vs-full distribution, Kolmogorov–Smirnov | random min *p* = 0.908, median 1.000; scaffold min *p* = 0.900, median 0.995 |
| Folds failing the KS match at *p* < 0.05 | **0 / 50** |

The KS result is the formal version of the original requirement that the test
distribution match the whole dataset: no fold, in either regime, is distinguishable from
the full target distribution.

## 4. How much harder is the scaffold split

Median Tanimoto similarity (ECFP4, 2048 bits) from each test compound to its nearest
neighbour in the training pool:

| Regime | Median NN Tanimoto | Mean NN Tanimoto |
|---|---|---|
| random | 0.776 | 0.750 |
| scaffold | 0.689 | 0.638 |

The scaffold regime reduces median train–test similarity by **0.087 Tanimoto units**.
This is the quantitative sense in which it is the harder task, and it gives the
manuscript a number rather than an assertion when it describes the two regimes.

Note that even under scaffold splitting the median nearest neighbour is at 0.689 — these
are not disjoint chemical worlds. With 795 scaffolds over 1,554 compounds and 70 %
singletons, perfect chemotype separation is not achievable on this dataset, and the
manuscript should say so rather than imply that the scaffold split tests true
extrapolation.

## 5. Contract for every downstream model

`data/cv_splits.json` is the single source of truth. Its `splits` object maps a fold name
(`{regime}_r{repeat}_f{fold}`) to three lists of `mol_id` values — `train`, `valid`,
`test` — which index `data/HLM_clean_1554.csv`. Every model, classical and deep, must
load this file and must not re-derive partitions. That is what makes the paired
statistical comparison between families legitimate.
