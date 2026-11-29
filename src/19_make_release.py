#!/usr/bin/env python
"""Assemble the public repository under release/hlm-ml-vs-dl/.

The rule applied here is: ship everything needed to re-derive every number in
the paper without registering anywhere, and nothing that is merely a cache of
something shipped.

Included        source records (pinned), curated datasets, fold indices, all
                result tables, per-compound predictions, every script, figures
Excluded        regenerable binaries - molecular graph pickles (265 MB, rebuilt
                by 05_featurize.py), fingerprint .npz, downloaded ChemBERTa
                weights - and the superseded protocol-v1 outputs

    python src/19_make_release.py [--force]
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import shutil
import sys

import numpy as np
import pandas as pd

RW = Path(__file__).resolve().parents[1]
REL = RW / "release" / "hlm-ml-vs-dl"

# (source, destination) - destination is relative to the repository root
FILES = [
    # ---- code -------------------------------------------------------------
    *[(f"src/{n}", f"src/{n}") for n in [
        "00_rescope_chembl.py", "02_recurate_protocol_v2.py", "03_assay_provenance.py",
        "04_make_splits.py", "05_featurize.py", "07_local_timing_trial.py",
        "08_benchmark.py", "09_trial_report.py", "10_chemical_space.py",
        "11_learning_curve.py", "12_prepare_ncats.py", "13_external_validation.py",
        "14_analyse_leg10.py", "16_manuscript.py", "17_provenance_v2.py",
        "18_additional_file.py", "19_make_release.py",
        "20_figure2_benchmark.py", "21_residuals.py",
        "25_analyse_budget10x.py", "31_ceiling_ci.py", "32_review_analyses.py",
        "34_seed_variance.py", "43_regen_provenance_doc.py",
        "46_consensus_errors.py", "51_tanimoto_scale.py",
        "hlm_models.py", "figstyle.py", "prepare_chemberta.py"]],
    # The scripts that edited the submitted .docx are deliberately NOT shipped:
    # none of them computes a result, and none can run here because the Word
    # files they operate on are not redistributed. The two that did compute
    # something are kept above - 43 writes docs/assay_sources.md from the
    # result tables, and the Tanimoto reference scale quoted in Methods was
    # split out of 49_methods_stats.py into 51_tanimoto_scale.py.
    *[(f"vm/{n}", f"vm/{n}") for n in [
        "setup_vm.sh", "run_full.sh", "run_trial.sh", "run_leg10.sh",
        "run_budget10x.sh", "run_seeds.sh", "seeds_done.py",
        "seeds_accumulate.py", "test_run_seeds.sh",
        "poll_and_run.sh", "upload_inputs.sh", "requirements-vm.txt"]],
    # ---- datasets ---------------------------------------------------------
    ("data/recurated_v2/HLM_v2_strict.csv", "data/recurated_v2/HLM_v2_strict.csv"),
    ("data/recurated_v2/HLM_v2_permissive.csv", "data/recurated_v2/HLM_v2_permissive.csv"),
    ("data/HLM_ncats.csv", "data/HLM_ncats.csv"),
    ("data/cv_splits_v2_strict.json", "data/cv_splits_v2_strict.json"),
    ("data/cv_splits_v2_permissive.json", "data/cv_splits_v2_permissive.json"),
    # ---- curation audit ---------------------------------------------------
    ("results/recuration_v2_funnel_strict.csv", "results/recuration_v2_funnel_strict.csv"),
    ("results/recuration_v2_funnel_permissive.csv", "results/recuration_v2_funnel_permissive.csv"),
    ("results/recuration_v2_removal_log_strict.csv.gz", "results/recuration_v2_removal_log_strict.csv.gz"),
    ("results/recuration_v2_removal_log_permissive.csv.gz", "results/recuration_v2_removal_log_permissive.csv.gz"),
    ("results/ncats_funnel.csv", "results/ncats_funnel.csv"),
    ("results/ncats_removal_log.csv", "results/ncats_removal_log.csv"),
    # ---- benchmark --------------------------------------------------------
    ("results/full-v2-strict.csv", "results/full-v2-strict.csv"),
    ("results/benchmark_summary_v2_strict.csv", "results/benchmark_summary_v2_strict.csv"),
    ("results/benchmark_paired_v2_strict.csv", "results/benchmark_paired_v2_strict.csv"),
    ("results/benchmark_residual_correlation_v2_strict.csv", "results/benchmark_residual_correlation_v2_strict.csv"),
    ("results/benchmark_per_compound_error_v2_strict.csv", "results/benchmark_per_compound_error_v2_strict.csv"),
    ("results/step6_ceiling_v2_strict.csv", "results/step6_ceiling_v2_strict.csv"),
    ("results/step6_ceiling_v2_strict_ci.csv", "results/step6_ceiling_v2_strict_ci.csv"),
    # ---- tuning-budget robustness (10x) -----------------------------------
    ("results/budget10x/budget10x-v2-strict.csv", "results/budget10x/budget10x-v2-strict.csv"),
    ("results/budget10x/curve_budget10x-v2-strict.csv", "results/budget10x/curve_budget10x-v2-strict.csv"),
    ("results/budget10x_paired.csv", "results/budget10x_paired.csv"),
    ("results/budget10x_curve_summary.csv", "results/budget10x_curve_summary.csv"),
    ("results/budget10x_consistency.csv", "results/budget10x_consistency.csv"),
    # ---- seed robustness --------------------------------------------------
    ("results/seeds/seeds2-v2-strict.csv", "results/seeds/seeds2-v2-strict.csv"),
    ("results/seed_variance_summary.csv", "results/seed_variance_summary.csv"),
    ("results/seed_variance_contrast.csv", "results/seed_variance_contrast.csv"),
    # ---- checks added in revision ----------------------------------------
    ("results/review_censoring.csv", "results/review_censoring.csv"),
    ("results/review_baselines.csv", "results/review_baselines.csv"),
    ("results/review_ad_threshold.csv", "results/review_ad_threshold.csv"),
    ("results/review_multiplicity.csv", "results/review_multiplicity.csv"),
    # ---- consensus errors -------------------------------------------------
    ("results/consensus_error_subset_v2_strict.csv", "results/consensus_error_subset_v2_strict.csv"),
    ("results/consensus_error_contrasts_v2_strict.csv", "results/consensus_error_contrasts_v2_strict.csv"),
    ("results/consensus_error_deciles_v2_strict.csv", "results/consensus_error_deciles_v2_strict.csv"),
    ("results/tanimoto_reference_scale_v2_strict.csv", "results/tanimoto_reference_scale_v2_strict.csv"),
    # ---- scale and transfer ----------------------------------------------
    ("results/learning_curve_v2_permissive.csv", "results/learning_curve_v2_permissive.csv"),
    ("results/leg10_learning_curve_summary.csv", "results/leg10_learning_curve_summary.csv"),
    ("results/external_validation_ncats.csv", "results/external_validation_ncats.csv"),
    ("results/leg10_external_bootstrap.csv", "results/leg10_external_bootstrap.csv"),
    ("results/leg10_external_contrasts.csv", "results/leg10_external_contrasts.csv"),
    ("results/leg10_internal_vs_external.csv", "results/leg10_internal_vs_external.csv"),
    # ---- chemical space and provenance ------------------------------------
    ("results/step6_provenance_summary_v2_strict.csv", "results/step6_provenance_summary_v2_strict.csv"),
    ("results/step6_assay_provenance_v2_strict.csv", "results/step6_assay_provenance_v2_strict.csv"),
    ("results/step6_properties_v2_strict.csv", "results/step6_properties_v2_strict.csv"),
    ("results/step6_property_summary_v2_strict.csv", "results/step6_property_summary_v2_strict.csv"),
    ("results/step6_property_target_corr_v2_strict.csv", "results/step6_property_target_corr_v2_strict.csv"),
    ("results/step6_scaffold_coverage_v2_strict.csv", "results/step6_scaffold_coverage_v2_strict.csv"),
    ("results/step6_applicability_domain_v2_strict.csv", "results/step6_applicability_domain_v2_strict.csv"),
    # ---- timing -----------------------------------------------------------
    ("results/step4_local_timing_v2_strict.csv", "results/step4_local_timing_v2_strict.csv"),
    ("results/step4_local_timing_summary_v2_strict.csv", "results/step4_local_timing_summary_v2_strict.csv"),
    ("results/si_training_cost.csv", "results/si_training_cost.csv"),
    ("results/vm_trial_gpu_vs_cpu.csv", "results/vm_trial_gpu_vs_cpu.csv"),
    # ---- figures ----------------------------------------------------------
    *[(f"figures/{n}", f"figures/{n}") for n in [
        "fig1_dataset_characterisation_v2_strict.png",
        "fig1_dataset_characterisation_v2_strict.pdf",
        "fig2_benchmark_results.png", "fig2_benchmark_results.pdf",
        "fig3_learning_curves.png", "fig3_learning_curves.pdf",
        "fig4_external_transfer.png", "fig4_external_transfer.pdf"]],
    # ---- supporting information -------------------------------------------
    # The supplement is generated by src/18_additional_file.py from the result
    # tables above; it ships so a reader can open it without running anything.
    ("manuscript/Supporting_Information.docx", "manuscript/Supporting_Information.docx"),
    # ---- documentation ----------------------------------------------------
    ("docs/10_protocol_v2.md", "docs/curation_protocol_v2.md"),
    ("docs/03_step2_split_design.md", "docs/split_design.md"),
    ("docs/11_full_run_relay.md", "docs/cloud_run_relay.md"),
    ("docs/12_results_outline.md", "docs/results_outline.md"),
    ("docs/02_assay_provenance_report.md", "docs/assay_sources.md"),
    ("docs/13_budget10x_proposal.md", "docs/tuning_budget_robustness.md"),
]


def copy_predictions():
    """Per-compound predictions, as the loose .npy files the scripts read.

    An earlier version bundled these into two .npz archives, which is tidier
    but silently broke src/13_external_validation.py and src/14_analyse_leg10.py,
    both of which open results/predictions_ext/ext_pred_<family>.npy directly.
    Browsing convenience is not worth a repository that cannot reproduce itself.
    """
    made = []
    for sub in ("predictions_full_v2_strict", "predictions_ext"):
        d = RW / "results" / sub
        if not d.exists():
            print(f"   MISSING results/{sub}; skipped")
            continue
        out = REL / "results" / sub
        out.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in sorted(d.glob("*.npy")):
            shutil.copy2(f, out / f.name)
            n += 1
        made.append((sub, n, sum(f.stat().st_size for f in out.glob("*.npy"))))
    return made


def pin_source_records():
    """Ship the raw ChEMBL response, compressed, so the curation is replayable."""
    src = RW / "data" / "chembl_cache" / "rescope_T12_hr.json"
    if not src.exists():
        print("   MISSING rescope_T12_hr.json; source records not pinned")
        return None
    dst = REL / "data" / "raw" / "chembl37_T12_hr.json.gz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 keeps the archive byte-identical between rebuilds; the default
    # stamps the current time into the gzip header, which makes this 2.4 MB
    # blob look modified on every run and re-upload itself on every push.
    with src.open("rb") as fi, dst.open("wb") as raw, \
            gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as fo:
        shutil.copyfileobj(fi, fo)
    return dst.stat().st_size


SCAFFOLD = {

"README.md": """# Does deep learning pay off for human liver microsomal stability prediction?

Code, data and results for a benchmark of eight model families on human liver
microsomal (HLM) half-life, run under an identical hyperparameter tuning budget,
with learning curves, external validation and measured compute cost.

## What the study found

| | Result |
|---|---|
| In domain (5x5 CV) | Classical ML beats deep learning by +0.047 r2 (95% CI +0.041 to +0.054) |
| Why everything plateaus | All eight families mispredict the same compounds (mean residual r = 0.91); the best model reaches {CEILING_PCT} of a {CEILING_R2} measurement ceiling |
| At scale | Every family still improving at n = 4,453, but no deep family gains faster (0.0928 vs 0.0838 r2 per doubling, p = 0.24) |
| Out of domain (NCATS) | The ranking **inverts**: deep leads by +0.129 Spearman rho; ChemBERTa goes from last to first |
| Practical reading | A random or scaffold split ranks the families in close to the opposite order from a genuinely external set |

## Layout

```
data/        curated datasets, fold indices, and the pinned ChEMBL source records
src/         curation, featurisation, benchmark, analysis and figure scripts
vm/          scripts that ran the benchmark on Google Cloud GPU instances
results/     every table behind every number in the paper
figures/     Figures 1-4 as PNG and PDF
docs/        curation protocol, split design, cloud run log, results outline
MANIFEST.csv path, size and SHA-256 prefix of every file here
```

## Datasets

| File | Compounds | Purpose |
|---|---|---|
| `data/recurated_v2/HLM_v2_strict.csv` | 2,603 | the benchmark dataset; substrate concentration restricted to 0.1-3.0 uM |
| `data/recurated_v2/HLM_v2_permissive.csv` | 6,959 | learning curves only; same 0.1-3.0 uM window, but a record is kept when no concentration is stated |
| `data/HLM_ncats.csv` | 894 | external test set, PubChem AID 1963597 |

Fold indices for both datasets and both split regimes are in
`data/cv_splits_*.json`, so the exact partitions can be reproduced without
re-running the split code.

## Reproducing

```bash
conda env create -f environment.yml && conda activate hlm
bash reproduce.sh            # see the file for the stage-by-stage order
```

`reproduce.sh` regenerates every table and figure from the released results.
Re-running the benchmark itself needs a GPU and about 15 GPU-hours; see
`docs/cloud_run_relay.md`. Molecular graphs and fingerprints are not shipped
because `src/05_featurize.py` rebuilds them in a few minutes.

## Licence

Code under MIT (`LICENSE`). Data and figures under CC BY 4.0
(`LICENSE-DATA`). The underlying records come from ChEMBL (CC BY-SA 3.0) and
PubChem (public domain); neither requires registration.

## Citation

See `CITATION.cff`. The manuscript is prepared for *Advanced Science*; the
supporting document is `manuscript/Supporting_Information.docx` (Tables S1-S20)
and the four supporting data files are released as Data S1-S4:

| Supporting item | File |
|---|---|
| Data S1 | per-record removal log, strict dataset |
| Data S2 | per-assay protocol record |
| Data S3 | per-record removal log, permissive dataset |
| Data S4 | cross-validation fold indices |
""",

"LICENSE": """MIT License

Copyright (c) 2026 Pei-Hua Wang, Yue-Chen Jhong, Jia-Cheng Hong, Bo-Han Su,
Yufeng Jane Tseng

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
""",

"LICENSE-DATA": """The datasets, result tables and figures in this repository are released under
the Creative Commons Attribution 4.0 International licence (CC BY 4.0):
https://creativecommons.org/licenses/by/4.0/

They are derived from two public sources that require no registration:

  ChEMBL release 37   https://www.ebi.ac.uk/chembl/   CC BY-SA 3.0
  PubChem AID 1963597 https://pubchem.ncbi.nlm.nih.gov/bioassay/1963597
                      public domain (US government work)

Redistribution of the ChEMBL-derived records (data/raw/, data/HLM_v2_*.csv)
remains subject to ChEMBL's share-alike terms.
""",

"requirements.txt": """# Analysis and figures (CPU only). Deep-model training additionally needs
# torch; see vm/requirements-vm.txt for the GPU environment that ran the
# benchmark.
numpy>=1.26
pandas>=2.1
scipy>=1.11
scikit-learn>=1.4
matplotlib>=3.8
rdkit>=2023.9
lightgbm>=4.3
optuna>=3.5
statsmodels>=0.14
python-docx>=1.1
""",

"requirements-lock.txt": """# Exact versions of the CPU analysis environment that produced the released
# tables and figures. requirements.txt gives compatible floors; this file
# records what actually ran, so a reader who wants bit-identical output can
# reproduce the environment rather than a compatible one.
numpy==2.4.6
pandas==3.1.0
scipy==1.17.1
scikit-learn==1.9.1
matplotlib==3.11.2
rdkit==2026.9.1
statsmodels==0.15.0
python-docx==1.2.0
#
# The benchmark itself ran on a Google Cloud Deep Learning VM image
# (pytorch-2-9-cu129-ubuntu-2404-nvidia-580). Its PyTorch build is recorded
# per run in results/full-v2-strict.csv:
#
#   torch==2.9.1+cu129
#   platform  Linux-7.0.0-1014-gcp-x86_64-with-glibc2.39
#
# lightgbm, optuna and transformers were installed on that image from PyPI at
# run time under the floors in vm/requirements-vm.txt; their exact resolved
# versions were not captured in the run record, so they are left unpinned here
# rather than guessed. Re-running the benchmark is not needed to reproduce any
# table or figure: the per-fold results and per-compound predictions ship.
""",

"environment.yml": """name: hlm
channels:
  - conda-forge
dependencies:
  - python=3.11
  - numpy>=1.26
  - pandas>=2.1
  - scipy>=1.11
  - scikit-learn>=1.4
  - matplotlib>=3.8
  - rdkit>=2023.9
  - lightgbm>=4.3
  - optuna>=3.5
  - statsmodels>=0.14
  - pip
  - pip:
      - python-docx>=1.1
""",

"reproduce.sh": """#!/usr/bin/env bash
# Regenerate every table and figure from the released results.
#
# Stages 1-3 re-derive the datasets from the pinned ChEMBL records and need
# RDKit. Stages 4-5 re-run the benchmark and need a GPU and ~15 GPU-hours;
# they are commented out because the released results already contain their
# output. Stages 6-9 are the analysis and typesetting, and run in minutes on
# a laptop.
set -euo pipefail
export HLM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "--- 1. curation (ChEMBL records -> curated datasets)"
# python src/02_recurate_protocol_v2.py --window both

echo "--- 2. splits"
# python src/04_make_splits.py --dataset data/recurated_v2/HLM_v2_strict.csv --tag v2_strict
# python src/04_make_splits.py --dataset data/recurated_v2/HLM_v2_permissive.csv --tag v2_permissive

echo "--- 3. featurisation (rebuilds the graphs and fingerprints not shipped)"
# python src/05_featurize.py --dataset data/recurated_v2/HLM_v2_strict.csv --tag v2_strict
# python src/05_featurize.py --dataset data/recurated_v2/HLM_v2_permissive.csv --tag v2_permissive
# python src/12_prepare_ncats.py

echo "--- 4. benchmark   (GPU, ~15 h; see docs/cloud_run_relay.md)"
# python src/08_benchmark.py --tag v2_strict --budget 120 \\
#     --regimes random,scaffold --repeats 5 --folds 5

echo "--- 5. learning curve and external validation  (GPU, ~1 h)"
# python src/11_learning_curve.py --tag v2_permissive \\
#     --families RF,LGBM,SVR,kNN,MLP,GCN,DMPNN,ChemBERTa --folds 5 \\
#     --params results/benchmark/benchmark_per_fold.csv
# python src/13_external_validation.py --train-tag v2_strict --ext-tag ncats \\
#     --params results/benchmark/benchmark_per_fold.csv

echo "--- 6. dataset characterisation and Figure 1"
python src/10_chemical_space.py --tag v2_strict

echo "--- 7. where the assays came from"
python src/17_provenance_v2.py
python src/43_regen_provenance_doc.py    # rewrites docs/assay_sources.md

echo "--- 7b. Tanimoto reference scale quoted in Methods"
python src/51_tanimoto_scale.py

echo "--- 8. per-compound residual tables"
python src/21_residuals.py

echo "--- 9. measurement ceiling with its confidence interval"
python src/31_ceiling_ci.py

echo "--- 10. checks added in revision (censoring, baselines, domain, multiplicity)"
python src/32_review_analyses.py

echo "--- 11. tuning-budget robustness (120 s against 1,200 s)"
python src/25_analyse_budget10x.py

echo "--- 12. seed robustness of the external result"
python src/34_seed_variance.py

echo "--- 13. the compounds every family gets wrong"
python src/46_consensus_errors.py

echo "--- 14. Figures 2-4"
python src/20_figure2_benchmark.py
python src/14_analyse_leg10.py

echo "--- 15. supporting information"
python src/18_additional_file.py

echo "done"
""",

"data/README.md": """# Datasets

## Columns

`HLM_v2_strict.csv`, `HLM_v2_permissive.csv`

| Column | Meaning |
|---|---|
| `mol_id` | row index, and the index used by the fold files |
| `canonical_smiles` | standardised parent structure (RDKit Cleanup, LargestFragmentChooser, Uncharger) |
| `t_half_hr` | half-life in hours; the mean when a parent had several concordant records |
| `ln_t_half` | natural log of `t_half_hr`; **the modelling target** |
| `log10_t_half` | base-10 log, for reference only |
| `class_3` | unstable (<0.5 h) / moderate (0.5-1 h) / stable (>=1 h) |
| `n_records` | records averaged into this row |
| `substrate_uM` | substrate concentration reported by the source assay |
| `molecule_chembl_id`, `assay_chembl_id`, `document_chembl_id` | provenance |
| `assay_description` | the source assay's description string |
| `inchikey`, `mw`, `max_ring_size`, `n_fragments` | structure descriptors used by the curation rules |
| `murcko_scaffold` | Bemis-Murcko scaffold, used by the scaffold split |

`HLM_ncats.csv` has the same target columns plus:

| Column | Meaning |
|---|---|
| `censored` | `True` when the measurement hit the 120-minute assay ceiling (335 of 894) |
| `spread_min` | spread between replicate measurements, in minutes |
| `nn_tanimoto` | ECFP4 Tanimoto to the nearest compound in `HLM_v2_strict.csv` |
| `cid` | PubChem compound identifier |

## Fold indices

`cv_splits_v2_strict.json` and `cv_splits_v2_permissive.json` hold, under
`splits`, one entry per `<regime>_r<repeat>_f<fold>` with `train`, `valid` and
`test` lists of `mol_id` values. Five repeats of five folds for each of the
`random` and `scaffold` regimes. Every compound appears in exactly one test
fold per repeat and regime; no compounds are held out.

## Pinned source records

`raw/chembl37_T12_hr.json.gz` is the ChEMBL_37 response for all T1/2 activity
records in hour units, as retrieved on 2026-10-25. It is the input to
`src/02_recurate_protocol_v2.py` and is shipped so the curation can be replayed
without querying ChEMBL, whose contents change between releases.
""",
}


EXTRA = {
"CITATION.cff": """cff-version: 1.2.0
message: If you use this dataset or code, please cite the article below.
title: >-
  Does deep learning pay off for human liver microsomal stability prediction?
  A benchmark of eight model families under equal tuning budgets
authors:
  - family-names: Wang
    given-names: Pei-Hua
    affiliation: National Taiwan University
  - family-names: Jhong
    given-names: Yue-Chen
    affiliation: National Taiwan University
  - family-names: Hong
    given-names: Jia-Cheng
    affiliation: National Taiwan University
  - family-names: Su
    given-names: Bo-Han
    affiliation: Yoda Therapeutics Inc.
  - family-names: Tseng
    given-names: Yufeng Jane
    affiliation: National Taiwan University
    email: yjtseng@csie.ntu.edu.tw
keywords:
  - metabolic stability
  - human liver microsomes
  - ADME
  - QSAR
  - deep learning
  - benchmark
  - applicability domain
  - external validation
license: MIT
repository-code: "https://github.com/CMDM-Lab/HLM_DL_vs_ML"
""",

".gitignore": """# Regenerable featurisation - rebuilt by src/05_featurize.py
*.pkl
features_*.npz
graphs_*.pkl

# Downloaded model weights - fetched from HuggingFace by prepare_chemberta.py
chemberta/

# Local caches and scratch
__pycache__/
*.pyc
.DS_Store
.ipynb_checkpoints/
logs/
""",
}


def write_scaffolding():
    # The README quotes the measurement ceiling.  It is read from the result
    # table rather than typed in, so a re-estimate cannot leave the repository
    # front page quoting a superseded value.
    # NOTE step6_ceiling_v2_strict.csv holds the first, unfiltered estimate
    # (0.581 over 106 compounds) that the revision superseded; the headline
    # figure is the R15-filtered, duplicate-excluded one in the _ci table.
    import csv as _csv
    with open(RW / "results" / "step6_ceiling_v2_strict_ci.csv") as fh:
        ceil = next(iter(_csv.DictReader(fh)))
    subs = {"{CEILING_R2}": f"{float(ceil['ceiling_r2']):.3f}",
            "{CEILING_PCT}": f"{float(ceil['pct_of_ceiling']):.0f}%"}

    for name, text in {**SCAFFOLD, **EXTRA}.items():
        for k, v in subs.items():
            text = text.replace(k, v)
        f = REL / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing release directory")
    args = ap.parse_args()

    if REL.exists():
        if not args.force:
            print(f"{REL.relative_to(RW)} already exists; pass --force to rebuild")
            return 1
        # Once the release has been pushed, REL is a git working tree.  Wiping
        # it wholesale would take .git with it -- and the sandbox refuses to
        # unlink .git/config, so the delete fails half-way and leaves a
        # mangled tree.  Clear the contents and leave the repository metadata.
        for child in REL.iterdir():
            if child.name == ".git":
                continue
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    REL.mkdir(parents=True, exist_ok=True)

    copied, missing = [], []
    for src, dst in FILES:
        s = RW / src
        if not s.exists():
            missing.append(src)
            continue
        d = REL / dst
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
        copied.append(dst)

    write_scaffolding()
    preds = copy_predictions()
    raw_bytes = pin_source_records()

    print(f"copied {len(copied)} files")
    if missing:
        print(f"MISSING {len(missing)}:")
        for m in missing:
            print(f"   {m}")
    for name, n, sz in preds:
        print(f"copied {n} prediction arrays -> results/{name}/ ({sz/1e6:.1f} MB)")
    if raw_bytes:
        print(f"pinned source records -> data/raw/chembl37_T12_hr.json.gz "
              f"({raw_bytes/1e6:.1f} MB)")

    # ---- manifest with checksums, so a download can be verified -------------
    rows = []
    for f in sorted(REL.rglob("*")):
        # .git is the push history, not part of the release
        if ".git" in f.relative_to(REL).parts:
            continue
        if f.is_file():
            h = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
            rows.append(dict(path=str(f.relative_to(REL)),
                             bytes=f.stat().st_size, sha256_16=h))
    man = pd.DataFrame(rows)
    man.to_csv(REL / "MANIFEST.csv", index=False)
    total = man.bytes.sum()
    print(f"\n{len(man)} files, {total/1e6:.1f} MB total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
