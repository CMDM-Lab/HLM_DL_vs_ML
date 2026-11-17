#!/usr/bin/env bash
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
# python src/08_benchmark.py --tag v2_strict --budget 120 \
#     --regimes random,scaffold --repeats 5 --folds 5

echo "--- 5. learning curve and external validation  (GPU, ~1 h)"
# python src/11_learning_curve.py --tag v2_permissive \
#     --families RF,LGBM,SVR,kNN,MLP,GCN,DMPNN,ChemBERTa --folds 5 \
#     --params results/benchmark/benchmark_per_fold.csv
# python src/13_external_validation.py --train-tag v2_strict --ext-tag ncats \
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
