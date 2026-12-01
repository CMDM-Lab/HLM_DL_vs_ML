#!/usr/bin/env bash
# Regenerate the analysis tables from the released run outputs.
#
# results/ ships the curation record and what the benchmark actually ran
# - the per-fold records, the prediction arrays, the learning curve, the
# external validation, the budget curve and the seed repeats. Every table
# derived from those is recomputed here rather than shipped.
#
# Stages 1-2 re-derive the datasets from the pinned ChEMBL records and are
# commented out because the curated datasets and fold indices are shipped.
# Stage 3 is not optional and needs RDKit. Stages 4-5 re-run the benchmark and
# need a GPU and about 15 GPU-hours; they are commented out because their
# output is shipped. Stages 6-14 run in minutes on a laptop. The scripts that
# typeset the article, its Supporting Information and Figure 2 are not part of
# this repository.
set -euo pipefail
export HLM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "--- 1. curation (ChEMBL records -> curated datasets)"
# python src/02_curate_protocol.py --window both

echo "--- 2. splits"
# python src/04_make_splits.py --dataset data/curated/HLM_strict.csv --tag strict
# python src/04_make_splits.py --dataset data/curated/HLM_permissive.csv --tag permissive

echo "--- 3. featurisation (rebuilds the fingerprints and graphs, not shipped)"
# Needed, not optional: stage 6 reads results of this step, and the feature
# files are not in the repository because this rebuilds them in a few minutes.
python src/05_featurize.py --dataset data/curated/HLM_strict.csv --tag strict
# The permissive features and the NCATS set feed the GPU stages only.
# python src/05_featurize.py --dataset data/curated/HLM_permissive.csv --tag permissive
# python src/12_prepare_ncats.py

echo "--- 4. benchmark   (GPU, ~15 h; see requirements-gpu.txt)"
# python src/08_benchmark.py --tag strict --budget 120 \
#     --regimes random,scaffold --repeats 5 --folds 5

echo "--- 5. learning curve and external validation  (GPU, ~1 h)"
# python src/11_learning_curve.py --tag permissive \
#     --families RF,LGBM,SVR,kNN,MLP,GCN,DMPNN,ChemBERTa --folds 5 \
#     --params results/benchmark/benchmark_per_fold.csv
# python src/13_external_validation.py --train-tag strict --ext-tag ncats \
#     --params results/benchmark/benchmark_per_fold.csv

echo "--- 6. dataset characterisation and Figure 1"
python src/10_chemical_space.py --tag strict

echo "--- 7. where the assays came from"
python src/17_provenance.py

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

echo "--- 12. learning-curve and external-transfer tables (Figures 3-4)"
python src/14_analyse_leg10.py

echo "--- 13. seed robustness of the external result"
# reads leg10_external_bootstrap.csv, written by the stage above
python src/34_seed_variance.py

echo "--- 14. the compounds every family gets wrong"
python src/46_consensus_errors.py

echo "done"
