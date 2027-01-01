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


# ---------------------------------------------------------------------------
# Revision 1. Stages 15-25 run on a laptop in minutes, like 6-14 above.
# The GPU runs and the Biogen curation are commented out for the same reason
# as stages 1-5: what they produce is shipped.
# ---------------------------------------------------------------------------

echo "--- 15. dependence-aware intervals (Nadeau-Bengio) for every contrast"
python src/70_dependence_aware_intervals.py

echo "--- 16. internal and external compared on one metric"
python src/71_matched_metric_external.py

echo "--- 17. external metrics and the eight-family ensemble"
python src/72_external_metrics_ensembles.py

echo "--- 18. provenance of the reproducibility bound"
python src/73_reproducibility_bound_provenance.py

echo "--- 19. what the consensus-error compounds have in common"
python src/74_consensus_error_causes.py

echo "--- 20. analogue overlap between training and test folds"
python src/75_analogue_overlap.py

echo "--- 21. split diagnostics"
python src/77_split_diagnostics_summary.py

echo "--- 22. functional-group screen over the consensus-error set"
python src/86_functional_group_screen.py

echo "--- 23. budget sweep summarised (Figure 3f,g and Table S8)"
python src/88_sweep_summary.py

echo "--- 24. convergence-based tuning budget against the published one"
python src/79_convergence_budget.py

echo "--- 25. second external set: transfer, and error against distance"
python src/84_analyse_biogen_external.py
python src/89_biogen_distance_strata.py

echo "--- 26. every ensemble subset of the eight families"
python src/78_ensemble_subsets.py

echo "--- 27. nested cross-validation against the published protocol"
python src/83_nested_cv_summary.py

echo "--- 28. inner folds of the nested cross-validation, re-derived and re-checked"
# Reads the outer splits and the seed rule; refits nothing, needs no GPU.
python src/94_nested_fold_indices.py --tag strict

# --- revision GPU runs; results/e1-sweep-strict.csv and e3-nested5-strict.csv
# python src/80_benchmark_budget_modes.py --mode trials --tag strict \
#     --regimes random,scaffold --repeats 5 --folds 5
# python src/81_nested_cv.py --tag strict --regimes random,scaffold \
#     --repeats 5 --folds 5 --inner-folds 5
# python src/85_derive_n.py          # equal-evaluation budgets from that sweep
#   results/e3-nested5-strict.csv is what src/83 reduces to the cited table.

# --- Biogen external set; shipped curated as data/HLM_biogen.csv
# python src/76_biogen_external_candidate.py   # reads the public Biogen file
# python src/82_prepare_biogen.py
# python src/05_featurize.py --dataset data/HLM_biogen.csv --tag biogen
# python src/13_external_validation.py --train-tag strict --ext-tag biogen \
#     --params results/full-strict.csv


echo "done"
