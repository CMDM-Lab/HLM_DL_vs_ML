#!/usr/bin/env bash
# Upload the trial inputs to the bucket. RUN THIS ON YOUR LAPTOP, before
# creating the VM - handoff-peihua.md Step 4. Costs nothing; no VM is running.
#
#     bash vm/upload_inputs.sh              # v2_strict only (the trial)  ~53 MB
#     DATASETS="v2_strict v2_permissive" bash vm/upload_inputs.sh   # ~160 MB
#
# handoff-peihua.md Step 4 requires checking that no .env, key, token or
# credential .json goes up. The guard below refuses to run if it finds one.

set -euo pipefail

BUCKET="gs://peihua-exp-2026-data"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASETS="${DATASETS:-v2_strict}"

cd "${ROOT}"

echo "=============================================================="
echo " 0. Credential guard (handoff Step 4)"
echo "=============================================================="
SUSPECT="$(find src vm data/recurated_v2 -maxdepth 2 \
            \( -name '.env' -o -name '*credential*' -o -name '*secret*' \
               -o -name '*token*' -o -name 'service-account*.json' \
               -o -name '*-key.json' \) 2>/dev/null || true)"
if [[ -n "${SUSPECT}" ]]; then
    echo "REFUSING TO UPLOAD - these look like credentials:"
    echo "${SUSPECT}"
    exit 1
fi
echo "no credential-shaped files found in src/, vm/ or the dataset directory"

echo
echo "=============================================================="
echo " 1. Datasets: ${DATASETS}"
echo "=============================================================="
for TAG in ${DATASETS}; do
    for f in "data/cv_splits_${TAG}.json" \
             "data/features_${TAG}.npz" \
             "data/graphs_${TAG}.pkl" \
             "data/smiles_${TAG}.csv" \
             "data/recurated_v2/HLM_${TAG}.csv"; do
        [[ -f "${f}" ]] || { echo "MISSING: ${f}"; exit 1; }
        echo "  $(du -h "${f}" | cut -f1)	${f}"
        gcloud storage cp "${f}" "${BUCKET}/input/data/" --quiet
    done
done

echo
echo "=============================================================="
echo " 2. ChemBERTa weights, CPU baseline, code"
echo "=============================================================="
# safetensors, already converted locally by src/prepare_chemberta.py
gcloud storage cp -r data/chemberta "${BUCKET}/input/data/" --quiet
# the local CPU timings, so the VM report can state the L4 speed-up
for TAG in ${DATASETS}; do
    [[ -f "results/step4_local_timing_${TAG}.csv" ]] && \
        gcloud storage cp "results/step4_local_timing_${TAG}.csv" \
                          "${BUCKET}/input/data/" --quiet
done
gcloud storage cp -r src "${BUCKET}/input/" --quiet
gcloud storage cp -r vm  "${BUCKET}/input/" --quiet

echo
echo "=============================================================="
echo " 3. Verify"
echo "=============================================================="
gcloud storage ls -r "${BUCKET}/input/**" | sed 's|gs://peihua-exp-2026-data/||'
echo
echo "Upload complete. Next: create the VM with the exact command in"
echo "google VM/CLAUDE.md section 5 - do not alter --max-run-duration."
