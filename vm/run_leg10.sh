#!/usr/bin/env bash
# LEG 10 - the two experiments that need the main benchmark's hyperparameters.
#
#   1. learning curve on v2_permissive   (~0.86 h on an L4)
#   2. NCATS external validation         (~2 min)
#
# Both FREEZE their configuration from the finished main run, so this leg can
# only run after results/full-v2-strict/full-v2-strict.csv is complete at 400
# rows. Neither job tunes; that is deliberate and is why the leg is cheap.
#
# RUN ON THE VM, not on your laptop. The ~/hlm/... paths below are the VM's;
# on macOS they do not exist and the commands fail with
#     ERROR: Destination URL must name an existing directory
#     cat: /Users/.../hlm/vm/python_path: No such file or directory
#     zsh: permission denied:            <- $(cat ...) expanded to nothing
# poll_and_run.sh creates the VM, runs setup, launches this in tmux and
# deletes the VM afterwards:
#
#     RUN_SCRIPT=run_leg10.sh DONE_OBJ=results/full-v2-strict/leg10_DONE \
#     MAX_LEGS=1 bash vm/poll_and_run.sh
#
# Everything lands in the bucket; nothing is left only on the boot disk.

set -euo pipefail

BUCKET="gs://peihua-exp-2026-data"
_SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HLM_ROOT="${HLM_ROOT:-${_SELF}}"
RUN_ID="${RUN_ID:-full-v2-strict}"
DEST="${BUCKET}/results/${RUN_ID}"
PARAMS="${HLM_ROOT}/results/${RUN_ID}.csv"
LC_TAG="${LC_TAG:-v2_permissive}"
LC_FAMILIES="${LC_FAMILIES:-RF,LGBM,SVR,kNN,MLP,GCN,DMPNN,ChemBERTa}"
LC_FOLDS="${LC_FOLDS:-5}"
LC_OUT="${HLM_ROOT}/results/learning_curve_${LC_TAG}.csv"
EXT_OUT="${HLM_ROOT}/results/external_validation_ncats.csv"

cd "${HLM_ROOT}"
mkdir -p results logs

PY="$(cat "${HLM_ROOT}/vm/python_path" 2>/dev/null || echo python3)"
"${PY}" -c "import torch" 2>/dev/null || { echo "FATAL: ${PY} lacks torch; run setup_vm.sh"; exit 1; }

# ---- how much of the 2-hour VM is left? -------------------------------------
VM_CAP_S="${VM_CAP_S:-7200}"
RESERVE_S="${RESERVE_S:-480}"
UPTIME_S="$(awk '{print int($1)}' /proc/uptime 2>/dev/null || echo 0)"
LEFT_S=$(( VM_CAP_S - UPTIME_S - RESERVE_S ))
if [ "${LEFT_S}" -le 600 ]; then
    echo "REFUSING TO START: VM up ${UPTIME_S}s of ${VM_CAP_S}s; too little left."
    exit 1
fi

echo "=============================================================="
echo " HLM leg 10 - learning curve + NCATS external validation"
echo "=============================================================="
echo "interpreter : ${PY}"
echo "VM uptime   : $((UPTIME_S/60)) min of the $((VM_CAP_S/60))-min hard limit"
echo "time left   : $((LEFT_S/60)) min (the leg needs about 55)"
nvidia-smi --query-gpu=name --format=csv,noheader

# ---- the hyperparameters both jobs depend on --------------------------------
echo
echo "--- pulling the finished main run for --params ---"
gcloud storage cp "${DEST}/${RUN_ID}.csv" "${PARAMS}" --quiet
ROWS="$(( $(wc -l < "${PARAMS}") - 1 ))"
echo "main run has ${ROWS} rows"
if [ "${ROWS}" -lt 400 ]; then
    echo "REFUSING TO START: the main run is incomplete (${ROWS}/400)."
    echo "Both jobs freeze their configuration from it, so a partial file would"
    echo "quietly give some families a median-fold config drawn from a subset."
    exit 1
fi

push () {
    gcloud storage cp "${LC_OUT}"  "${DEST}/" --quiet 2>/dev/null || true
    gcloud storage cp "${EXT_OUT}" "${DEST}/" --quiet 2>/dev/null || true
    gcloud storage cp "${HLM_ROOT}"/results/ext_pred_*.npy "${DEST}/predictions_ext/" --quiet 2>/dev/null || true
    gcloud storage cp "logs/leg10.log" "${DEST}/logs/" --quiet 2>/dev/null || true
}
( while true; do sleep 300; push; done ) &
PUSHER=$!
trap 'kill ${PUSHER} 2>/dev/null || true; push' EXIT

# ---- 1. learning curve -------------------------------------------------------
echo
echo "--- 1/2  learning curve on ${LC_TAG} ---"
HLM_ROOT="${HLM_ROOT}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" \
"${PY}" src/11_learning_curve.py \
    --tag "${LC_TAG}" --families "${LC_FAMILIES}" --folds "${LC_FOLDS}" \
    --params "${PARAMS}" --out "${LC_OUT}" \
    2>&1 | tee -a "logs/leg10.log"
push

# ---- 2. NCATS external validation -------------------------------------------
echo
echo "--- 2/2  NCATS external validation ---"
HLM_ROOT="${HLM_ROOT}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" \
"${PY}" src/13_external_validation.py \
    --train-tag v2_strict --ext-tag ncats \
    --params "${PARAMS}" --out "${EXT_OUT}" \
    2>&1 | tee -a "logs/leg10.log"

kill ${PUSHER} 2>/dev/null || true
push

# ---- sentinel: written only when BOTH outputs exist --------------------------
if [ -s "${LC_OUT}" ] && [ -s "${EXT_OUT}" ]; then
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "${HLM_ROOT}/results/leg10_DONE"
    gcloud storage cp "${HLM_ROOT}/results/leg10_DONE" "${DEST}/" --quiet
    echo
    echo "LEG 10 COMPLETE - both outputs are in ${DEST}/"
else
    echo
    echo "LEG 10 INCOMPLETE - sentinel not written; inspect logs/leg10.log"
    exit 1
fi
