#!/usr/bin/env bash
# ONE LEG of the full HLM benchmark relay.
#
# Cot approved the full experiment on 2026-10-26 after the trial report. The run
# needs ~14.3 h but a VM is deleted WITH ITS BOOT DISK at --max-run-duration=2h
# (google VM/CLAUDE.md s5, which must not be extended), so the work is split
# across several 2-hour legs.
#
# THE BUCKET IS THE STATE. Every leg pulls the results CSV written by previous
# legs, runs with --resume so it skips completed combinations, and pushes after
# every few minutes. Nothing lives only on a boot disk.
#
# Run ON THE VM, inside tmux, after setup_vm.sh has passed:
#     tmux new -s hlm
#     bash ~/hlm/vm/run_full.sh
#
# When it prints "ALL COMBINATIONS COMPLETE" the experiment is finished and no
# further VM is needed. Otherwise delete this VM and start the next leg.

set -euo pipefail

BUCKET="gs://peihua-exp-2026-data"
_SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HLM_ROOT="${HLM_ROOT:-${_SELF}}"
RUN_ID="${RUN_ID:-full-v2-strict}"        # SAME id for every leg - it is one run
TAG="${TAG:-v2_strict}"
BUDGET="${BUDGET:-120}"
REGIMES="${REGIMES:-random,scaffold}"
REPEATS="${REPEATS:-5}"
FOLDS="${FOLDS:-5}"
DEST="${BUCKET}/results/${RUN_ID}"
RESULTS="${HLM_ROOT}/results/${RUN_ID}.csv"
BUDGET_MARKS="${BUDGET_MARKS:-}"                  # empty = no budget curve
CURVE="${HLM_ROOT}/results/curve_${RUN_ID}.csv"
PREDS="${HLM_ROOT}/results/predictions_${RUN_ID}"

# ---- how long may this leg compute? -----------------------------------------
# Counted from VM CREATION, not from script start: the 2-hour deletion is
# absolute, and setup has already consumed part of it.
VM_CAP_S="${VM_CAP_S:-7200}"              # --max-run-duration=2h
RESERVE_S="${RESERVE_S:-480}"             # final push + manual delete + margin
UPTIME_S="$(awk '{print int($1)}' /proc/uptime 2>/dev/null || echo 0)"
MAX_WALL_S="${MAX_WALL_S:-$(( VM_CAP_S - UPTIME_S - RESERVE_S ))}"
if [ "${MAX_WALL_S}" -le 300 ]; then
    echo "REFUSING TO START: VM up ${UPTIME_S}s of ${VM_CAP_S}s; too little left."
    echo "Delete this VM and start a fresh leg."
    exit 1
fi

cd "${HLM_ROOT}"
mkdir -p results logs "${PREDS}"

PY="$(cat "${HLM_ROOT}/vm/python_path" 2>/dev/null || echo python3)"
"${PY}" -c "import torch" 2>/dev/null || { echo "FATAL: ${PY} lacks torch; run setup_vm.sh"; exit 1; }

echo "=============================================================="
echo " HLM full benchmark - one relay leg"
echo "=============================================================="
echo "run id      : ${RUN_ID}   (identical across legs, by design)"
echo "dataset     : ${TAG}"
echo "grid        : ${REGIMES} x ${REPEATS} repeats x ${FOLDS} folds x 8 families"
echo "budget      : ${BUDGET}s tuning per family per fold"
echo "interpreter : ${PY}"
echo "VM uptime   : $((UPTIME_S/60)) min of the $((VM_CAP_S/60))-min hard limit"
echo "this leg    : $((MAX_WALL_S/60)) min of compute, then a clean stop"
nvidia-smi --query-gpu=name --format=csv,noheader

# ---- pull the state written by previous legs --------------------------------
echo
echo "--- pulling prior results from the bucket ---"
gcloud storage cp "${DEST}/curve_${RUN_ID}.csv" "${CURVE}" --quiet 2>/dev/null || true
if gcloud storage cp "${DEST}/${RUN_ID}.csv" "${RESULTS}" --quiet 2>/dev/null; then
    echo "resuming from $(( $(wc -l < "${RESULTS}") - 1 )) completed combinations"
else
    echo "no prior results - this is leg 1"
fi
gcloud storage cp -r "${DEST}/predictions/*" "${PREDS}/" --quiet 2>/dev/null || true

# ---- telemetry + periodic push ----------------------------------------------
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw \
           --format=csv -l 10 > "logs/gpu_${RUN_ID}.log" &
GPU_LOGGER=$!
push () {
    gcloud storage cp "${RESULTS}" "${DEST}/" --quiet 2>/dev/null || true
    [ -s "${CURVE}" ] && gcloud storage cp "${CURVE}" "${DEST}/" --quiet 2>/dev/null || true
    gcloud storage cp -r "${PREDS}"/*.npy "${DEST}/predictions/" --quiet 2>/dev/null || true
    gcloud storage cp "logs/run_${RUN_ID}.log" "${DEST}/logs/" --quiet 2>/dev/null || true
    gcloud storage cp "logs/gpu_${RUN_ID}.log" "${DEST}/logs/" --quiet 2>/dev/null || true
}
( while true; do sleep 300; push; done ) &
PUSHER=$!
trap 'kill ${GPU_LOGGER} ${PUSHER} 2>/dev/null || true; push' EXIT

# ---- the work ----------------------------------------------------------------
echo
# -u is load-bearing, not cosmetic. Python block-buffers stdout at 8 KB when
# it is piped, and this run prints about one 130-byte line per combination, so
# a leg of four combinations emits ~520 bytes and the log stays EMPTY until the
# process exits. The 400-combination run filled the buffer often enough to hide
# this. Results were never at risk - the CSV is written directly - but there
# was no way to watch progress.
HLM_ROOT="${HLM_ROOT}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" \
"${PY}" -u src/08_benchmark.py \
    --tag "${TAG}" --budget "${BUDGET}" \
    --regimes "${REGIMES}" --repeats "${REPEATS}" --folds "${FOLDS}" \
    --resume --max-wall-seconds "${MAX_WALL_S}" \
    ${BUDGET_MARKS:+--budget-marks "${BUDGET_MARKS}" --curve-out "${CURVE}"} \
    --out "${RESULTS}" --preds-dir "${PREDS}" \
    2>&1 | tee -a "logs/run_${RUN_ID}.log"

kill ${GPU_LOGGER} ${PUSHER} 2>/dev/null || true
push

echo
echo "=============================================================="
echo " leg finished - results are in ${DEST}"
echo "=============================================================="
grep -E "^progress:|^REMAINING:|^ALL COMBINATIONS" "logs/run_${RUN_ID}.log" | tail -2
echo
echo "NOW, from your laptop (google VM/CLAUDE.md s6):"
echo "    gcloud compute instances delete trial-g2 --zone=\$ZONE --quiet"
echo "    gcloud compute instances list      # must print: Listed 0 items"
echo
echo "If the line above says REMAINING, create the next leg and run this again."
