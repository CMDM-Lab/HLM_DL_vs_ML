#!/usr/bin/env bash
# SEED-ROBUSTNESS RUN: does the external ranking inversion survive re-initialisation?
#
# Peer review's sharpest point: ChemBERTa moves from last in domain to first out
# of domain, and that refit was done once, with one seed. The bootstrap CIs we
# already report resample the 894 external COMPOUNDS; they say nothing about the
# variance of the fitted WEIGHTS. This run supplies the missing term.
#
# Design
#   seeds        20261027 (the published one, as a reproduction control) plus
#                20261028..20261031
#   split seed   FIXED at 20261027 for every run, so the early-stopping
#                partition is identical to the published refit and the only
#                thing varying is training stochasticity - which is exactly
#                what the reviewer asked about
#   families     all eight; the four classical ones cost 34 s per seed in total
#                and document that they are seed-invariant
#   -> 8 families x 5 seeds = 40 refits, ~188 s per seed, ~16 min of compute
#
# WHY ON THE VM AND NOT THE LAPTOP. At an identical seed the laptop reproduces
# SVR, RF and LGBM to four decimal places but shifts the torch-based MLP by
# 0.0138 Spearman, because the laptop runs torch 2.14.1 on CPU and the VM runs
# torch 2.9.1+cu129 on an L4. That device term is the same size as the seed
# term this run exists to measure, so the two would be confounded.
#
# Launched from the laptop by poll_and_run.sh:
#   RUN_SCRIPT=run_seeds.sh RUN_ID=seeds2-v2-strict \
#   TOTAL=40 UNIT=refits MAX_LEGS=3 bash vm/poll_and_run.sh

set -euo pipefail

BUCKET="gs://peihua-exp-2026-data"
_SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HLM_ROOT="${HLM_ROOT:-${_SELF}}"
# seeds-v2-strict is BURNED: that run used hard-coded defaults (see the
# note above). A new id keeps the evidence and forces a clean start.
RUN_ID="${RUN_ID:-seeds2-v2-strict}"
TAG="${TAG:-v2_strict}"
SPLIT_SEED="${SPLIT_SEED:-20261027}"
SEEDS="${SEEDS:-20261027,20261028,20261029,20261030,20261031}"
PARAMS="${PARAMS:-${HLM_ROOT}/results/full-v2-strict.csv}"
DEST="${BUCKET}/results/${RUN_ID}"
RESULTS="${HLM_ROOT}/results/${RUN_ID}.csv"
PREDS="${HLM_ROOT}/results/predictions_${RUN_ID}"

# One seed is never interrupted part-way, so the reserve must cover a whole
# seed (~188 s) plus the final push.
VM_CAP_S="${VM_CAP_S:-7200}"
RESERVE_S="${RESERVE_S:-600}"
UPTIME_S="$(awk '{print int($1)}' /proc/uptime 2>/dev/null || echo 0)"
DEADLINE_S=$(( VM_CAP_S - RESERVE_S ))

cd "${HLM_ROOT}"
mkdir -p results logs "${PREDS}"
PY="$(cat "${HLM_ROOT}/vm/python_path" 2>/dev/null || echo python3)"
"${PY}" -c "import torch" 2>/dev/null || { echo "FATAL: ${PY} lacks torch; run setup_vm.sh"; exit 1; }

echo "=============================================================="
echo " HLM seed-robustness run"
echo "=============================================================="
echo "run id      : ${RUN_ID}"
echo "model seeds : ${SEEDS}"
echo "split seed  : ${SPLIT_SEED}  (fixed, = the published refit)"
echo "VM uptime   : $((UPTIME_S/60)) min of the $((VM_CAP_S/60))-min hard limit"
nvidia-smi --query-gpu=name --format=csv,noheader

echo
# ---- the frozen configurations --------------------------------------------
# setup_vm.sh brings input/vm, input/src and input/data onto a fresh VM but NOT
# results/, so the main benchmark CSV that supplies every family's tuned
# configuration has to be fetched explicitly. The first attempt at this run
# omitted the fetch; 13_external_validation.py fell back to hard-coded DEFAULTS,
# printed a warning, and completed normally, so 40 refits described models that
# are not in the paper. SVR gave 0.3433 instead of the published 0.3387.
# Hence both the download and --require-params below: the fallback must be fatal.
echo "--- pulling the tuned configurations for --params ---"
if ! gcloud storage cp "${BUCKET}/results/full-v2-strict/full-v2-strict.csv" "${PARAMS}" --quiet; then
    echo "FATAL: could not fetch the main benchmark CSV for --params."
    echo "       Without it every family would run hard-coded defaults."
    exit 1
fi
PARAM_ROWS="$(( $(wc -l < "${PARAMS}") - 1 ))"
echo "params: ${PARAM_ROWS} benchmark rows from $(basename "${PARAMS}")"
if [ "${PARAM_ROWS}" -lt 400 ]; then
    echo "FATAL: expected 400 benchmark rows, found ${PARAM_ROWS}."
    exit 1
fi

echo
echo "--- pulling prior results from the bucket ---"
if gcloud storage cp "${DEST}/${RUN_ID}.csv" "${RESULTS}" --quiet 2>/dev/null; then
    echo "resuming from $(( $(wc -l < "${RESULTS}") - 1 )) completed refits"
else
    echo "no prior results - this is leg 1"
fi
gcloud storage cp -r "${DEST}/predictions/*" "${PREDS}/" --quiet 2>/dev/null || true

push () {
    if [ -s "${RESULTS}" ]; then
        gcloud storage cp "${RESULTS}" "${DEST}/" --quiet 2>/dev/null || true
    fi
    gcloud storage cp -r "${PREDS}" "${DEST}/predictions/" --quiet 2>/dev/null || true
    gcloud storage cp "logs/run_${RUN_ID}.log" "${DEST}/logs/" --quiet 2>/dev/null || true
}
trap push EXIT

DONE=""
if [ -s "${RESULTS}" ]; then
    DONE="$("${PY}" "${HLM_ROOT}/vm/seeds_done.py" "${RESULTS}" || true)"
fi
echo "already complete: ${DONE:-none}"
echo

IFS=',' read -ra SEED_LIST <<< "${SEEDS}"
for SEED in "${SEED_LIST[@]}"; do
    case ",${DONE}," in
        *",${SEED},"*) echo "--- seed ${SEED}: already done, skipping"; continue ;;
    esac
    # VM uptime now = uptime at script start + seconds this shell has run.
    # Re-reading /proc/uptime would abort under `set -e` on any host that
    # lacks it, and a fallback of 0 would silently disable the deadline.
    NOW=$(( UPTIME_S + SECONDS ))
    if [ "${NOW}" -ge "${DEADLINE_S}" ]; then
        echo "--- stopping: VM up ${NOW}s, deadline ${DEADLINE_S}s. Start another leg."
        break
    fi
    echo "--- seed ${SEED}  (VM up $((NOW/60)) min) ---"
    SEEDOUT="${HLM_ROOT}/results/_seed_${SEED}.csv"
    HLM_ROOT="${HLM_ROOT}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" \
    "${PY}" -u src/13_external_validation.py \
        --train-tag "${TAG}" --params "${PARAMS}" --require-params \
        --seed "${SEED}" --split-seed "${SPLIT_SEED}" \
        --preds-dir "${PREDS}/seed_${SEED}" --out "${SEEDOUT}" \
        2>&1 | tee -a "logs/run_${RUN_ID}.log"
    "${PY}" "${HLM_ROOT}/vm/seeds_accumulate.py" "${SEEDOUT}" "${RESULTS}"
    push
done

echo
echo "=============================================================="
N=$(( $(wc -l < "${RESULTS}") - 1 ))
if [ "${N}" -ge 40 ]; then
    echo " ALL 40 REFITS COMPLETE - results are in ${DEST}"
else
    echo " REMAINING: $(( 40 - N )) refits still to do"
fi
echo "=============================================================="
echo
echo "NOW, from your laptop (google VM/CLAUDE.md s6):"
echo "    gcloud compute instances delete trial-g2 --zone=\$ZONE --quiet"
echo "    gcloud compute instances list      # must print: Listed 0 items"
