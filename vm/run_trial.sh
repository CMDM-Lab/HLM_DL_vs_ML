#!/usr/bin/env bash
# GCP trial run for the HLM ML-vs-DL benchmark.
#
# OBEYS "google VM/CLAUDE.md" section 4 and section 7:
#   - 5 folds, 1 hour maximum. Anything beyond that needs Cot's approval.
#   - results pushed to the bucket after EVERY fold, never only at the end
#   - the VM is deleted by hand straight afterwards (section 6)
#
# Run ON THE VM, inside tmux, after setup_vm.sh has passed:
#     tmux new -s hlm
#     bash vm/run_trial.sh
#
# WHAT IT MEASURES
#   Final-fit wall time per deep family on the L4, for the 5 folds of repeat 0
#   of the random split, on v2_strict. No hyperparameter search: the tuning
#   budget in the full run is bounded by the clock (120 s per family per fold),
#   so it costs the same on any hardware and there is nothing to learn by
#   spending trial minutes on it. The only unknown the L4 can change is the
#   final fit, so that is all the trial times.
#
# ORDERING
#   Fold-major, not family-major. If the hour runs out we want one measurement
#   for EVERY family rather than five folds of the cheapest one.

set -euo pipefail

BUCKET="gs://peihua-exp-2026-data"
# Resolve the repo root from this script's own location, so it works no matter
# which directory it is invoked from (tmux opens a new shell in $HOME).
_SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HLM_ROOT="${HLM_ROOT:-${_SELF}}"
RUN_ID="${RUN_ID:-$(date +%Y-%m-%d)-trial}"
TAG="${TAG:-v2_strict}"
FAMILIES="${FAMILIES:-MLP,GCN,DMPNN,ChemBERTa}"
N_FOLDS="${N_FOLDS:-5}"
TRIAL_CAP_S="${TRIAL_CAP_S:-3600}"   # CLAUDE.md section 4
RESERVE_S="${RESERVE_S:-420}"        # merge, upload to bucket, delete the VM
UPTIME_S="$(awk '{print int($1)}' /proc/uptime 2>/dev/null || echo 0)"
DEADLINE_S="${DEADLINE_S:-$(( TRIAL_CAP_S - UPTIME_S - RESERVE_S ))}"
if [ "${DEADLINE_S}" -le 0 ]; then
    echo "REFUSING TO START: the VM has been up ${UPTIME_S}s of the"
    echo "${TRIAL_CAP_S}s trial cap, leaving no safe compute window."
    echo "Push whatever exists to the bucket and delete the VM (CLAUDE.md s6)."
    exit 1
fi

# Per-fit cap. Bound to the remaining window so one slow ChemBERTa fit cannot
# outlive the trial cap on its own. A truncated fit is a WRONG timing, so the
# report flags it via hit_ceiling rather than passing it off as a measurement.
CEILING="${CEILING:-${DEADLINE_S}}"
DEST="${BUCKET}/results/${RUN_ID}"
# The VM knows its own zone; asking the metadata server beats hardcoding one,
# because L4 stockouts in us-central1 have forced several zone changes.
ZONE="${ZONE:-$(curl -s -H 'Metadata-Flavor: Google' \
    http://metadata.google.internal/computeMetadata/v1/instance/zone 2>/dev/null \
    | awk -F/ '{print $NF}')}"
ZONE="${ZONE:-us-central1-unknown}"

cd "${HLM_ROOT}"
mkdir -p results logs

# setup_vm.sh recorded which interpreter carries the image's torch
PY="$(cat "${HLM_ROOT}/vm/python_path" 2>/dev/null || echo python3)"
"${PY}" -c "import torch" 2>/dev/null || { echo "FATAL: ${PY} has no torch; re-run setup_vm.sh"; exit 1; }
echo "interpreter  : ${PY}"

echo "=============================================================="
echo " HLM trial run"
echo "=============================================================="
echo "run id      : ${RUN_ID}"
echo "dataset     : ${TAG}"
echo "families    : ${FAMILIES}   (deep only; classical is CPU-bound)"
echo "folds       : ${N_FOLDS}, random regime, repeat 0"
echo "VM uptime   : $((UPTIME_S/60)) min of the $((TRIAL_CAP_S/60))-min trial cap"
echo "deadline    : ${DEADLINE_S} s of compute from now, then stop and report"
echo "destination : ${DEST}"
echo "started     : $(date '+%Y-%m-%dT%H:%M:%S%z')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# GPU telemetry for the whole run; the report format in section 8 needs it
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw \
           --format=csv -l 5 > "logs/gpu_${RUN_ID}.log" &
GPU_LOGGER=$!
trap 'kill ${GPU_LOGGER} 2>/dev/null || true' EXIT

START=$(date +%s)
LAST_FOLD_S=0
FOLDS_DONE=0

push () {   # push everything we have so far; never wait for the end
    gcloud storage cp results/trial_"${RUN_ID}"_fold*.csv "${DEST}/folds/" --quiet 2>/dev/null || true
    gcloud storage cp "logs/run_${RUN_ID}.log"  "${DEST}/logs/" --quiet 2>/dev/null || true
    gcloud storage cp "logs/gpu_${RUN_ID}.log"  "${DEST}/logs/" --quiet 2>/dev/null || true
}

for ((f=0; f<N_FOLDS; f++)); do
    ELAPSED=$(( $(date +%s) - START ))

    # Fold 0 always runs: without it we have no measurement at all. From fold 1
    # on, only start a fold we have time to FINISH, estimated from the last one.
    if (( f > 0 )) && (( ELAPSED + LAST_FOLD_S > DEADLINE_S )); then
        echo
        echo "STOP: ${ELAPSED}s elapsed, last fold took ${LAST_FOLD_S}s;"
        echo "      starting fold ${f} would risk the 1-hour trial limit."
        echo "      Extrapolating from the ${FOLDS_DONE} completed fold(s)," \
             "as CLAUDE.md section 4 requires."
        break
    fi

    echo
    echo "---------------------------------------------------------------"
    echo " fold ${f}   (elapsed $((ELAPSED/60)) min of $((DEADLINE_S/60)))"
    echo "---------------------------------------------------------------"
    T0=$(date +%s)

    HLM_ROOT="${HLM_ROOT}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" \
    "${PY}" src/07_local_timing_trial.py \
        --tag "${TAG}" --families "${FAMILIES}" \
        --fold-start "${f}" --folds 1 \
        --ceiling "${CEILING}" \
        --out "results/trial_${RUN_ID}_fold${f}.csv" \
        2>&1 | tee -a "logs/run_${RUN_ID}.log"

    LAST_FOLD_S=$(( $(date +%s) - T0 ))
    FOLDS_DONE=$((FOLDS_DONE+1))
    echo "fold ${f} finished in ${LAST_FOLD_S}s"

    push
    echo "fold ${f} pushed to ${DEST}"
done

echo
echo "=============================================================="
echo " merge and report"
echo "=============================================================="
"${PY}" - <<PY
import glob, pandas as pd
fs = sorted(glob.glob("results/trial_${RUN_ID}_fold*.csv"))
fs = [f for f in fs if not f.endswith("_summary.csv")]
d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
d.to_csv("results/trial_${RUN_ID}.csv", index=False)
print(f"merged {len(fs)} fold file(s), {len(d)} rows -> results/trial_${RUN_ID}.csv")
PY

"${PY}" src/09_trial_report.py \
    --results "results/trial_${RUN_ID}.csv" \
    --gpu-log "logs/gpu_${RUN_ID}.log" \
    --started "${START}" \
    --cpu-baseline "data/step4_local_timing_${TAG}.csv" \
    --run-id "${RUN_ID}" --zone "${ZONE}" \
    2>&1 | tee "results/report_${RUN_ID}.txt"

gcloud storage cp "results/trial_${RUN_ID}.csv"   "${DEST}/" --quiet
gcloud storage cp "results/report_${RUN_ID}.txt"  "${DEST}/" --quiet
push

echo
echo "=============================================================="
echo " done - $((($(date +%s)-START)/60)) min of compute"
echo "=============================================================="
echo "Results: ${DEST}"
echo
echo "NEXT, from your laptop, straight away (CLAUDE.md section 6):"
echo "    gcloud compute instances delete trial-g2 --zone=${ZONE:-us-central1-c} --quiet"
echo "    gcloud compute instances list      # must print: Listed 0 items"
