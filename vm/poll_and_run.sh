#!/usr/bin/env bash
# Poll us-central1 for L4 capacity and, when it appears, run relay legs
# unattended until the benchmark is complete.
#
#   bash vm/poll_and_run.sh                 # keep going until the run finishes
#   MAX_LEGS=1 bash vm/poll_and_run.sh      # just one leg, then stop
#   POLL_MIN=15 MAX_HOURS=48 bash vm/poll_and_run.sh
#
# THIS CREATES BILLABLE RESOURCES WITHOUT ASKING. Each leg is one
# g2-standard-8 at about US$0.85/h for at most 2 hours. The full run needs
# ~9 legs, projected US$14.30 in total. Read docs/11_full_run_relay.md first.
#
# Safeguards, in the order they matter:
#   * refuses to start if any instance already exists (GPU quota is 1)
#   * an EXIT trap deletes the VM on every path, including Ctrl-C and errors
#   * MAX_HOURS caps the whole campaign; MAX_LEGS caps the number of VMs
#   * only ZONE_RESOURCE_POOL_EXHAUSTED is retried. Quota errors, permission
#     errors and anything unrecognised stop the script and ask you to report to
#     Cot, because google VM/CLAUDE.md s5 forbids working around those.
#   * the work runs in tmux on the VM, so a dropped SSH does not kill it

set -uo pipefail

PROJECT="peihua-exp-2026"
BUCKET="gs://peihua-exp-2026-data"
INSTANCE="${INSTANCE:-trial-g2}"
ZONES="${ZONES:-us-central1-b us-central1-c us-central1-a}"
RUN_ID="${RUN_ID:-full-v2-strict}"
POLL_MIN="${POLL_MIN:-10}"
# floor the interval: a zero or tiny value would hammer the API in a tight loop
(( POLL_MIN < 2 )) && POLL_MIN=2
MAX_HOURS="${MAX_HOURS:-72}"
MAX_LEGS="${MAX_LEGS:-12}"
LOG="${LOG:-logs/poll_and_run.log}"

# What to run on the VM, and how to tell when there is nothing left to do.
# The defaults reproduce the main benchmark exactly: run_full.sh until the
# results CSV reaches 400 rows. Leg 10 is a different job with a different
# finish line, so both are knobs rather than literals:
#
#   RUN_SCRIPT=run_leg10.sh DONE_OBJ=results/full-v2-strict/leg10_DONE \
#   MAX_LEGS=1 bash vm/poll_and_run.sh
#
# DONE_OBJ, when set, switches the progress test from "count rows" to "does
# this object exist yet" - the right test for a leg whose output is two files
# rather than an accumulating table.
RUN_SCRIPT="${RUN_SCRIPT:-run_full.sh}"
TOTAL="${TOTAL:-400}"
DONE_OBJ="${DONE_OBJ:-}"
UNIT="${UNIT:-combinations}"

mkdir -p logs
say () { printf '%s  %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "${LOG}"; }

# Interruptible sleep. A plain `sleep N` in the foreground makes bash defer trap
# handlers until it returns, so a SIGINT/SIGTERM arriving during a 60 s poll
# would leave a BILLING VM alive for up to a minute - and a second, harder kill
# in that window leaks it entirely. Backgrounding the sleep and `wait`-ing lets
# the trap run at once.
napp () { sleep "$1" & wait $! 2>/dev/null; }

CURRENT_ZONE=""
cleanup () {
    if [[ -n "${CURRENT_ZONE}" ]]; then
        say "cleanup: deleting ${INSTANCE} in ${CURRENT_ZONE}"
        gcloud compute instances delete "${INSTANCE}" --zone="${CURRENT_ZONE}" --quiet \
            >>"${LOG}" 2>&1 || true
        CURRENT_ZONE=""
    fi
}
on_signal () { say "signal received - shutting down"; cleanup; exit 130; }
trap cleanup EXIT
trap on_signal INT TERM

# ---- credentials must be valid NOW, not just configured ---------------------
# A user credential expires and needs reauth, which cannot be prompted for in a
# non-interactive run. On 2026-10-28 a campaign died mid-leg for this reason, so
# it is checked before anything bills.
if ! gcloud auth print-access-token >/dev/null 2>&1; then
    say "REFUSING TO START: no usable credentials. Run 'gcloud auth login' first."
    trap - EXIT; exit 1
fi
say "credentials OK ($(gcloud config get-value account 2>/dev/null))"

# ---- refuse to start if something is already running -------------------------
EXISTING="$(gcloud compute instances list --project="${PROJECT}" --format='value(name)' 2>/dev/null || true)"
if [[ -n "${EXISTING}" ]]; then
    say "REFUSING TO START: an instance already exists: ${EXISTING}"
    say "GPU quota is 1. Delete it first, then re-run."
    trap - EXIT; exit 1
fi

remaining () {   # how many units of work are still to do; -1 means "cannot tell"
    # A sentinel object is a yes/no finish line, used by legs whose output is a
    # fixed set of files rather than an accumulating table. `storage ls` on a
    # missing object exits non-zero, which is the whole test - but a network or
    # auth failure also exits non-zero, so the two are told apart the same way
    # the describe check does it, otherwise a dead token would read as "done".
    if [[ -n "${DONE_OBJ}" ]]; then
        LS_OUT="$(gcloud storage ls "${BUCKET}/${DONE_OBJ}" 2>&1)"
        if [[ $? -eq 0 ]]; then echo 0; return; fi
        if grep -qiE "matched no object|not found|does not exist" <<<"${LS_OUT}"; then
            echo 1; return
        fi
        echo -1; return
    fi
    # STDLIB ONLY. An earlier version imported pandas, which the system python3
    # on macOS does not have, so this silently returned 400 for ever: the
    # "all complete" test never fired and the ssh-failure cross-check could
    # never see progress. The csv module is also the right reader here, because
    # the best_params column holds JSON full of commas.
    local OBJ="${BUCKET}/results/${RUN_ID}/${RUN_ID}.csv"
    if gcloud storage cp "${OBJ}" /tmp/_prog.csv --quiet 2>/dev/null; then
        python3 -c "
import csv, sys
try:
    with open('/tmp/_prog.csv', newline='') as fh:
        print(max(0, ${TOTAL} - sum(1 for _ in csv.DictReader(fh))))
except Exception:
    print(-1)"
        return
    fi
    # The copy failed, and there are two very different reasons why. On the
    # FIRST leg of a new RUN_ID the results file does not exist yet and the
    # right answer is "nothing done, TOTAL to go"; on an expired token or a
    # dropped network the right answer is "cannot tell". Returning -1 for both
    # is what stopped the 10x-budget campaign dead on its first poll, because
    # -1 aborts the run. Tell them apart the way the describe check does.
    local LS_OUT
    LS_OUT="$(gcloud storage ls "${OBJ}" 2>&1)"
    if [[ $? -ne 0 ]] \
       && grep -qiE "matched no object|not found|does not exist" <<<"${LS_OUT}"; then
        echo "${TOTAL}"; return          # fresh run; nothing has landed yet
    fi
    echo -1
}

START_EPOCH=$(date +%s)
LEG=0
say "campaign start | zones: ${ZONES} | poll every ${POLL_MIN} min | cap ${MAX_HOURS} h / ${MAX_LEGS} legs"
say "remaining ${UNIT}: $(remaining)/${TOTAL}"

while :; do
    ELAPSED_H=$(( ($(date +%s) - START_EPOCH) / 3600 ))
    (( ELAPSED_H >= MAX_HOURS )) && { say "MAX_HOURS reached; stopping"; break; }
    (( LEG >= MAX_LEGS ))        && { say "MAX_LEGS reached; stopping"; break; }

    REM="$(remaining)"
    if [[ "${REM}" -eq 0 ]]; then
        say "ALL ${TOTAL} ${UNIT} COMPLETE - nothing left to run"
        break
    fi
    if [[ "${REM}" -lt 0 ]]; then
        say "could not read progress from the bucket - check credentials and network"
        trap - EXIT; exit 1
    fi

    # ---- try each zone once -------------------------------------------------
    CREATED=""
    for Z in ${ZONES}; do
        say "trying ${Z} (${REM} combinations left)"
        if ERR="$(gcloud compute instances create "${INSTANCE}" \
                 --project="${PROJECT}" \
                 --zone="${Z}" --machine-type=g2-standard-8 \
                 --image-family=pytorch-2-9-cu129-ubuntu-2404-nvidia-580 \
                 --image-project=deeplearning-platform-release \
                 --maintenance-policy=TERMINATE --boot-disk-size=100GB \
                 --metadata=install-nvidia-driver=True \
                 --service-account=trial-vm@peihua-exp-2026.iam.gserviceaccount.com \
                 --scopes=cloud-platform \
                 --max-run-duration=2h --instance-termination-action=DELETE 2>&1)"; then
            CREATED="${Z}"; CURRENT_ZONE="${Z}"
            say "CREATED in ${Z}"
            break
        fi
        echo "${ERR}" >> "${LOG}"
        if grep -qi "ZONE_RESOURCE_POOL_EXHAUSTED\|resource_availability\|STOCKOUT" <<<"${ERR}"; then
            say "  ${Z}: out of stock"
        elif grep -qiE "quota|permission.?denied|forbidden" <<<"${ERR}"; then
            say "STOPPING: quota or permission error - report to Cot, do not work around it"
            say "${ERR}"
            trap - EXIT; exit 1
        else
            say "STOPPING: unrecognised error from instances create:"
            say "${ERR}"
            trap - EXIT; exit 1
        fi
    done

    if [[ -z "${CREATED}" ]]; then
        say "no capacity in any zone; sleeping ${POLL_MIN} min"
        napp $(( POLL_MIN * 60 ))
        continue
    fi

    LEG=$(( LEG + 1 ))
    say "=== leg ${LEG} starting in ${CREATED} ==="

    # ---- wait for SSH to come up -------------------------------------------
    for i in $(seq 1 20); do
        gcloud compute ssh "${INSTANCE}" --zone="${CREATED}" --quiet \
            --command="true" >>"${LOG}" 2>&1 && break
        napp 15
    done

    # ---- setup, then launch the leg detached in tmux ------------------------
    say "running setup_vm.sh"
    if ! gcloud compute ssh "${INSTANCE}" --zone="${CREATED}" --quiet --command="
        set -e
        gcloud storage cp ${BUCKET}/input/vm/setup_vm.sh ./setup_vm.sh
        bash setup_vm.sh
    " >>"${LOG}" 2>&1; then
        say "setup FAILED - see ${LOG}; deleting VM and stopping"
        cleanup; trap - EXIT; exit 1
    fi

    say "launching ${RUN_SCRIPT} in tmux"
    gcloud compute ssh "${INSTANCE}" --zone="${CREATED}" --quiet --command="
        tmux new-session -d -s hlm 'bash ~/hlm/vm/${RUN_SCRIPT} > ~/hlm/logs/leg.log 2>&1'
    " >>"${LOG}" 2>&1

    # ---- poll until the tmux session ends or the VM disappears --------------
    SSH_FAILS=0
    SSH_FAILS_MAX="${SSH_FAILS_MAX:-5}"      # ~5 min of consecutive ssh trouble
    LAST_ROWS="$(remaining)"                 # remaining counts DOWN as work lands
    while :; do
        napp 60
        # Same trap as the ssh check: a FAILED describe is not a DELETED VM.
        # On 2026-10-28 the auth token expired mid-campaign, describe returned
        # non-zero, this was read as "VM is gone", CURRENT_ZONE was cleared and
        # the VM was therefore NEVER DELETED - it billed until GCP's own 2 h
        # cap. Distinguish "gcloud says it does not exist" from "gcloud could
        # not answer".
        DESC="$(gcloud compute instances describe "${INSTANCE}" --zone="${CREATED}" \
                  --format='value(status)' 2>&1)"
        if [[ $? -ne 0 ]]; then
            if grep -qiE "not found|was not found|does not exist" <<<"${DESC}"; then
                say "VM is gone (hit --max-run-duration); results up to the last push are safe"
                CURRENT_ZONE=""
                break
            fi
            if grep -qiE "reauth|auth token|credentials|not logged in|invalid_grant" <<<"${DESC}"; then
                say "AUTH EXPIRED while the leg was running. The VM is NOT known to be gone,"
                say "so it is being deleted rather than abandoned. Run 'gcloud auth login'"
                say "and start this script again; the bucket keeps the progress."
                cleanup                     # delete explicitly; do not leak a billing VM
                trap - EXIT; exit 1
            fi
            say "describe failed but the VM may still exist; keeping it and retrying"
            say "  ${DESC}"
            continue
        fi
        # Three outcomes, not two. `if ! gcloud ssh ...` cannot tell "the tmux
        # session ended" from "ssh itself failed", and treating a transient ssh
        # failure as completion DELETES A VM THAT IS STILL WORKING. So the
        # remote side prints an explicit marker and anything else counts as an
        # ssh problem, tolerated for a while and then cross-checked against the
        # bucket, which is an ssh-independent liveness signal.
        STATE="$(gcloud compute ssh "${INSTANCE}" --zone="${CREATED}" --quiet \
                   --command="tmux has-session -t hlm 2>/dev/null && echo HLM_RUNNING || echo HLM_DONE" \
                   2>/dev/null | tr -d '\r')"
        case "${STATE}" in
            *HLM_RUNNING*)
                SSH_FAILS=0 ;;
            *HLM_DONE*)
                say "leg ${LEG} finished on the VM"
                break ;;
            *)
                SSH_FAILS=$(( SSH_FAILS + 1 ))
                say "ssh check failed (${SSH_FAILS}/${SSH_FAILS_MAX}); VM still present"
                if (( SSH_FAILS >= SSH_FAILS_MAX )); then
                    NOW_ROWS="$(remaining)"
                    if [[ "${NOW_ROWS}" -ge 0 && "${NOW_ROWS}" -lt "${LAST_ROWS}" ]]; then
                        say "  but the bucket is still gaining rows - work continues, waiting on"
                        LAST_ROWS="${NOW_ROWS}"
                        SSH_FAILS=0
                    else
                        say "  and no new rows since the last check - treating the leg as over"
                        break
                    fi
                fi ;;
        esac
    done

    # ---- tidy up and report -------------------------------------------------
    if [[ -n "${CURRENT_ZONE}" ]]; then
        gcloud compute ssh "${INSTANCE}" --zone="${CREATED}" --quiet \
            --command="tail -5 ~/hlm/logs/leg.log" 2>/dev/null | tee -a "${LOG}" || true
        cleanup
    fi
    R_AFTER="$(remaining)"
    if [[ "${R_AFTER}" -lt 0 ]]; then
        say "after leg ${LEG}: progress UNKNOWN (bucket read failed)"
    else
        say "after leg ${LEG}: ${R_AFTER}/${TOTAL} ${UNIT} still to do"
    fi
    napp 30
done

say "campaign over after ${LEG} leg(s); remaining $(remaining)/${TOTAL}"
gcloud compute instances list --project="${PROJECT}" | tee -a "${LOG}"
