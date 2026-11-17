#!/usr/bin/env bash
# ROBUSTNESS RUN: does a 10x tuning budget change the ranking?
#
# The headline benchmark gave every family an identical 120 s hyperparameter
# search per fold, which bought k-NN 341 configurations and ChemBERTa 4.8. The
# obvious objection is that 120 s favours whichever family is cheapest to fit.
# This run repeats the comparison at 1,200 s to test that objection directly.
#
# Design, and why it is smaller than the main run:
#   budget    1,200 s per family per fold   (10x)
#   regimes   random only                   (the scaffold penalty was uniform
#                                            across families, so the scaffold
#                                            arm would not add information here)
#   folds     1 repeat x 5 folds            (enough to see a rank change; the
#                                            main run's 25 folds already fix the
#                                            fold-to-fold spread)
#   -> 8 families x 5 folds = 40 fits, ~14.5 GPU-hours, ~9 legs, ~US$15
#      (13.5 h for the search itself, +1.0 h for the budget-curve refits)
#
# RUN ON THE VM, not on your laptop. poll_and_run.sh launches it:
#
#   RUN_SCRIPT=run_budget10x.sh RUN_ID=budget10x-v2-strict \
#   TOTAL=40 UNIT=fits MAX_LEGS=9 bash vm/poll_and_run.sh
#
# This is a thin wrapper around run_full.sh, which is already parameterised;
# the wrapper exists because poll_and_run.sh starts the remote script through
# ssh without forwarding environment variables.

set -euo pipefail
_SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_ID="${RUN_ID:-budget10x-v2-strict}"
export TAG="${TAG:-v2_strict}"
export BUDGET="${BUDGET:-1200}"
export REGIMES="${REGIMES:-random}"
export REPEATS="${REPEATS:-1}"
export FOLDS="${FOLDS:-5}"

# Budget curve: score the best-so-far configuration at every 120 s, so the
# comparison with the main run is a response curve rather than two points.
# No model checkpoints are involved - the search already records when each
# trial finished, so only the refit at each mark costs anything (9 extra
# refits per combination, about +7% compute).
# ${VAR-default}, not ${VAR:-default}: BUDGET_MARKS= must be able to
# switch the curve off, and the colon form would treat empty as unset.
export BUDGET_MARKS="${BUDGET_MARKS-120,240,360,480,600,720,840,960,1080,1200}"

# CRITICAL, and the reason this wrapper is not just a set of flags.
#
# 08_benchmark.py checks the wall-clock limit BEFORE starting a combination and
# never interrupts one mid-fit, so a leg can overrun by as much as one whole
# combination. At the 120 s budget that overrun is ~130 s, comfortably inside
# run_full.sh's 480 s reserve. At 1,200 s it is ~1,230 s, which would blow
# straight through the reserve and let GCP delete the VM, and its boot disk,
# before the final push. The reserve therefore has to cover a full combination.
#
# With the budget curve a combination is 1,200 s of search plus NINE extra
# refits, so the worst case grows from ~1,227 s (ChemBERTa) to ~1,439 s.
#   1,439 s worst combination + push and margin
export RESERVE_S="${RESERVE_S:-2100}"

echo "=============================================================="
echo " HLM robustness run - 10x tuning budget"
echo "=============================================================="
echo "run id   : ${RUN_ID}"
echo "budget   : ${BUDGET}s per family per fold"
echo "grid     : ${REGIMES} x ${REPEATS} repeat(s) x ${FOLDS} folds x 8 families"
echo "marks    : ${BUDGET_MARKS:-none}"
echo "reserve  : ${RESERVE_S}s (must exceed one full combination)"
echo

exec bash "${_SELF}/run_full.sh"
