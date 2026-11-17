#!/usr/bin/env bash
# Stub test for vm/run_seeds.sh.
#
# The first attempt at the seed run silently used hard-coded defaults because
# the --params download was missing and nothing checked. bash -n would not have
# caught it: the path existed, it just did the wrong thing. This exercises the
# two branches that matter with a fake gcloud and a fake python, on a laptop.
#
#   bash vm/test_run_seeds.sh

set -uo pipefail
# mktemp -d is refused in some sandboxes; a fixed path under /tmp is enough
T="/tmp/hlm_seedtest_$$"
rm -rf "${T}"; mkdir -p "${T}" || { echo "cannot create ${T}"; exit 1; }
trap 'rm -rf "${T}"' EXIT
PASS=0; FAIL=0
ok   () { echo "  PASS  $1"; PASS=$((PASS+1)); }
bad  () { echo "  FAIL  $1"; FAIL=$((FAIL+1)); }

mkdir -p "${T}/root/vm" "${T}/root/src" "${T}/root/results" "${T}/bin"
cp "$(dirname "${BASH_SOURCE[0]}")/run_seeds.sh" "${T}/root/vm/"
cp "$(dirname "${BASH_SOURCE[0]}")/seeds_done.py" "${T}/root/vm/" 2>/dev/null || true
cp "$(dirname "${BASH_SOURCE[0]}")/seeds_accumulate.py" "${T}/root/vm/" 2>/dev/null || true
echo "python3" > "${T}/root/vm/python_path"

# fake nvidia-smi, torch, and the refit script
cat > "${T}/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
echo "FAKE L4"
EOF
cat > "${T}/root/src/13_external_validation.py" <<'EOF'
import sys, pathlib, csv
a = sys.argv
out = a[a.index("--out") + 1]
seed = a[a.index("--seed") + 1]
assert "--require-params" in a, "run_seeds.sh must pass --require-params"
pi = a.index("--params") + 1
assert pathlib.Path(a[pi]).exists(), f"params file missing: {a[pi]}"
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["family", "model_seed", "spearman_all"])
    for fam in ("SVR", "kNN"):
        w.writerow([fam, seed, 0.3])
print("fake refit ok")
EOF
chmod +x "${T}/bin/nvidia-smi"
export PATH="${T}/bin:${PATH}"

run_with_gcloud () {   # $1 = body of the fake gcloud
    cat > "${T}/bin/gcloud" <<EOF
#!/usr/bin/env bash
$1
EOF
    chmod +x "${T}/bin/gcloud"
    ( cd "${T}/root" && HLM_ROOT="${T}/root" SEEDS="111,222" \
      bash vm/run_seeds.sh > "${T}/out.log" 2>&1 )
    echo $?
}

echo "test 1: params download fails -> must abort, must not run any refit"
RC=$(run_with_gcloud 'if [ "$1 $2" = "storage cp" ]; then exit 1; fi; exit 0')
if [ "${RC}" -ne 0 ] && grep -q "FATAL: could not fetch" "${T}/out.log"; then
    ok "aborts when the tuned configurations cannot be fetched"
else
    bad "did NOT abort (rc=${RC})"; sed -n '1,25p' "${T}/out.log"
fi

echo "test 2: params file too short -> must abort"
RC=$(run_with_gcloud 'if [ "$1 $2" = "storage cp" ]; then
  case "$3" in *full-v2-strict.csv) printf "a\nb\n" > "$4";; *) exit 1;; esac
fi; exit 0')
if [ "${RC}" -ne 0 ] && grep -q "expected 400 benchmark rows" "${T}/out.log"; then
    ok "aborts when the benchmark CSV is truncated"
else
    bad "did NOT abort on a short params file (rc=${RC})"; sed -n '1,25p' "${T}/out.log"
fi

echo "test 3: healthy params -> refits run and accumulate"
RC=$(run_with_gcloud 'if [ "$1 $2" = "storage cp" ]; then
  case "$3" in
    *full-v2-strict.csv) { echo h; for i in $(seq 400); do echo r; done; } > "$4";;
    *) exit 1;;
  esac
fi; exit 0')
N=$(( $(wc -l < "${T}/root/results/seeds2-v2-strict.csv" 2>/dev/null || echo 1) - 1 ))
if [ "${RC}" -eq 0 ] && [ "${N}" -eq 4 ]; then
    ok "two seeds x two families accumulated into one results file"
else
    bad "expected 4 rows, got ${N} (rc=${RC})"; sed -n '1,40p' "${T}/out.log"
fi

echo "test 4: resume skips a seed already present"
( cd "${T}/root" && HLM_ROOT="${T}/root" SEEDS="111,222" bash vm/run_seeds.sh > "${T}/out2.log" 2>&1 )
if grep -q "seed 111: already done, skipping" "${T}/out2.log"; then
    ok "resume skips completed seeds"
else
    bad "resume did not skip"; sed -n '1,30p' "${T}/out2.log"
fi

echo
echo "passed ${PASS}, failed ${FAIL}"
[ "${FAIL}" -eq 0 ]
