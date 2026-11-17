#!/usr/bin/env bash
# Set up the HLM benchmark on a freshly created GCP Deep Learning VM.
# Run this ON THE VM, immediately after the first SSH. Takes about 4 minutes.
#
#   gcloud storage cp gs://peihua-exp-2026-data/input/vm/setup_vm.sh .
#   bash setup_vm.sh
#
# Assumes the VM was created with the exact command in google VM/CLAUDE.md
# section 5, so it already carries the trial-vm service account and needs no
# credentials of its own. Never create a service-account key (section 7).

set -euo pipefail

BUCKET="gs://peihua-exp-2026-data"
export HLM_ROOT="${HOME}/hlm"
TAG="${TAG:-v2_strict}"

echo "=============================================================="
echo " 1. Machine"
echo "=============================================================="
nvidia-smi || { echo "FATAL: no GPU visible. Delete the VM and report to Cot."; exit 1; }
python3 --version
echo "vCPU: $(nproc)   RAM: $(free -g | awk '/^Mem:/{print $2}') GB"

echo
echo "=============================================================="
echo " 2. Python packages"
echo "=============================================================="
# torch is deliberately absent from requirements-vm.txt: the image ships a
# CUDA-matched build and pip must not replace it (CLAUDE.md section 9).
mkdir -p "${HLM_ROOT}"/{data,results,logs}
gcloud storage cp -r "${BUCKET}/input/vm" "${HLM_ROOT}/" --quiet

# ---- find the interpreter that ALREADY has the image's CUDA-matched torch ----
# Ubuntu 24.04 marks the system python3 PEP 668 "externally managed", so a bare
# pip install fails. Never use --break-system-packages: that risks the very
# torch build CLAUDE.md section 9 says not to touch. Locate torch first.
PY=""
for cand in /opt/conda/bin/python3 /opt/conda/bin/python \
            /opt/deeplearning/bin/python3 /usr/bin/python3 python3; do
    command -v "${cand}" >/dev/null 2>&1 || continue
    if "${cand}" -c "import torch" >/dev/null 2>&1; then PY="${cand}"; break; fi
done
if [ -z "${PY}" ]; then
    echo "FATAL: no interpreter on this image has torch."
    echo "Run:  ls /opt/conda/bin/python* /opt/deeplearning 2>/dev/null; which -a python3"
    echo "and report to Cot before changing anything."
    exit 1
fi
echo "torch found in: ${PY}"
"${PY}" -c "import torch; print('  torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# Installable directly? A conda interpreter usually is; a PEP 668 system python
# is not, and then we build a venv that INHERITS torch from it.
if "${PY}" -m pip install --dry-run --quiet packaging >/dev/null 2>&1; then
    echo "installing directly into ${PY}"
else
    echo "PEP 668 environment; creating a venv that inherits torch"
    rm -rf "${HLM_ROOT}/venv"
    if ! "${PY}" -m venv --system-site-packages "${HLM_ROOT}/venv" 2>/dev/null; then
        # Ubuntu ships venv as a separate package and the DLVM image omits it,
        # so ensurepip is missing. Installing it is ordinary OS setup; it does
        # not touch torch, unlike pip --break-system-packages.
        PYVER="$("${PY}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
        echo "  ensurepip missing; installing python${PYVER}-venv"
        sudo apt-get update -qq
        sudo apt-get install -y -qq "python${PYVER}-venv"
        rm -rf "${HLM_ROOT}/venv"
        "${PY}" -m venv --system-site-packages "${HLM_ROOT}/venv"
    fi
    PY="${HLM_ROOT}/venv/bin/python"
    "${PY}" -c "import torch; print('  venv still sees torch', torch.__version__)"
fi

"${PY}" -m pip install --quiet --upgrade pip
"${PY}" -m pip install --quiet -r "${HLM_ROOT}/vm/requirements-vm.txt"
# ---- neutralise the image's broken torchaudio -------------------------------
# The DLVM ships a torchaudio whose _torchaudio.abi3.so is ABI-incompatible with
# its own torch ("undefined symbol: torch_library_impl"). transformers >=5
# imports torchaudio UNCONDITIONALLY from processing_utils -> audio_utils when
# is_torchaudio_available() is true, which it is (find_spec + metadata both
# succeed), so loading any model - including a text-only RoBERTa like ChemBERTa
# - dies on an OSError that no try/except in transformers catches.
# An empty stub earlier on sys.path satisfies the import without loading the .so;
# every real torchaudio call in audio_utils lives inside audio functions that
# ChemBERTa never reaches. We shadow rather than uninstall: the image's own
# packages must stay untouched (CLAUDE.md section 7).
if "${PY}" -c "import torchaudio" 2>/dev/null; then
    echo "image torchaudio imports cleanly; no shim needed"
else
    SITE="$("${PY}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    mkdir -p "${SITE}/torchaudio"
    cat > "${SITE}/torchaudio/__init__.py" <<'STUB'
# Empty stub shadowing the DLVM image's ABI-broken torchaudio. See setup_vm.sh.
__version__ = "0.0.0-stub"
STUB
    echo "torchaudio shimmed at ${SITE}/torchaudio"
    "${PY}" -c "import torchaudio; from transformers import AutoModelForSequenceClassification; print('  transformers loads models again')"
fi

echo "${PY}" > "${HLM_ROOT}/vm/python_path"
echo "interpreter recorded in ${HLM_ROOT}/vm/python_path"

"${PY}" - <<'PY'
import torch, rdkit, lightgbm, optuna, transformers, sklearn
print(f"torch {torch.__version__}  cuda_available={torch.cuda.is_available()}")
assert torch.cuda.is_available(), "torch cannot see the L4 - stop and report to Cot"
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"rdkit {rdkit.__version__}  lightgbm {lightgbm.__version__}  "
      f"optuna {optuna.__version__}  transformers {transformers.__version__}  "
      f"sklearn {sklearn.__version__}")
PY

echo
echo "=============================================================="
echo " 3. Inputs from the bucket"
echo "=============================================================="
gcloud storage cp -r "${BUCKET}/input/data/*" "${HLM_ROOT}/data/" --quiet
gcloud storage cp -r "${BUCKET}/input/src"    "${HLM_ROOT}/"     --quiet
ls -la "${HLM_ROOT}/data"
for f in "features_${TAG}.npz" "graphs_${TAG}.pkl" "smiles_${TAG}.csv" \
         "cv_splits_${TAG}.json" "chemberta"; do
    [[ -e "${HLM_ROOT}/data/${f}" ]] || { echo "FATAL: missing data/${f}"; exit 1; }
done
echo "all ${TAG} inputs present"

echo
echo "=============================================================="
echo " 4. Self-test A: data loads, splits are intact"
echo "=============================================================="
cd "${HLM_ROOT}"
HLM_ROOT="${HLM_ROOT}" "${PY}" - <<PY
import sys, json; sys.path.insert(0, "src")
import hlm_models as M
D = M.load_data("${TAG}")
S = json.load(open("data/cv_splits_${TAG}.json"))["splits"]
f0 = S["random_r0_f0"]
n = len(D.y)
print(f"n={n}  ecfp4={D.ecfp4.shape}  graphs={len(D.graphs)}  smiles={len(D.smiles)}")
print(f"fold0: train {len(f0['train'])}  valid {len(f0['valid'])}  test {len(f0['test'])}"
      f"  sum {len(f0['train'])+len(f0['valid'])+len(f0['test'])}")
assert len(f0['train'])+len(f0['valid'])+len(f0['test']) == n, "split does not cover the dataset"
assert not (set(f0['train']) & set(f0['test'])), "train/test overlap"
print("splits verified: full coverage, no leakage")
PY

echo
echo "=============================================================="
echo " 5. Self-test B: one cheap tuned fit, end to end"
echo "=============================================================="
# Exercises the Optuna path and the LightGBM early-stopping callback that the
# full run depends on. Twenty seconds, CPU only.
HLM_ROOT="${HLM_ROOT}" "${PY}" src/08_benchmark.py \
    --tag "${TAG}" --budget 20 --families LGBM \
    --regimes random --repeats 1 --folds 1 \
    --out "${HLM_ROOT}/results/selftest.csv"

echo
echo "=============================================================="
echo " 6. Self-test C: one GPU fit, to confirm the L4 is really used"
echo "=============================================================="
HLM_ROOT="${HLM_ROOT}" "${PY}" src/07_local_timing_trial.py \
    --tag "${TAG}" --families MLP --folds 1 --fold-start 0 \
    --out "${HLM_ROOT}/results/selftest_gpu.csv"

echo
echo "Setup complete. Environment is ready."
echo "Next:  tmux new -s hlm   then   bash vm/run_trial.sh"
