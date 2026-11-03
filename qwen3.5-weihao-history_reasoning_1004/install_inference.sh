#!/usr/bin/env bash
# Fresh, isolated Linux Hopper environment; never pip-install into the caller's env.
set -euo pipefail
REPO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ "${1:-}" == --help ]]; then
    cat <<'EOF'
Usage: [PYTHON_BIN=python3.10] [CUDA_HOME=/usr/local/cuda] bash install_inference.sh
Linux x86_64/aarch64, Python 3.10-3.13, CUDA 12.3+ (12.9 recommended), C++ compiler.
Creates VENV_DIR (default .venv), pins runtime deps, compiles FA3 and causal-conv1d.
MAX_JOBS=4 by default; INSTALL_FA2=1 also installs the optional FA2 comparison backend.
Run on a build/compute host, then check_install.py --smoke on a Hopper GPU.
EOF
    exit 0
fi
[[ $# == 0 ]] || { echo "Unknown arguments; use --help" >&2; exit 2; }
PYTHON_BIN=${PYTHON_BIN:-python3}
"$PYTHON_BIN" - <<'PY'
import platform, sys
assert (3, 10) <= sys.version_info[:2] < (3, 14), 'Use Python 3.10-3.13 (validated: 3.10)'
assert platform.system() == 'Linux' and platform.machine() in ('x86_64', 'aarch64'), 'Linux x86_64/aarch64 required'
PY
command -v git >/dev/null
command -v "${CXX:-c++}" >/dev/null
if [[ -z "${CUDA_HOME:-}" ]]; then
    nvcc_path=$(command -v nvcc) || { echo 'Set CUDA_HOME to a CUDA development toolkit (nvcc required).' >&2; exit 1; }
    CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$nvcc_path")")")
fi
export CUDA_HOME
"$PYTHON_BIN" - "$CUDA_HOME/bin/nvcc" <<'PY'
import re, subprocess, sys
s = subprocess.check_output([sys.argv[1], '--version'], text=True)
m = re.search(r'release (\d+)\.(\d+)', s)
assert m and int(m[1]) == 12 and int(m[2]) >= 3, 'Pinned torch cu129 build requires CUDA 12.3+ in the 12.x family; prefer 12.9'
print(s.strip())
PY
VENV_DIR=${VENV_DIR:-$REPO_DIR/.venv}
if [[ -e "$VENV_DIR" && ! -f "$VENV_DIR/pyvenv.cfg" ]]; then
    echo "Refusing non-venv destination: $VENV_DIR" >&2; exit 1
fi
"$PYTHON_BIN" -m venv "$VENV_DIR"
VENV_DIR=$(cd -- "$VENV_DIR" && pwd)
PY="$VENV_DIR/bin/python"
export PATH="$VENV_DIR/bin:$CUDA_HOME/bin:$PATH"
export MAX_JOBS=${MAX_JOBS:-4} NVCC_THREADS=${NVCC_THREADS:-2}
export PIP_DISABLE_PIP_VERSION_CHECK=1
"$PY" -m pip install 'pip>=24' setuptools==78.1.0 wheel==0.47.0 packaging==26.3 psutil==7.2.2 ninja==1.13.0
"$PY" -m pip install --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu129}" torch==2.8.0 torchvision==0.23.0
"$PY" -m pip install -r "$REPO_DIR/requirements-inference.txt"
CAUSAL_CONV1D_FORCE_BUILD=TRUE "$PY" -m pip install --no-build-isolation --no-deps 'causal-conv1d==1.6.2.post1'

FA3_REV=e9cf2c1651d2303191eb40a739a3c135fda00999
CACHE_DIR=${BUILD_CACHE_DIR:-$REPO_DIR/.install-cache}
mkdir -p "$CACHE_DIR"
CACHE_DIR=$(cd -- "$CACHE_DIR" && pwd)
FA3_SOURCE="$CACHE_DIR/flash-attention-$FA3_REV"
if [[ ! -d "$FA3_SOURCE/.git" ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/Dao-AILab/flash-attention.git "$FA3_SOURCE"
    git -C "$FA3_SOURCE" checkout --detach "$FA3_REV"
fi
[[ "$(git -C "$FA3_SOURCE" rev-parse HEAD)" == "$FA3_REV" ]] || { echo 'FA3 source revision mismatch' >&2; exit 1; }
git -C "$FA3_SOURCE" diff --quiet HEAD -- hopper csrc
git -C "$FA3_SOURCE" submodule update --init --depth 1 csrc/cutlass
export FLASH_ATTENTION_FORCE_BUILD=TRUE
export FLASH_ATTENTION_HOME="$CACHE_DIR/toolchain"
# Match the tested BF16 SM90 inference build. Keep 96 (ViT d=72), 256, KV append,
# split, varlen and GQA. FP8 projection GEMMs do not require FP8 attention.
export FLASH_ATTENTION_DISABLE_BACKWARD=TRUE FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE
export FLASH_ATTENTION_DISABLE_LOCAL=TRUE FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE
export FLASH_ATTENTION_DISABLE_FP16=TRUE FLASH_ATTENTION_DISABLE_FP8=TRUE
export FLASH_ATTENTION_DISABLE_SM80=TRUE FLASH_ATTENTION_DISABLE_HDIM64=TRUE
export FLASH_ATTENTION_DISABLE_HDIM128=TRUE FLASH_ATTENTION_DISABLE_HDIM192=TRUE
export FLASH_ATTENTION_DISABLE_HDIMDIFF64=TRUE FLASH_ATTENTION_DISABLE_HDIMDIFF192=TRUE
export FLASH_ATTENTION_DISABLE_HDIM96=FALSE FLASH_ATTENTION_DISABLE_HDIM256=FALSE
export FLASH_ATTENTION_DISABLE_SPLIT=FALSE FLASH_ATTENTION_DISABLE_APPENDKV=FALSE
export FLASH_ATTENTION_DISABLE_PACKGQA=FALSE FLASH_ATTENTION_DISABLE_VARLEN=FALSE
"$PY" -m pip install --no-deps --no-build-isolation "$FA3_SOURCE/hopper"
if [[ "${INSTALL_FA2:-0}" == 1 ]]; then
    "$PY" -m pip install --no-deps --no-build-isolation flash-attn==2.8.3
fi
"$PY" -m pip check
"$PY" "$REPO_DIR/check_install.py" --imports-only
"$PY" -m pip freeze > "$VENV_DIR/inference-freeze.txt"
echo "Installed in $VENV_DIR; FA3 revision $FA3_REV"
echo "Next: $PY $REPO_DIR/check_install.py --smoke"
echo 'Then: MODEL_PATH=/path/to/checkpoint bash start.sh'
