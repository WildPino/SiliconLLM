#!/usr/bin/env bash
# Sparse Capacity, phase 6 (F6_LINUX.md): the Python environment of the Linux session, in a venv under $HOME. It installs
# nothing in the system and does not install gpu-unlock (that is a separate, manual step of F6_LINUX.md, after the
# page has been approved). Then it runs the measurement of this boot.
#   bash benchmarks/sparse_capacity/sc6_linux_setup.sh            # setup (once) + the measurement of this boot
#   bash benchmarks/sparse_capacity/sc6_linux_setup.sh --report   # after both boots
#   bash benchmarks/sparse_capacity/sc6_linux_setup.sh --fresh-times   # other options go on to sc6_linux.py
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1        # no __pycache__ on the common disk: the session writes only under results/.../linux
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="${SC6_VENV:-$HOME/.venvs/sc6}"
TORCH_VER="2.10.0"; TORCH_INDEX="https://download.pytorch.org/whl/cu128"
MAMBA_WHL="https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1%2Bcu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
CONV_WHL="https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"

need() { command -v "$1" >/dev/null 2>&1 || { echo "MISSING: $1 ($2)"; exit 2; }; }
need nvidia-smi "the NVIDIA proprietary driver of the distribution"
need gcc "the host AdamW kernel (D512) and Triton's launcher are built with gcc"
nvidia-smi --query-gpu=name,driver_version --format=csv
touch "$REPO/results/sparse_capacity/.w" && rm "$REPO/results/sparse_capacity/.w" || { echo "the common disk is read-only (Windows fast startup or hibernation?)"; exit 2; }

if [ ! -x "$VENV/bin/python" ]; then
  if command -v python3.12 >/dev/null 2>&1; then python3.12 -m venv "$VENV"
  elif command -v uv >/dev/null 2>&1; then uv venv --python 3.12 "$VENV"
  else echo "MISSING: python3.12 (or uv, which installs it under \$HOME)"; exit 2; fi
  "$VENV/bin/python" -m pip install -q --upgrade pip
  "$VENV/bin/python" -m pip install -q "torch==$TORCH_VER" --index-url "$TORCH_INDEX"
  "$VENV/bin/python" -m pip install -q numpy einops packaging ninja transformers
  "$VENV/bin/python" -m pip install -q --no-deps "$MAMBA_WHL" "$CONV_WHL"
fi
"$VENV/bin/python" - <<'EOF'
import torch, triton, mamba_ssm
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", triton.__version__, "mamba_ssm", mamba_ssm.__version__,
      "gpu", torch.cuda.get_device_name(0))
EOF
cd "$REPO"
if [ "${1:-}" = "--report" ]; then exec "$VENV/bin/python" -u benchmarks/sparse_capacity/sc6_linux.py --report; fi
mkdir -p results/sparse_capacity/linux
"$VENV/bin/python" -u benchmarks/sparse_capacity/sc6_linux.py "$@" 2>&1 | tee -a "results/sparse_capacity/linux/run_$(date +%Y%m%d_%H%M).log"
