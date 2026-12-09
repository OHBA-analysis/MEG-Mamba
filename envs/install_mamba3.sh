#!/bin/bash
#
# Build the `mamba3` conda env. Run on a GPU node.
#
# Python 3.10 + CUDA 12.8 nvcc (conda), PyTorch 2.11.0+cu128, mamba_ssm at commit e9594ce
# (2.3.2.post1) and causal-conv1d 1.7.0, both compiled here. Every other package is pinned in
# mamba3_requirements.txt. Every pip call uses --no-deps, so nothing is resolved or upgraded.
# Works on Linux x86_64 and ARM (aarch64). Builds for A100 (sm_80), L4 (sm_89) and GH200 (sm_90).
#
# Optional overrides (set before running):
#   MAMBA3_ENV            name of the conda env to create (default mamba3)
#   TORCH_CUDA_ARCH_LIST  GPU architectures for the compiled extensions (default "8.0 8.9 9.0")
#   MAX_JOBS              parallel compile jobs (default 16; more can run out of memory)

set -eo pipefail
eval "$(conda shell.bash hook)"
HERE=$(cd "$(dirname "$0")" && pwd)
MAMBA3_ENV="${MAMBA3_ENV:-mamba3}"
MAMBA_SSM_COMMIT=e9594ce1c732d97440f0332fdc43170a2294dbfa
TORCH_INDEX=https://download.pytorch.org/whl/cu128
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0 8.9 9.0}"
export MAX_JOBS="${MAX_JOBS:-16}"
if conda env list | grep -qE "^$MAMBA3_ENV\s"; then echo "$MAMBA3_ENV already exists"; exit 1; fi

# Python and the CUDA 12.8 compiler (cuda-nvcc brings its own gcc and sets CC/CXX on activation)
PYTHON_SPEC="python=3.10.*=*_cpython"
conda create -y -n "$MAMBA3_ENV" "$PYTHON_SPEC" pip
conda activate "$MAMBA3_ENV"
conda install -y -c nvidia/label/cuda-12.8.0 "$PYTHON_SPEC" cuda-nvcc cuda-cudart-dev
python -c "import platform, ssl; assert platform.python_implementation() == 'CPython'; print('python', platform.python_version(), '|', ssl.OPENSSL_VERSION)"

# PyTorch and the pinned packages
pip install --no-deps torch==2.11.0+cu128 --index-url "$TORCH_INDEX"
pip install --no-deps -r "$HERE/mamba3_requirements.txt" --extra-index-url "$TORCH_INDEX"

# mamba_ssm and causal-conv1d, compiled against this torch and nvcc
MAMBA_FORCE_BUILD=TRUE pip install --no-deps --no-build-isolation --no-cache-dir \
    "git+https://github.com/state-spaces/mamba.git@$MAMBA_SSM_COMMIT"
CAUSAL_CONV1D_FORCE_BUILD=TRUE pip install --no-deps --no-build-isolation --no-cache-dir \
    causal-conv1d==1.7.0

# Checks
if pip list --format=freeze | grep -iE "^nvidia-.*-cu13=="; then echo "CUDA 13 libraries installed"; exit 1; fi
python - <<'EOF'
import torch, mamba_ssm, causal_conv1d
from mamba_ssm import Mamba3
from mamba_ssm.modules import mamba3
assert torch.__version__ == "2.11.0+cu128", torch.__version__
assert mamba_ssm.__version__ == "2.3.2.post1", mamba_ssm.__version__
assert hasattr(mamba3, "heavy_tail_activation")
print("torch", torch.__version__, "| mamba_ssm", mamba_ssm.__version__, "| causal_conv1d", causal_conv1d.__version__,
      "| GPU", torch.cuda.get_device_name() if torch.cuda.is_available() else "none")
EOF
echo "Done: conda activate $MAMBA3_ENV"
