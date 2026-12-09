#!/bin/zsh
set -eu
cd "${0:A:h}"
runtime="$PWD/inputs/mfa_runtime"
export MFA_ROOT_DIR="$runtime/work"
export XDG_CACHE_HOME="$runtime/cache" MAMBA_ROOT_PREFIX="$runtime/mamba"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/inputs/runtime"
exec /opt/anaconda3/envs/torch/bin/python -u -m scripts.alignment.mfa_ab
