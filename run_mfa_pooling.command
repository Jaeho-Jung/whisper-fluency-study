#!/bin/zsh
set -eu
cd "${0:A:h}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTHONPATH="$PWD/inputs/runtime" /opt/anaconda3/envs/torch/bin/python -u -m scripts.analysis.pooling_extract "$@"
if [[ $# -eq 0 ]]; then
    exec /opt/anaconda3/bin/python -u -m scripts.analysis.pooling_scores
fi
