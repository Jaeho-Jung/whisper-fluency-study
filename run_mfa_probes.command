#!/bin/zsh
set -eu
cd "${0:A:h}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec /opt/anaconda3/bin/python -u scripts/mfa_ab_probes.py "$@"
