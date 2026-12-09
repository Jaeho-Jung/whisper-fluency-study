#!/bin/zsh
set -eu
cd "${0:A:h}"
runtime="$PWD/inputs/mfa_runtime"
export MFA_ROOT_DIR="$runtime/work"
export XDG_CACHE_HOME="$runtime/cache" MAMBA_ROOT_PREFIX="$runtime/mamba"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HF_HUB_OFFLINE=1
/opt/anaconda3/envs/torch/bin/python -m scripts.exploration.mfa_corpus "$@"
"$runtime/bin/micromamba" run -p "$runtime/env" mfa align results/mfa/corpus "$runtime/models/english.dict" "$runtime/models/acoustic.zip" results/mfa/aligned --output_format json --clean --overwrite --num_jobs 3 --temporary_directory "$runtime/align_tmp"
python3 -m scripts.alignment.mfa_measure
if [[ "${1:-}" = "--full" ]]; then
    /opt/anaconda3/bin/python -m scripts.exploration.mfa_probes
fi
