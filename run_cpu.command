#!/bin/zsh
set -eu
cd "${0:A:h}"
python=/opt/anaconda3/envs/torch/bin/python
export PYTHONPATH="$PWD/inputs/runtime${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
echo "기존 CPU 추출 상태를 확인합니다."
while /usr/sbin/lsof -t results/full/checkpoint.sqlite >/dev/null 2>&1 || pgrep -if '^([^ ]*/)?python([0-9.]*)? +(-u +)?(-m scripts[.]baseline[.]extract_all|([^ ]*/)?extract_all[.]py)( |$)' >/dev/null; do
    sqlite3 -cmd '.timeout 5000' results/full/checkpoint.sqlite "select count(*) || ' / 5000 처리됨' from features"
    sleep 20
done
echo "누락된 음성 파일을 확인합니다."
"$python" -m scripts.baseline.fetch_missing_audio
echo "체크포인트에서 특징 추출을 이어갑니다."
"$python" -u -m scripts.baseline.extract_all
"$python" -m scripts.baseline.verify_features
echo "검산 완료: $PWD/results/full/summary.json"
