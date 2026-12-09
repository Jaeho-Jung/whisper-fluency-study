# 결과 확인과 로컬 실행

결과만 확인할 때는 설치가 필요 없다. 최종 집계와 발화별 예측값은 `results/mfa_ab/`, 시간 지표 복원은 `probes/`, 풀링 비교는 `pooling/`에 있다. paired_differences.csv의 delta는 왼쪽 모델 MAE에서 오른쪽 모델 MAE를 뺀 값이다. 양수이면 오른쪽 모델의 오차가 작다.

## 저장된 예측으로 점수 검산하기

저장소를 내려받은 뒤 아래 명령을 실행하면 README 첫 표의 MFA 행을 확인할 수 있다. Python 3 표준 라이브러리와 커밋된 예측 CSV만 사용한다.

```sh
git clone https://github.com/Jaeho-Jung/whisper-fluency-study.git
cd whisper-fluency-study
python3 - <<'PYTHON'
import csv
from statistics import mean

with open("results/mfa_ab/predictions.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for model in ("MFA_A", "MFA_B", "MFA_AB"):
    mae = mean(abs(float(r[model]) - float(r["target"])) for r in rows)
    print(model, f"{mae:.3f}")
PYTHON
```

기대 출력은 순서대로 0.862, 0.637, 0.637이다. 아래 절차는 원음으로부터 특징을 다시 추출하고 회귀 모델을 학습할 때 사용한다.

## 코드 구성

| 경로 | 역할 |
|---|---|
| [baseline](../scripts/baseline) | VAD 경계로 특징 추출, 초기 예측 결과 검산 |
| [alignment](../scripts/alignment) | 전사와 MFA 단어 정렬, 동일 발화에서 A·B·A+B 평가 |
| [analysis](../scripts/analysis) | 시간 지표 복원, 평균 풀링과 통계 풀링 비교 |
| [exploration](../scripts/exploration) | 청취 사례, 쉼 배치 편집, 파일럿 및 그림 생성 |

[Whisper 인코더](../scripts/encoder.py)와 [회귀 평가](../scripts/regression.py)는 여러 단계에서 공유한다.

## 입력과 환경

- [SpeechOcean762](https://www.openslr.org/101/)의 음성은 `inputs/speechocean762/WAVE/SPEAKER…/*.WAV`, [공식 메타데이터](https://github.com/jimbozhang/speechocean762)의 train/test 목록과 text, spk2age는 `inputs/meta/train/`, `inputs/meta/test/`, resource/scores.json은 `inputs/meta/scores.json`에 둔다.
- [다국어 Whisper-base ONNX 인코더](https://huggingface.co/Xenova/whisper-base/resolve/main/onnx/encoder_model.onnx)는 `inputs/encoder.onnx`, [멜 필터](https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/mel_filters.npz)는 `inputs/mel_filters.npz`에 둔다. [실행 시점 체크섬](../results/benchmark.json)을 대조할 수 있다.
- `requirements.txt`는 기초 음향 추출 패키지 목록이다. 회귀 평가에는 pandas와 scikit-learn, 전사에는 faster-whisper 및 로컬 Systran/faster-whisper-base.en 스냅샷이 필요하다. 강제 정렬은 micromamba의 MFA 환경과 영어 US ARPA 음향 모델·사전을 사용한다.
- 실행 파일은 실제 사용한 macOS/Anaconda 환경 기준이다. 다른 환경에서는 Python 경로, MFA 런타임과 모델 경로를 조정해야 한다. 원본 데이터와 가중치는 각 배포처에서 준비한다.

## 실행 순서

프로젝트 루트에서 실행한다. 1단계 검산에서 읽는 파일럿 결과를 먼저 생성한다. 같은 추출 환경에서 `python -m scripts.exploration.measure`와 `python -m scripts.exploration.benchmark`를 차례로 실행한다. 초기 탐색 노트북 `study.ipynb`는 이 VAD 단계의 기록이다.

| 순서 | 명령 | 산출물 |
|---|---|---|
| 1 | `./run_cpu.command` | VAD 기반 특징과 체크포인트 |
| 2 | `python -m scripts.baseline.evaluate` | VAD 기준 유창성 점수 및 복원 결과 |
| 3 | `./run_mfa_ab.command` | 전체 발화의 전사·정렬, MFA 구간 벡터, 공통 표본 A/B 비교 |
| 4 | `./run_mfa_probes.command` | 시간 지표별 예측과 화자 단위 신뢰구간 |
| 5 | `./run_mfa_pooling.command` | 유효 프레임 표준편차, 풀링별 예측과 차이 |

전체 재실행은 같은 경로의 결과표를 갱신한다. 출력값과 설정을 함께 확인하려면 [평가 코드](../scripts/baseline/evaluate.py), [MFA 구간의 특징 추출](../scripts/alignment/mfa_ab.py), [풀링 평가](../scripts/analysis/pooling_scores.py)를 참조한다.
