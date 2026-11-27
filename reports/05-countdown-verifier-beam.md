# Countdown의 beam 폭, 검증 후 정답률과 KV 메모리

[보고서 색인](README.md) · [LongBench v2 beam 결과](04-beam-longbench.md) · [vLLM 베이스라인](02-vllm-baseline.md)

검증 가능한 긴 입력에서 beam을 넓힐 가치가 생기는지 확인했다. 같은 Qwen3-4B BF16·Quest·HiSparse worker로 8,192토큰 입력에서 beam 1·5·8을 개별 실행했다. 모든 폭에 같은 산술 검증기를 적용했다.

## 고정 검증 세트

검증 후 전체 정답 수가 beam 1→5→8에서 연속으로 증가했다. 원점수 1위와 검증 후 선택을 함께 표시했다. 5→8의 차이는 2건이므로 이 구간의 추가 이득은 불확실하다.

| 과제 | Beam | 문제 수 | 점수 1위 정답 | 검증 후 정답 | 검증 후 정답률 |
| --- | --- | --- | --- | --- | --- |
| 전체 | 1 | 48 | 19 | 19 | 39.6% |
| 전체 | 5 | 48 | 18 | 25 | 52.1% |
| 전체 | 8 | 48 | 18 | 27 | 56.2% |
| 피연산자 3개 | 1 | 24 | 15 | 15 | 62.5% |
| 피연산자 3개 | 5 | 24 | 14 | 17 | 70.8% |
| 피연산자 3개 | 8 | 24 | 14 | 18 | 75.0% |
| 피연산자 4개 | 1 | 24 | 4 | 4 | 16.7% |
| 피연산자 4개 | 5 | 24 | 4 | 8 | 33.3% |
| 피연산자 4개 | 8 | 24 | 4 | 9 | 37.5% |

**전체 문항의 짝지은 차이**

| Beam 변화 | 새 정답 | 새 오답 | Exact McNemar p |
| --- | --- | --- | --- |
| 1-5 | 6 | 0 | 0.0312 |
| 5-8 | 2 | 0 | 0.5000 |
| 1-8 | 8 | 0 | 0.0078 |

예를 들어 소스 행 350624의 피연산자는 5, 96, 84, 1, 목표는 75이었다. Beam 5의 1위 후보는 `Expression: (96 - 84) * (5 - 1)`였고 검증을 통과한 후보는 없었다. Beam 8에서는 `Expression: 96 - (84 / (5 - 1))`를 생성해 선택했다.

## GPU KV

| Beam | Hot 예약 GiB | GPU KV 피크 GiB | 피크 시 중복 hot GiB | Decode 스텝 중앙값 |
| --- | --- | --- | --- | --- |
| 1 | 0.554 | 0.448 | 0.000 | 14 |
| 5 | 2.769 | 2.276 | 1.727 | 18 |
| 8 | 4.430 | 3.668 | 3.087 | 18 |

문항별 최대 GPU KV 점유량과 같은 시점의 중복 상주량을 구한 뒤 중앙값을 보고했다. 중복은 층과 KV head별로 여러 beam의 hot 슬롯에 들어간 같은 prefix KV 원본 행을 한 벌로 셌을 때 줄어드는 바이트다. 이 값은 해당 순간의 중복분이며, 공유 버퍼를 적용한 실제 예약 절감량은 별도 A/B에서 재야 한다.

![Beam 폭에 따른 검증 후 정답률과 GPU KV](../runs/beam-countdown/quality-memory.png)

## 실행과 해석 범위

- TinyZero의 공개 Countdown 데이터에서 seed 42로 개발용 12건, 검증용 48건과 프롬프트 예시를 뽑았다. 피연산자 멀티셋이 겹치지 않게 분리했다. 원본 데이터 revision은 `408f70d177020686d34a56bba5952feb45aaaee4`이다. 공식 벤치마크 점수와 구분되는 프로젝트 내부 고정 분할이다. [TinyZero Countdown 데이터](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4)
- 프롬프트에는 같은 규칙의 풀이 예시와 평가 문항의 피연산자·목표값을 넣었다. 평가 문항의 풀이 식은 사용하지 않았다. 검증기는 문자열을 제한된 산술 AST로 읽어 각 피연산자를 지정된 횟수만큼 썼는지, 유리수 연산 결과가 목표값과 같은지 검사했다. 개발 출력에서 확인한 Markdown과 단순 LaTeX 표시를 정규화하는 동일 규칙으로 두 분할의 원본 후보를 다시 채점했다.
- 후보는 누적 토큰 log-prob순으로 정렬했다. 검증을 통과한 후보 중 모델 점수가 가장 높은 식을 제출하고, 통과 후보가 없으면 점수 1위 식을 제출했다. 목표값은 입력에 주어지므로 실제 추론에 적용할 수 있는 선택 규칙이다. Beam 폭마다 후보를 독립적으로 다시 생성했다. EOS를 허용했고 출력은 최대 40토큰이었다.
- 검증기로 정답 식을 판별할 수 있는 조건의 결과다. 기존 [LongBench v2 원래 QA 결과](04-beam-longbench.md)에는 같은 검증 규칙을 적용할 수 없으며 해당 결과의 해석 범위는 그대로 유지된다.
- NVIDIA RTX PRO 4000 Blackwell 1장, CUDA 13.0, vLLM 0.34.0. vLLM upstream `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, Qwen3-4B `1cfa9a7208912126459214e8b04321603b3df60c`. 16토큰 페이지, query head당 K=64, beam·layer·KV head당 hot buffer 252페이지.

## 개발 세트

| 과제 | Beam | 문제 수 | 점수 1위 정답 | 검증 후 정답 | 검증 후 정답률 |
| --- | --- | --- | --- | --- | --- |
| 전체 | 1 | 12 | 3 | 3 | 25.0% |
| 전체 | 5 | 12 | 2 | 5 | 41.7% |
| 전체 | 8 | 12 | 2 | 6 | 50.0% |
| 피연산자 3개 | 1 | 6 | 3 | 3 | 50.0% |
| 피연산자 3개 | 5 | 6 | 2 | 5 | 83.3% |
| 피연산자 3개 | 8 | 6 | 2 | 5 | 83.3% |
| 피연산자 4개 | 1 | 6 | 0 | 0 | 0.0% |
| 피연산자 4개 | 5 | 6 | 0 | 0 | 0.0% |
| 피연산자 4개 | 8 | 6 | 0 | 1 | 16.7% |

## 재현과 원본

```bash
source configs/env.sh
.venv-quest/bin/hf download Jiayi-Pan/Countdown-Tasks-3to4 data/train-00000-of-00001.parquet \
  --repo-type dataset --revision 408f70d177020686d34a56bba5952feb45aaaee4
bash src/run_beam_countdown.sh prepare
bash src/run_beam_countdown.sh smoke
bash src/run_beam_countdown.sh development
bash src/run_beam_countdown.sh holdout
.venv/bin/python src/summarize_beam_countdown.py
```

- [실행 설정](../configs/beam-countdown.json) · 고정 문항 (재현 시 `runs/beam-countdown/tasks.json` 생성) · 예시 (재현 시 `runs/beam-countdown/support.json` 생성) · 입력 토큰 (재현 시 `runs/beam-countdown/prompts.npy` 생성)
- [검증 세트 원본과 실행 환경](../runs/beam-countdown/holdout/setup.json) · 검증 로그 (재현 시 `runs/beam-countdown/holdout.log` 생성) · [집계](../runs/beam-countdown/summary.json)
