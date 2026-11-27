# LongBench v2의 beam 폭별 품질과 KV 메모리

[보고서 색인](README.md) · [컨텍스트 길이별 메모리](03-context-kv-memory.md) · [vLLM 베이스라인](02-vllm-baseline.md)

컨텍스트 길이 실험에서 고정한 LongBench v2 단일 문서 QA 24건을 지난번과 같은 Qwen3-4B BF16·Quest·HiSparse worker에서 16,384 입력 토큰으로 평가했다. 각 문서에서 beam 1·5·8의 최종 답과 메모리를 짝지어 비교했다.

## 품질

| Beam | 정답 | 정답률 | 답 추출 실패 | EOS 종료 | 최종 출력 토큰 중앙값 | Decode에 입력한 beam 토큰 중앙값 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8/24 | 33.3% | 0 | 24 | 75.5 | 75.5 |
| 5 | 4/24 | 16.7% | 0 | 24 | 75.5 | 377.5 |
| 8 | 4/24 | 16.7% | 0 | 24 | 73.0 | 604.0 |

Beam 1과 같은 문서를 기준으로 비교했다. Beam 5에서 0건을 새로 맞히고 4건을 새로 틀렸다(차이 -16.7%p, exact McNemar p=0.125). Beam 8에서 0건을 새로 맞히고 4건을 새로 틀렸다(차이 -16.7%p, exact McNemar p=0.125). 이 표본은 32K 이상 문서로 구성한 단일 문서 QA 24건이므로 결과의 범위는 이 조건으로 한정된다.

## KV 메모리

| Beam | Hot 예약 GiB | GPU KV 피크 GiB | 피크 시 중복 hot GiB | Suffix KV 피크 MiB | H2D MiB/스텝 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.554 | 0.540 | 0.000 | 10.62 | 19.76 |
| 5 | 2.769 | 2.693 | 1.958 | 53.09 | 102.87 |
| 8 | 4.430 | 4.303 | 3.488 | 84.94 | 167.37 |

이 조건에서 beam을 넓혀 정답률이 높아지는 결과는 얻지 못했다. 중복 상주량은 넓은 beam을 운영할 때의 메모리 부담을 보여준다. 이 표본에서는 품질 유지를 위해 넓은 beam이 필요하다는 근거가 확보되지 않았다.

메모리 수치는 문서별 피크 또는 고정 예약량의 중앙값이다. 피크 시 중복 hot은 각 문서에서 전체 GPU KV 점유가 최대였던 스텝에 같은 층과 KV head에서 같은 prefix 원본 행이 여러 hot 슬롯에 들어간 중복분이다. 이는 중복 상주량이며 shared buffer 적용 후의 절감 실측은 별도 비교가 필요하다. H2D는 첫 스텝을 포함한 문서별 평균의 중앙값이다.

문서별로 세 폭이 모두 도달한 마지막 decode 스텝에서도 비교했다. 공통 시점의 스텝 중앙값은 74였다.

| Beam | 공통 시점 GPU KV GiB | 공통 시점 중복 hot GiB |
| --- | --- | --- |
| 1 | 0.536 | 0.000 |
| 5 | 2.682 | 1.954 |
| 8 | 4.292 | 3.475 |

![Beam 폭에 따른 정답률과 GPU KV 메모리](../runs/beam-longbench/quality-memory.png)

## 설정

- Dataset revision은 `2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9`이다. 기존 문서 ID와 정답을 유지했다. 간단한 설명과 지정된 답 형식을 요청하는 prompt에 맞춰 같은 문서의 앞부분을 잘랐다. Qwen 채팅 템플릿에서 thinking을 껐고, 동일 문서의 입력 토큰은 beam 폭 전체에서 동일했다. [LongBench v2 데이터](https://huggingface.co/datasets/zai-org/LongBench-v2)
- 누적 토큰 log-prob가 가장 높은 beam을 채점했다. 모든 폭에서 EOS를 허용하고 최대 128개 토큰을 생성했다. 출력에서 마지막으로 발견된 공식 답 문구에서 A–D를 추출하고 추출 실패는 오답으로 집계했다. 프롬프트와 디코딩을 이 비교에 맞춰 고정했으며 정확도는 공식 전체 데이터 점수와 구분한다. [LongBench v2 공식 평가 코드](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/pred.py)
- NVIDIA RTX PRO 4000 Blackwell 1장, vLLM 0.34.0, CUDA 13.0. 모델 revision은 `1cfa9a7208912126459214e8b04321603b3df60c`, vLLM upstream commit은 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`이다. Quest는 16토큰 페이지와 query head당 K=64를 사용했다. GPU 인덱스, CPU KV, suffix, allocator 피크와 논리 KV는 원본과 집계에 같이 기록했다.

## 재현과 원본

```bash
source configs/env.sh
bash src/run_beam_longbench.sh --prepare
bash src/run_beam_longbench.sh --smoke
bash src/run_beam_longbench.sh
.venv/bin/python src/summarize_beam_longbench.py
```

- [실행 설정](../configs/beam-longbench.json) · [문서와 입력 해시](../runs/beam-longbench/cohort.json) · 입력 토큰 (재현 시 `runs/beam-longbench/prompts.npy` 생성)
- [문서별 출력 및 KV 계측](../runs/beam-longbench/cases/) · [실행 환경](../runs/beam-longbench/cases/setup.json) · [집계](../runs/beam-longbench/summary.json) · 실행 로그 (재현 시 `runs/beam-longbench/run.log` 생성)
