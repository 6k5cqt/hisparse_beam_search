# REPOCOD Background 실험

[보고서 색인](README.md) · [HiSparse 기준](02-vllm-baseline.md) · [LongBench v2 선행 실험](04-beam-longbench.md) · [검증기 통제 실험](05-countdown-verifier-beam.md)

동일 문항 12건을 beam **1·5·8**로 각각 디코딩하고 품질·KV 메모리와 top-K 공유를 같은 실행에서 측정했다. 입력은 7,776–8,176토큰이고, 최대 출력은 256토큰이며 EOS를 허용했다.

## 실험 1. 품질과 KV 메모리

| Beam | 최종 정답 | 구문 통과 후보 제출 | Beam decode 토큰 중앙값 |
| --- | --- | --- | --- |
| 1 | 3/12 | 9/12 | 70.5 |
| 5 | 3/12 | 10/12 | 1160 |
| 8 | 3/12 | 11/12 | 2048 |

같은 문항을 짝지어 비교했다. 1→5에서 새 정답 0건, 새 오답 0건이었다. 1→8에서 새 정답 0건, 새 오답 0건이었다. 5→8에서 새 정답 0건, 새 오답 0건이었다. 문항별 피크와 예약량의 중앙값을 표시했다. 디코딩이 출력 한도에 도달한 횟수는 beam 1 3/12건 · beam 5 5/12건 · beam 8 7/12건이었다. 선택된 후보가 먼저 EOS를 낸 뒤에도 나머지 후보 탐색이 이어질 수 있다.

| Beam | Hot 예약 GiB | GPU KV 피크 GiB | 피크 시 중복 상주 GiB |
| --- | --- | --- | --- |
| 1 | 0.554 | 0.532 | 0.000 |
| 5 | 2.769 | 2.867 | 2.058 |
| 8 | 4.430 | 4.601 | 3.674 |

각 문항에서 세 폭이 모두 도달한 마지막 decode 시점에도 비교했다. 이 시점의 중앙값은 70.5스텝이었다.

| Beam | 공통 시점 GPU KV GiB | 공통 시점 중복 상주 GiB |
| --- | --- | --- |
| 1 | 0.532 | 0.000 |
| 5 | 2.664 | 2.002 |
| 8 | 4.265 | 3.537 |

![최종 품질과 GPU KV](../runs/background-repocod/quality-memory.png)

## 실험 2. Top-K 공유와 동시 miss

| Beam | R2 | 모든 beam이 공유하는 Rk | H2D MiB/스텝 | 중복 H2D MiB/스텝 | 첫 스텝 이후 중복 H2D MiB/스텝 |
| --- | --- | --- | --- | --- | --- |
| 1 | — | — | 11.02 | 0.00 | 0.00 |
| 5 | 68.28% | 44.07% | 38.37 | 11.31 | 6.27 |
| 8 | 77.74% | 42.36% | 58.62 | 23.78 | 13.95 |

각 layer·KV head에서 담당 query head의 과거 페이지 선택을 먼저 합친다. 선택 중복 Rk의 분자는 k개 이상의 활성 beam이 선택한 각 고유 KV에서 첫 요청을 제외한 요청 수이며 분모는 전체 과거 KV 페이지 요청 수다. 입력 prefix는 원본 위치로, 완성된 생성 페이지는 해당 페이지까지의 토큰 조상으로 식별했다. 현재 tail은 선택률에서 제외했다. 문항별 모든 스텝·layer를 합산한 비율의 중앙값을 표에 표시했다. 원본 집계에 prefix만의 R2–Rk도 남겼다.

동시 miss 중복 H2D는 한 decode 스텝의 각 층에서 HiSparse compact gather가 복사한 바이트 중 같은 CPU 원본 KV 행을 두 번 이상 옮긴 부분이다. GPU에 동시에 상주하는 중복 KV와 함께 기록했다.

![페이지 선택과 실제 중복 전송](../runs/background-repocod/selection-misses.png)

## 설정과 재현

- REPOCOD test와 Unified 1.1을 연결해 more-itertools와 SymPy에서 각각 6건을 골랐다. 파일·저장소 수준 문항에서 공식 FAIL_TO_PASS가 1–16개이며 기준 함수는 해당 테스트를 통과하고 빈 본문은 첫 테스트에서 실패하는 조건을 요구했다. 목표 함수 본문을 가린 소스와 관련 모듈을 입력으로 제공했다. 모델 점수 순으로 구문 검사를 통과한 첫 후보의 본문을 삽입하고, 선택에 사용하지 않은 공식 테스트를 격리 실행했다. 파일/저장소 선택과 샘플 구성에 따른 결과이며 공식 전체 점수와 구분한다. [REPOCOD 논문](https://aclanthology.org/2025.acl-long.1204/) · [공식 데이터](https://huggingface.co/datasets/lt-asset/REPOCOD_Unified)
- NVIDIA RTX PRO 4000 Blackwell 1장, CUDA 13.0, vLLM 0.34.0, Qwen3-4B BF16. runtime은 Quest 16토큰 페이지, query head당 K=64, beam·층·KV head당 과거 최대 252 hot 페이지다. 하드웨어와 upstream·모델 revision은 실행 설정에 기록했다.

설정에 기록한 데이터셋 두 revision과 저장소 두 commit을 작업 루트 안에 준비한다. `.venv/repocod-deps`에는 [채점 잠금 파일](../runs/background-repocod/test-dependencies.lock)의 패키지를 설치한다.

```bash
source configs/env.sh
bash src/run_background_benchmarks.sh repocod prepare
bash src/run_background_benchmarks.sh repocod smoke
bash src/run_background_benchmarks.sh repocod full
bash src/run_background_benchmarks.sh repocod score
.venv/bin/python src/summarize_background_benchmarks.py repocod
```

- [설정](../configs/background-benchmarks.json) · [문항·입력 해시](../runs/background-repocod/cohort.json) · 입력 토큰 (재현 시 `runs/background-repocod/prompts.npz` 생성)
- [문항별 출력 및 layer별 원본 NPZ](../runs/background-repocod/cases/) · [집계](../runs/background-repocod/summary.json) · 실행 로그 (재현 시 `runs/background-repocod/run.log` 생성)
