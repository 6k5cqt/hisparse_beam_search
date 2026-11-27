# BIRD-SQL Background 실험

[보고서 색인](README.md) · [HiSparse 기준](02-vllm-baseline.md) · [LongBench v2 선행 실험](04-beam-longbench.md) · [검증기 통제 실험](05-countdown-verifier-beam.md)

동일 문항 18건을 beam **1·5·8**로 각각 디코딩하고 품질·KV 메모리와 top-K 공유를 같은 실행에서 측정했다. 입력은 8,192토큰이고, 최대 출력은 192토큰이며 EOS를 허용했다.

## 실험 1. 품질과 KV 메모리

| Beam | 최종 정답 | 모델 1위 정답 | 후보 정답 포함 | 선택 SQL 실행 성공 | Beam decode 토큰 중앙값 |
| --- | --- | --- | --- | --- | --- |
| 1 | 6/18 | 6/18 | 6/18 | 15/18 | 52 |
| 5 | 7/18 | 6/18 | 10/18 | 17/18 | 320 |
| 8 | 8/18 | 6/18 | 10/18 | 18/18 | 568 |

같은 문항을 짝지어 비교했다. 1→5에서 새 정답 1건, 새 오답 0건이었다. 1→8에서 새 정답 2건, 새 오답 0건이었다. 5→8에서 새 정답 1건, 새 오답 0건이었다. 문항별 피크와 예약량의 중앙값을 표시했다. 디코딩이 출력 한도에 도달한 횟수는 beam 1 0/18건 · beam 5 2/18건 · beam 8 2/18건이었다. 선택된 후보가 먼저 EOS를 낸 뒤에도 나머지 후보 탐색이 이어질 수 있다.

| Beam | Hot 예약 GiB | GPU KV 피크 GiB | 피크 시 중복 상주 GiB |
| --- | --- | --- | --- |
| 1 | 0.554 | 0.511 | 0.000 |
| 5 | 2.769 | 2.600 | 1.985 |
| 8 | 4.430 | 4.167 | 3.504 |

각 문항에서 세 폭이 모두 도달한 마지막 decode 시점에도 비교했다. 이 시점의 중앙값은 52스텝이었다.

| Beam | 공통 시점 GPU KV GiB | 공통 시점 중복 상주 GiB |
| --- | --- | --- |
| 1 | 0.511 | 0.000 |
| 5 | 2.550 | 1.935 |
| 8 | 4.082 | 3.420 |

![최종 품질과 GPU KV](../runs/background-bird/quality-memory.png)

## 실험 2. Top-K 공유와 동시 miss

| Beam | R2 | 모든 beam이 공유하는 Rk | H2D MiB/스텝 | 중복 H2D MiB/스텝 | 첫 스텝 이후 중복 H2D MiB/스텝 |
| --- | --- | --- | --- | --- | --- |
| 1 | — | — | 11.51 | 0.00 | 0.00 |
| 5 | 70.58% | 49.17% | 46.55 | 19.77 | 5.74 |
| 8 | 79.79% | 47.83% | 73.14 | 37.44 | 13.79 |

각 layer·KV head에서 담당 query head의 과거 페이지 선택을 먼저 합친다. 선택 중복 Rk의 분자는 k개 이상의 활성 beam이 선택한 각 고유 KV에서 첫 요청을 제외한 요청 수이며 분모는 전체 과거 KV 페이지 요청 수다. 입력 prefix는 원본 위치로, 완성된 생성 페이지는 해당 페이지까지의 토큰 조상으로 식별했다. 현재 tail은 선택률에서 제외했다. 문항별 모든 스텝·layer를 합산한 비율의 중앙값을 표에 표시했다. 원본 집계에 prefix만의 R2–Rk도 남겼다.

동시 miss 중복 H2D는 한 decode 스텝의 각 층에서 HiSparse compact gather가 복사한 바이트 중 같은 CPU 원본 KV 행을 두 번 이상 옮긴 부분이다. GPU에 동시에 상주하는 중복 KV와 함께 기록했다.

![페이지 선택과 실제 중복 전송](../runs/background-bird/selection-misses.png)

## 설정과 재현

- 공개 BIRD dev 2024-06-27에서 난이도별 6건을 seed 42로 뽑았다. 전체 SQLite 스키마, 컬럼 설명, 샘플 행, 문제의 evidence를 입력으로 사용했다. 읽기 전용 SQLite에서 성공한 SQL을 반환 행 집합별로 묶어 투표했다. 완전히 같은 후보 문자열은 한 표만 부여하고 동점은 원래 후보 순서로 해결했다. 공식 정답 SQL은 최종 실행 결과 비교에만 사용했다. 쿼리당 3초와 100,000행을 상한으로 뒀다. 후보 정답 포함은 선택 가능한 후보에 정답이 있었는지 보여주는 진단 지표다. [공식 BIRD](https://bird-bench.github.io/)
- NVIDIA RTX PRO 4000 Blackwell 1장, CUDA 13.0, vLLM 0.34.0, Qwen3-4B BF16. runtime은 Quest 16토큰 페이지, query head당 K=64, beam·층·KV head당 과거 최대 252 hot 페이지다. 하드웨어와 upstream·모델 revision은 실행 설정에 기록했다.

공식 BIRD dev 묶음을 작업 루트 `.cache/bird/dev_20240627`에 풀고 내부 `dev_databases.zip`도 해제한다. 실행 설정에 묶음 SHA-256과 미러 revision을 남겼다.

```bash
source configs/env.sh
bash src/run_background_benchmarks.sh bird prepare
bash src/run_background_benchmarks.sh bird smoke
bash src/run_background_benchmarks.sh bird full
bash src/run_background_benchmarks.sh bird score
.venv/bin/python src/summarize_background_benchmarks.py bird
```

- [설정](../configs/background-benchmarks.json) · [문항·입력 해시](../runs/background-bird/cohort.json) · 입력 토큰 (재현 시 `runs/background-bird/prompts.npz` 생성)
- [문항별 출력 및 layer별 원본 NPZ](../runs/background-bird/cases/) · [집계](../runs/background-bird/summary.json) · 실행 로그 (재현 시 `runs/background-bird/run.log` 생성)
