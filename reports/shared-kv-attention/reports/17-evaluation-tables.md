# Full evaluation tables and original Markdown

## Evaluation

### 환경·데이터·비교 절차

| 항목 | 고정 조건 |
|---|---|
| 모델 | Qwen3-4B BF16, revision `1cfa9a7208912126459214e8b04321603b3df60c` |
| 장비 | RTX PRO 4000 Blackwell 24GB 한 장, CUDA 13.0 |
| 실행 | vLLM 0.34.0, eager 오프라인 beam worker |
| vLLM upstream | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` |
| Sparse 설정 | 16토큰 페이지, query head당 과거 63페이지 + tail |
| 입력·출력 | 입력 최대 8,192토큰, Countdown 최대 40·BIRD 최대 192 출력 토큰, EOS 허용 |
| 주 비교 | Beam 5에서 동일 문항의 A~E 품질·메모리·전송 |
| 지연 확장 | Beam 1·5·8, 동일 층화 표본, 워밍업 1회·측정 3회 |
| 재현 | Seed 42, 모델·데이터 revision, 입력·소스 해시, 패키지·GPU 기록 저장 |

Countdown은 기존 평가·예시와 피연산자 멀티셋이 겹치지 않는 1,024문항이며 3개·4개 피연산자가 각각 512건이다. BIRD는 스키마 전체가 8K 상한에 들어오는 dev 문항 1,534건을 사용한다. 원래 A/B/C 전체 12,790건 평가에 D/E beam 5의 5,116건을 추가했다. 새 A~E 지연 측정은 1,440회, 워밍업은 480회다.

Countdown은 유효한 식 중 모델 점수 1위를 선택하고 유효한 식이 없으면 원점수 1위를 제출한다. BIRD는 실행 가능한 고유 SQL의 결과 행 집합에 투표하고 동점은 모델 순위로 해결한다. 정답 SQL은 선택이 끝난 후 채점에 사용한다. SQL timeout은 3초, 최대 반환 행은 100,000개다. BIRD 점수는 프로젝트 내부의 unordered row-set 실행 일치 지표다.

메모리·전송 본평가와 clean 지연 실행을 나눴다. 지연에서는 상세 페이지·residency·해시 계측을 끄고, 각 decode 스텝을 동기화해 wall time과 CUDA event span을 수집한다. Beam 확장·가지치기와 공통 경로 관리는 decode 시간에 포함한다. 요청 간 garbage collection은 측정 구간 밖에서 수행한다. A~E 지연은 이번 실행에서 모두 새로 수집했고, 순서는 문항·반복마다 순환하며 방향을 번갈아 적용했다.

### 전체 품질과 통계적 변화

최종 선택 정답률을 주 지표로 사용하고 원점수 1위와 후보 oracle을 함께 기록한다. Oracle은 후보 중 정답이 하나라도 있는 비율이다. 정확도 신뢰구간은 Wilson 95%, 같은 문항의 변화는 exact McNemar 및 문항 단위 paired bootstrap 10,000회로 계산했다. Bootstrap seed는 20261128이다.

| 과제 | 구성 | 최종 정답 / 채점 가능 | 정답률 [95% CI] | 원점수 1위 정답 | 후보 oracle 정답 |
|---|---|---:|---|---:|---:|
| COUNTDOWN | A | 455 / 1024 | 44.43% [41.42, 47.49] | 259 | 455 |
| COUNTDOWN | B | 455 / 1024 | 44.43% [41.42, 47.49] | 259 | 455 |
| COUNTDOWN | C | 455 / 1024 | 44.43% [41.42, 47.49] | 259 | 455 |
| COUNTDOWN | D | 456 / 1024 | 44.53% [41.51, 47.59] | 256 | 456 |
| COUNTDOWN | E | 457 / 1024 | 44.63% [41.61, 47.69] | 257 | 457 |
| BIRD | A | 700 / 1530 | 45.75% [43.27, 48.26] | 643 | 833 |
| BIRD | B | 700 / 1530 | 45.75% [43.27, 48.26] | 643 | 833 |
| BIRD | C | 700 / 1530 | 45.75% [43.27, 48.26] | 643 | 833 |
| BIRD | D | 704 / 1530 | 46.01% [43.53, 48.52] | 644 | 833 |
| BIRD | E | 701 / 1530 | 45.82% [43.33, 48.32] | 646 | 842 |

A/B/C의 정답 수는 같았다. D/E는 Countdown에서 각각 +1·+2건, BIRD에서 +4·+1건이었으며 모든 A/C 대비 paired 정답률 변화의 95% 신뢰구간이 0을 포함했다. 이 실험에서 정답률 차이가 통계적으로 명확하게 관찰되지는 않았다.

![전체 A~E 품질](../assets/large-countdown-bird-de/figures/quality-abcde.png)

그림 8. 전체 문항에서 최종 선택 정답률과 Wilson 95% 신뢰구간. BIRD의 채점 불가 gold SQL은 정답률 분모에서 분리했다.

| 과제 | 비교 | 새 정답 / 새 오답 | 정답률 변화 [95% CI], %p | McNemar p |
|---|---|---:|---|---:|
| COUNTDOWN | A→D | 11 / 10 | +0.10 [-0.78, +0.98] | 1 |
| COUNTDOWN | A→E | 9 / 7 | +0.20 [-0.59, +0.98] | 0.8036 |
| COUNTDOWN | C→D | 11 / 10 | +0.10 [-0.78, +0.98] | 1 |
| COUNTDOWN | C→E | 9 / 7 | +0.20 [-0.59, +0.98] | 0.8036 |
| COUNTDOWN | D→E | 9 / 8 | +0.10 [-0.68, +0.88] | 1 |
| BIRD | A→D | 26 / 22 | +0.26 [-0.65, +1.18] | 0.6655 |
| BIRD | A→E | 30 / 29 | +0.07 [-0.92, +1.05] | 1 |
| BIRD | C→D | 26 / 22 | +0.26 [-0.65, +1.18] | 0.6655 |
| BIRD | C→E | 30 / 29 | +0.07 [-0.92, +1.05] | 1 |
| BIRD | D→E | 17 / 20 | -0.20 [-0.98, +0.59] | 0.7428 |

개별 정확도 신뢰구간의 겹침과 paired 변화의 신뢰구간은 서로 다른 통계다. 최적화에 따른 품질 변화는 동일 문항의 paired 결과로 해석한다. BIRD 난이도·이전 파일럿 노출 여부와 Countdown 피연산자 수별 결과는 전체 CSV에 제공한다.


개발 노출에 대한 보조 확인으로 D/E 커널 파일럿에 사용한 각 과제의 0·1번 문항을 제외했다. BIRD CSV의 prior_pilot_exposed 필드는 이전 BIRD 파일럿 노출을 나타내며, 아래 표는 이번 D/E 개발 문항의 추가 제외 결과다.

| 과제 | 구성 | D/E 개발 문항 제외 정답 / 채점 가능 | 정답률 |
|---|---|---:|---:|
| COUNTDOWN | A | 455 / 1022 | 44.52% |
| COUNTDOWN | D | 456 / 1022 | 44.62% |
| COUNTDOWN | E | 457 / 1022 | 44.72% |
| BIRD | A | 699 / 1528 | 45.75% |
| BIRD | D | 703 / 1528 | 46.01% |
| BIRD | E | 700 / 1528 | 45.81% |

### KV 저장과 CPU→GPU 전송

| 과제 | 구성 | KV 버퍼+생성 피크 중앙값 GiB | 유효 KV 피크 중앙값 GiB | 전체 decode KV H2D GiB | A 대비 H2D 감소 |
|---|---|---:|---:|---:|---:|
| COUNTDOWN | A | 2.7812 | 2.2780 | 2435.915 | 0.00% |
| COUNTDOWN | B | 1.1376 | 0.5596 | 557.951 | 77.09% |
| COUNTDOWN | C | 1.1376 | 0.5595 | 557.951 | 77.09% |
| COUNTDOWN | D | 1.1376 | 0.5602 | 558.407 | 77.08% |
| COUNTDOWN | E | 1.1376 | 0.5599 | 558.146 | 77.09% |
| BIRD | A | 2.8011 | 2.4736 | 4225.639 | 0.00% |
| BIRD | B | 1.1571 | 0.6045 | 881.303 | 79.14% |
| BIRD | C | 1.1548 | 0.6011 | 881.303 | 79.14% |
| BIRD | D | 1.1548 | 0.6009 | 880.823 | 79.16% |
| BIRD | E | 1.1543 | 0.6012 | 881.453 | 79.14% |

KV 버퍼+생성 피크는 hot buffer 예약량과 최대 생성 KV 저장량의 합이다. 유효 KV 피크는 실제로 채워진 hot 행과 생성 이력이 같은 시점에 차지하는 최대 바이트다. 모델 가중치·페이지 인덱스·resolver metadata·attention 작업 공간은 별도 지표다. 전체 H2D는 HiSparse가 decode 중 복사한 유효 K/V payload의 문항별 합계다.

![A~E의 KV 메모리와 전송량](../assets/large-countdown-bird-de/figures/memory-transfer-abcde.png)

그림 9. KV 저장 비용과 전체 decode KV H2D. Prefix 공유의 효과와 생성 페이지·계산 경로 변경의 추가 영향을 같은 축에서 비교한다.

A→B에서 입력 KV 공유가 주된 저장·전송 절감을 만든다. A의 beam별 252페이지와 B~E의 공유 prefix 전체 최대 512페이지는 고유 상주 범위가 다르다. 따라서 이 감소율에는 같은 스텝의 중복 복사 제거와 이후 재복사 감소가 함께 들어 있다.

기존 A/B/C 전체 평가에서 B→C의 문항별 KV 피크 절감 중앙값은 두 과제 모두 0 MiB였다. 생성 공유가 발생한 문항은 Countdown 2.64%, BIRD 47.33%였으며, BIRD의 구성별 생성 KV 피크 중앙값은 B 33.05 MiB·C 30.30 MiB였다. 구성별 피크 중앙값의 차이와 문항별 절감량의 중앙값은 각각 계산한다. 짧은 생성과 공유 승격 시점이 C의 효과를 제한했다.

### 임시 메모리와 요청 전체 피크

고정 query 재생에서 확인한 D/E 호출 추가 피크 15–16 MiB는 attention 호출 직전 대비 allocator 증가량이다. 이전 D/E의 약 130 MiB 대비 약 88% 감소했다. 합성 18조건과 실제 query 6건에서 attention `atol=1e-3, rtol=1e-2` 기준을 통과했고, 점수·정렬 및 수정 전후 D/E 파일럿 후보·점수 일치를 확인했다.

요청 전체 피크는 prefill부터 decode까지의 최대값을 포함한다. 이번 입력 범위에서는 prefill이 피크를 지배할 수 있어, decode 작업 공간 감소가 요청 전체 피크 감소로 바로 나타나지 않는다.

| 과제 | A 요청 추가 피크 중앙값 GiB | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| COUNTDOWN | 3.5643 | 1.8474 | 1.8474 | 1.8474 | 1.8474 |
| BIRD | 3.5643 | 1.8474 | 1.8474 | 1.8474 | 1.8474 |

추가 피크는 모델이 이미 올라간 실행 직전 CUDA 할당량에서 증가한 바이트다. GPU 전체 사용량과 구분한다. CUDA allocator reserved는 실행 사이 캐시의 영향을 받으므로 독립 구성의 메모리 절감 근거로 삼지 않는다.

### Decode 속도와 beam 확장

문항별 3회 decode 시간의 중앙값을 먼저 구하고, 같은 문항에서 A 시간 ÷ 비교 구성 시간의 비율을 계산했다. 아래 속도 향상은 그 paired ratio의 중앙값이다.

| 과제 | 구성 | A 대비 beam 5 speedup [95% CI] |
|---|---|---|
| COUNTDOWN | A | 1.000× |
| COUNTDOWN | B | 1.073× [1.068, 1.081] |
| COUNTDOWN | C | 1.074× [1.068, 1.081] |
| COUNTDOWN | D | 1.596× [1.529, 1.662] |
| COUNTDOWN | E | 1.684× [1.623, 1.749] |
| BIRD | A | 1.000× |
| BIRD | B | 1.025× [1.023, 1.027] |
| BIRD | C | 1.018× [0.983, 1.024] |
| BIRD | D | 2.166× [2.055, 2.205] |
| BIRD | E | 2.151× [2.039, 2.233] |

| 과제 | Beam | C→D speedup [95% CI] | C→E speedup [95% CI] | D→E speedup [95% CI] |
|---|---:|---|---|---|
| COUNTDOWN | 1 | 0.613× [0.613, 0.614] | 0.612× [0.611, 0.613] | 0.998× [0.996, 0.999] |
| COUNTDOWN | 5 | 1.487× [1.402, 1.560] | 1.568× [1.488, 1.641] | 1.056× [1.053, 1.060] |
| COUNTDOWN | 8 | 1.610× [1.548, 1.698] | 1.698× [1.696, 1.859] | 1.095× [1.094, 1.095] |
| BIRD | 1 | 0.637× [0.622, 0.639] | 0.637× [0.626, 0.639] | 0.998× [0.997, 1.000] |
| BIRD | 5 | 2.160× [2.073, 2.212] | 2.156× [1.999, 2.265] | 1.021× [1.014, 1.028] |
| BIRD | 8 | 2.542× [2.165, 2.695] | 2.761× [2.362, 2.924] | 1.087× [1.084, 1.091] |

![Beam 확장과 A~E 속도](../assets/large-countdown-bird-de/figures/latency-scaling-abcde.png)

그림 10. Beam 1·5·8의 paired decode speedup과 95% 신뢰구간. Beam 5는 과제별 24문항, beam 1·8은 과제별 12문항의 고정 층화 표본이다.

Beam 5에서 E의 D 대비 paired speedup 중앙값은 Countdown 1.056배, BIRD 1.021배였고, beam 8에서는 각각 1.095배·1.087배였다. Beam 1에서는 A 대비 D/E speedup이 Countdown 약 0.61배, BIRD 약 0.64배로 감소했다. 현재 구현은 64페이지씩 점수를 계산하는 반복과 prefix chunk partial 결과를 병합하는 비용을 가진다. 이 비용의 beam 폭별 기여를 분해하는 추가 계측이 필요하다.

각 paired ratio의 중앙값을 별도로 계산하므로 A→D, A→E, D→E의 중앙값은 곱셈·나눗셈 관계를 그대로 보존하지 않는다.

최종 D/E 속도에는 직접 prefix 읽기와 제한된 페이지 점수 작업 공간, 주소 처리 변경이 함께 반영된다. D→E 표는 같은 최종 경로에서 query 묶음의 추가 효과를 보여준다. 후보·길이가 달라진 실행의 전체 decode 속도에는 수행한 생성 작업량의 차이도 들어간다. 각 스텝 p50·p95와 winner·active-beam tokens/s는 원본 CSV에 기록했다.

### 출력 일치와 수치 오차

A/B/C 전체 평가에서는 후보·EOS, 활성 페이지·경로가 일치하고 후보 점수 최대 오차가 0이었다. D/E는 attention 계산 순서가 바뀌므로 같은 문항에서 전체 후보, 모델 1위, 검증·투표 후 선택 답, 활성 경로를 각각 비교했다.

| 과제 | 구성 | 문항 | C와 전체 후보 일치 | C와 모델 1위 일치 | C와 최종 선택 답 일치 | C와 활성 페이지·경로 일치 |
|---|---|---:|---:|---:|---:|---:|
| COUNTDOWN | D | 1024 | 361 (35.25%) | 948 (92.58%) | 941 (91.89%) | 0 (0.00%) |
| COUNTDOWN | E | 1024 | 348 (33.98%) | 952 (92.97%) | 945 (92.29%) | 0 (0.00%) |
| BIRD | D | 1534 | 324 (21.12%) | 1291 (84.16%) | 1267 (82.59%) | 0 (0.00%) |
| BIRD | E | 1534 | 343 (22.36%) | 1304 (85.01%) | 1266 (82.53%) | 0 (0.00%) |

![출력 일치율](../assets/large-countdown-bird-de/figures/output-parity-abcde.png)

그림 11. C를 기준으로 한 전체 후보, 모델 1위, 최종 선택 답의 정확한 문자열·토큰 일치율. 선택 답이 달라도 정답 여부는 같을 수 있으므로 품질 표와 함께 해석한다.

경로 일치는 한 문항의 모든 스텝·레이어의 페이지 선택 해시와 활성 토큰·부모가 동시에 일치하는 엄격한 문항 단위 지표다. 어느 한 스텝에서라도 차이가 생기면 해당 문항은 불일치로 집계한다.

수치 오차 기준 통과와 후보 토큰의 완전 일치는 각각 확인한다. 작은 attention 차이가 접전 후보의 순위를 바꾸고 이후 경로를 바꿀 수 있다. 따라서 D/E의 품질은 전체 문항의 재채점 결과로 판단한다.

### 연구 계획에서 확인한 내용과 남은 평가 범위

Beam 폭 확대의 품질 이득은 검증·실행 기반 선택을 적용한 Countdown과 BIRD에서 확인했다. 입력 KV 공유는 전체 평가에서 KV 저장과 H2D를 줄였고 A/B/C의 출력은 같았다. 생성 KV 공유는 공통 완성 페이지가 생길 때 저장을 줄였으며, 짧은 생성에서는 문항별 피크 절감 중앙값이 작았다. D/E는 저장 공유를 attention 경로까지 연결하고 페이지 선택·주소 처리의 임시 메모리를 제한했다.

이번 결과의 입력 범위는 8K 상한이고, 한 요청씩 실행한 오프라인 평가다. 원래 계획의 동일 총 hot buffer 예산에서 최소 용량을 찾는 실험, 16K·32K 입력, 최대 4,096토큰 장문 생성, 생성 KV의 CPU offload, 동시 요청 serving 평가는 후속 범위로 남았다. GPU DRAM 바이트는 성능 카운터 권한 제한으로 수집하지 못했다. 실제 H2D 바이트·allocator 메모리·지연은 각각 측정했다.

BIRD는 내부 실행 동등성 지표이며 gold SQL 오류를 별도로 기록한다. Countdown은 입력의 목표값으로 정답을 검증할 수 있다. 두 과제의 결과를 일반 QA 전체로 확장하려면 해당 작업의 출력 선택 규칙과 품질을 추가로 검증해야 한다.

### 재현·원본·그림

모든 실험은 기존 `default` 컨테이너의 `/workspace/Develop/aisys_team`에서 실행한다. 전체 데이터와 모델 캐시가 준비된 상태에서 다음 명령으로 평가를 재개하고 표·그림을 생성한다.

```sh
source configs/env.sh
bash src/run_large_de_pipeline.sh
```

통합 보고서와 Method 그림은 다음 명령으로 재생성한다.

```sh
source configs/env.sh
.venv/bin/python src/render_research_method.py
.venv/bin/python src/render_research_evaluation.py
.venv/bin/python src/build_research_report.py
```

[전체 A~E 결과표](16-large-countdown-bird-de.md) · [전체 집계 JSON](../results/large-countdown-bird-de/summary.json) · [문항별 품질·시스템·지연 CSV](../results/large-countdown-bird-de/tables) · [고정 설정과 입력·소스 해시](../results/large-countdown-bird-de/setup.json)

전체 D/E 원본（`runs/large-countdown-bird-de/full`） · 새 A~E 지연 원본（`runs/large-countdown-bird-de/timing`） · [사전 검증](../results/large-countdown-bird-de/smoke-pass.json) · [완료 기록](../results/large-countdown-bird-de/pipeline-exit.json)

[보고서 문체 편집](../src/research_report_prose.py) · [공통 그림 스타일](../src/research_figure_style.py) · [평가 그림 생성 코드](../src/render_research_evaluation.py) · [Method 그림 생성 코드](../src/render_research_method.py) · [보고서 생성 코드](../src/build_research_report.py)

[Method 그림 PNG·PDF·편집 가능한 SVG](../assets/research-report/figures) · [평가 그림 PNG·PDF·SVG](../assets/large-countdown-bird-de/figures) · [실험 보고서 색인](README.md)
