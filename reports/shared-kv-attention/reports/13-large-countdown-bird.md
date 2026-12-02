# Countdown·BIRD 대규모 Beam 및 KV 공유 A/B/C 평가

[보고서 색인](README.md) · [Countdown 선행](05-countdown-verifier-beam.md) · [BIRD 선행](06-background-bird.md) · [A/B/C 선행](09-shared-generated-abc.md)

## 평가 범위와 품질

Countdown은 기존 평가·예시와 피연산자 멀티셋이 겹치지 않는 새 1,024문항(3개·4개 각 512건)이다. 기존 support 예시와 prompt를 유지했다. BIRD는 고정 8K 상한에 스키마 전체가 들어가는 dev 문항을 대상으로 하며, 전체 원본 대비 커버리지를 기록했다. 정답 SQL 실행 실패·시간 초과는 별도로 표시하고 채점 가능한 분모를 보고한다. 내부 unordered row-set 실행 동등성 점수이며 공식 BIRD leaderboard 점수가 아니다.

| 과제 | Beam | 채점 가능/완료 | 모델 1위 | 최종 선택 정답률 [95% CI] | 후보에 정답 |
| --- | --- | --- | --- | --- | --- |
| countdown | 1 | 1024/1024 | 250 | 250/1024 = 24.41% [21.88, 27.14] | 250 |
| countdown | 5 | 1024/1024 | 259 | 455/1024 = 44.43% [41.42, 47.49] | 455 |
| countdown | 8 | 1024/1024 | 259 | 500/1024 = 48.83% [45.78, 51.89] | 500 |
| bird | 1 | 1530/1534 | 635 | 635/1530 = 41.50% [39.06, 43.99] | 635 |
| bird | 5 | 1530/1534 | 643 | 700/1530 = 45.75% [43.27, 48.26] | 833 |
| bird | 8 | 1530/1534 | 643 | 714/1530 = 46.67% [44.18, 49.17] | 879 |

Countdown은 입력에 주어진 목표값을 정확한 유리수 산술 검증기로 확인하고, 통과 후보 중 모델 점수 1위를 선택했다. BIRD는 실행 가능한 고유 SQL의 반환 행 집합 투표로 선택하고 동점은 모델 순위로 해결했다. 정답 라벨/SQL은 선택에 사용하지 않았다. 생성은 원본 log-prob 토큰 beam이며 sampling·자기평가·PRM은 사용하지 않았다. 같은 문항의 정답 SQL 결과는 beam 폭 사이에 공유했고, A/B/C의 후보가 완전히 일치하면 동일 SQL의 채점 결과를 재사용해 timeout 변동을 최적화 차이로 오인하지 않게 했다.

- countdown_1_to_5: 새 정답 205, 새 오답 0, 차이 20.02%p, paired bootstrap CI [17.578125, 22.4609375], exact McNemar p=3.88938e-62.
- countdown_1_to_8: 새 정답 250, 새 오답 0, 차이 24.41%p, paired bootstrap CI [21.77734375, 27.05078125], exact McNemar p=1.10543e-75.
- bird_1_to_5: 새 정답 96, 새 오답 31, 차이 4.25%p, paired bootstrap CI [2.810457516339869, 5.620915032679738], exact McNemar p=6.32744e-09.
- bird_1_to_8: 새 정답 108, 새 오답 29, 차이 5.16%p, paired bootstrap CI [3.6601307189542482, 6.601307189542483], exact McNemar p=6.6582e-12.

## A/B/C 정확성과 메모리

A: beam별 prefix hot buffer와 생성 KV. B: 요청·레이어·KV head별 prefix hot buffer 공유. C: B에 활성 경로의 공통 생성 prefix 중 완성된 페이지 공유를 추가한다. 현재 tail과 서로 다른 경로는 private로 남긴다.

- 후보·EOS 일치 5116/5116 비교. 선택 페이지·활성 경로의 첫 불일치 0건. 후보 점수 최대 오차 0.
- 계측 smoke에서 원본 A를 3회 반복한 뒤 A/B/C의 prefill·attention·logits·선택 페이지 해시와 후보·EOS·점수를 비교했다. 별도의 clean latency 실행도 후보 일치를 확인했다.

| 과제 | 구성 | KV buffer+생성 저장 피크 GiB | 유효 KV 피크 GiB | 생성 KV 피크 MiB | 전체 H2D GiB | 생성 공유 문항 |
| --- | --- | --- | --- | --- | --- | --- |
| countdown | A | 2.781 | 2.278 | 12.656 | 2435.915 | 0.0% |
| countdown | B | 1.138 | 0.560 | 12.656 | 557.951 | 0.0% |
| countdown | C | 1.138 | 0.559 | 12.656 | 557.951 | 2.6% |
| bird | A | 2.801 | 2.474 | 33.047 | 4225.639 | 0.0% |
| bird | B | 1.157 | 0.605 | 33.047 | 881.303 | 0.0% |
| bird | C | 1.155 | 0.601 | 30.305 | 881.303 | 47.3% |

각 피크는 문항별 최대치의 중앙값이다. KV buffer+생성 저장 피크는 hot buffer 예약과 생성 KV 저장 최대치의 합이다. 승격 중 임시 복사, index·metadata·가중치·작업 공간은 이 지표에 합치지 않고 별도 전체 CUDA 할당 피크로 기록했다. CUDA allocator reserved는 이전 실행의 캐시 영향을 받을 수 있어 독립 구성 메모리 절감 근거로 사용하지 않는다. CPU KV 예약량은 실제 pinned tensor 할당 바이트다.
A는 beam별 최대 과거 252페이지, B/C는 prefix 전체 최대 512페이지를 한 벌 예약하는 현 구현이다. 동일 총 hot buffer 예산을 맞춘 최소 용량 탐색 실험은 아니다. H2D 절감에는 공유뿐 아니라 공유 캐시의 더 넓은 고유 페이지 상주 범위 효과가 포함된다. H2D는 HiSparse가 복사한 decode KV payload 바이트이며 전체 PCIe 트래픽이 아니다.

- countdown_a_to_b, n=1024: 문항별 KV 저장 피크 절감 중앙값 1683.00 MiB, 절감률 59.10%, 생성 KV 절감 중앙값 0.00 MiB. 신뢰구간은 집계 JSON에 보존했다.
- countdown_b_to_c, n=1024: 문항별 KV 저장 피크 절감 중앙값 0.00 MiB, 절감률 0.00%, 생성 KV 절감 중앙값 0.00 MiB. 신뢰구간은 집계 JSON에 보존했다.
- countdown_a_to_c, n=1024: 문항별 KV 저장 피크 절감 중앙값 1683.00 MiB, 절감률 59.11%, 생성 KV 절감 중앙값 0.00 MiB. 신뢰구간은 집계 JSON에 보존했다.
- bird_a_to_b, n=1534: 문항별 KV 저장 피크 절감 중앙값 1683.00 MiB, 절감률 58.69%, 생성 KV 절감 중앙값 0.00 MiB. 신뢰구간은 집계 JSON에 보존했다.
- bird_b_to_c, n=1534: 문항별 KV 저장 피크 절감 중앙값 0.00 MiB, 절감률 0.00%, 생성 KV 절감 중앙값 0.00 MiB. 신뢰구간은 집계 JSON에 보존했다.
- bird_a_to_c, n=1534: 문항별 KV 저장 피크 절감 중앙값 1683.70 MiB, 절감률 58.79%, 생성 KV 절감 중앙값 0.00 MiB. 신뢰구간은 집계 JSON에 보존했다.

## 지연·처리량

품질·메모리 원본의 instrumented wall time을 속도 개선 근거로 쓰지 않는다. 반복 요청의 GPU tensor 참조 누적을 막기 위한 gc.collect는 측정 구간 밖에서 수행한다. 초기 폴더 누락·메모리 누적 오류가 있던 지연 측정은 recovery-20261201에 보존하고 최종 통계에서 제외했다. 수정본은 30회 연속 실행에서 후보 일치와 시작 메모리 안정성을 검증했다. 원래 본평가 12,790개 원본과 입력·모델·선택 알고리즘은 변경하지 않았다. 고정 층화 표본에서 상세 memory/residency/overlap/page hash 수집을 끄고, 각 A/B/C 구성에 워밍업 1회와 측정 3회를 수행했다. 순서는 문항과 반복별로 균형 있게 바꿨다. 전체 decode step wall time에는 beam 확장/가지치기와 C 공통 경로 관리가 포함된다. 별도 CUDA event span도 저장했다. 문항별 3회 중앙값으로 paired speedup을 계산했다.

| 비교 | 문항 수 | Decode speedup 중앙값 | 95% CI | 출력 일치 |
| --- | --- | --- | --- | --- |
| countdown_w1_a_to_b | 12 | 0.983× | 0.983–0.983 | True |
| countdown_w1_b_to_c | 12 | 1.000× | 1.000–1.002 | True |
| countdown_w1_a_to_c | 12 | 0.983× | 0.983–0.985 | True |
| countdown_w5_a_to_b | 24 | 1.076× | 1.070–1.082 | True |
| countdown_w5_b_to_c | 24 | 1.000× | 1.000–1.000 | True |
| countdown_w5_a_to_c | 24 | 1.076× | 1.070–1.082 | True |
| countdown_w8_a_to_b | 12 | 1.098× | 1.088–1.111 | True |
| countdown_w8_b_to_c | 12 | 1.000× | 1.000–1.000 | True |
| countdown_w8_a_to_c | 12 | 1.098× | 1.088–1.110 | True |
| bird_w1_a_to_b | 12 | 0.985× | 0.983–0.986 | True |
| bird_w1_b_to_c | 12 | 1.013× | 1.006–1.014 | True |
| bird_w1_a_to_c | 12 | 0.995× | 0.990–1.000 | True |
| bird_w5_a_to_b | 24 | 1.025× | 1.024–1.027 | True |
| bird_w5_b_to_c | 24 | 0.997× | 0.961–1.000 | True |
| bird_w5_a_to_c | 24 | 1.019× | 0.984–1.025 | True |
| bird_w8_a_to_b | 12 | 1.029× | 1.027–1.056 | True |
| bird_w8_b_to_c | 12 | 1.000× | 0.943–1.000 | True |
| bird_w8_a_to_c | 12 | 1.028× | 0.972–1.056 | True |

CSV에는 문항별 step p50·p95, prefill, decode, winner tokens/s와 모든 활성 beam tokens/s를 구분해 기록했다. 한 요청씩 수행한 실험이며 동시 요청 수용량/serving throughput 실험은 아니다. C의 공통 경로 CPU 관리 및 승격 GPU 시간은 별도 계측 실행의 지표이며 CPU/GPU 시간이 중첩될 수 있어 단순 합산하지 않는다.
GPU DRAM bytes는 NVIDIA 성능 카운터 권한 제한(ERR_NVGPUCTRPERM)으로 미측정이다. H2D 바이트나 논리적 KV 크기로 대체·추정하지 않았다.

## 발표용 그림과 원본

- [품질와 beam 메모리](../assets/large-countdown-bird/figures/quality-memory.png)
- [A/B/C 메모리·전송량](../assets/large-countdown-bird/figures/abc-memory-transfer.png)
- [B→C 생성 KV 절감 분포](../assets/large-countdown-bird/figures/generated-sharing.png)
- [A/B/C decode 지연과 처리량](../assets/large-countdown-bird/figures/latency-throughput.png)
- [집계 JSON](../results/large-countdown-bird/summary.json) · [발표용 CSV](../results/large-countdown-bird/tables) · [계획](../configs/large-countdown-bird.json)
- 전체 문항별 원본（`runs/large-countdown-bird/full`） · 지연 반복 원본（`runs/large-countdown-bird/timing`） · [smoke 검증](../results/large-countdown-bird/smoke-pass.json)
- 입력·제외 사유（`runs/large-countdown-bird/inputs`） · 파이프라인 로그（`runs/large-countdown-bird/pipeline.log`）
- 각 stage/setup.json에 모델·데이터·upstream commit·소스 해시, packages.lock에 패키지 버전, gpu.txt에 GPU·CUDA 정보를 보존했다.

## 재현

```bash
source configs/env.sh
bash src/run_large_eval_pipeline.sh
# 완료된 문항은 같은 설정·입력 해시를 확인하고 건너뛴다.
```
