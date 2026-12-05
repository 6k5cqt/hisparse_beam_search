# Countdown·BIRD Background: Beam 1·2·4·8

[보고서 색인](README.md) · [선행 전체 평가](13-large-countdown-bird.md) · [통합 보고서](17-shared-kv-attention-research.md)

## 설정과 재사용

Qwen3-4B BF16, seed 42, 고정 8K 상한 입력, Quest 16토큰 페이지·K=64, 기존 A(private prefix/generation) 베이스라인이다. Countdown은 기존 1,024문항·최대 40 출력 토큰, BIRD는 기존 1,534문항·최대 192 출력 토큰을 그대로 사용했다. Beam 1·8의 5,116건은 원본 JSON과 페이지 trace를 수정하지 않고 재사용했다. Beam 2·4의 5,116건만 추가 실행했다. 모델·데이터 revision, upstream commit, 소스·입력 해시, 패키지 버전, GPU·CUDA는 setup.json, packages.lock, gpu.txt에 보존했다.

Countdown은 정확한 유리수 산술 검증 후 통과 후보 중 모델 점수 1위를 선택했다. BIRD는 고유 SQL의 실행 결과 투표와 모델 순위 동점 처리를 사용했다. 정답은 후보 선택에 사용하지 않았다. BIRD 채점 대상 여부는 기존 beam 1·8과 동일하게 고정했고 기존에 실행 가능했던 gold SQL이 재실행에 실패하면 평가를 중단한다. BIRD 점수는 내부 unordered row-set 실행 동등성이며 공식 leaderboard 점수가 아니다.

본 실행에 앞서 두 과제의 첫 문항에서 beam 1·8의 전체 후보 토큰·EOS·점수·선택 페이지 해시가 기존 결과와 정확히 일치함을 확인했다. 같은 문항의 beam 2·4 smoke 원본은 본 평가에 재사용했다.

## 정확도

| 과제 | Beam | 채점 가능/완료 | 모델 1위 정답 | 최종 정답률 [95% CI] | 후보에 정답 |
| --- | --- | --- | --- | --- | --- |
| countdown | 1 | 1024/1024 | 250 | 250/1024 = 24.41% [21.88, 27.14] | 250 |
| countdown | 2 | 1024/1024 | 255 | 341/1024 = 33.30% [30.48, 36.25] | 341 |
| countdown | 4 | 1024/1024 | 259 | 431/1024 = 42.09% [39.10, 45.14] | 431 |
| countdown | 8 | 1024/1024 | 259 | 500/1024 = 48.83% [45.78, 51.89] | 500 |
| bird | 1 | 1530/1534 | 635 | 635/1530 = 41.50% [39.06, 43.99] | 635 |
| bird | 2 | 1530/1534 | 636 | 670/1530 = 43.79% [41.32, 46.29] | 734 |
| bird | 4 | 1530/1534 | 643 | 697/1530 = 45.56% [43.07, 48.06] | 814 |
| bird | 8 | 1530/1534 | 643 | 714/1530 = 46.67% [44.18, 49.17] | 879 |

정답률 구간은 Wilson 95% CI이다. 폭 간 차이는 같은 문항의 paired bootstrap 10,000회(seed 20261128)와 exact McNemar로 평가했다.

- countdown_1_to_2: Δ +8.89%p, 95% CI [7.13, 10.74], 새 정답 93, 새 오답 2, p=2.30272e-25.
- countdown_2_to_4: Δ +8.79%p, 95% CI [7.03, 10.55], 새 정답 90, 새 오답 0, p=1.61559e-27.
- countdown_4_to_8: Δ +6.74%p, 95% CI [5.27, 8.30], 새 정답 69, 새 오답 0, p=3.38813e-21.
- countdown_1_to_4: Δ +17.68%p, 95% CI [15.33, 20.02], 새 정답 182, 새 오답 1, p=3.00164e-53.
- countdown_1_to_8: Δ +24.41%p, 95% CI [21.78, 27.05], 새 정답 250, 새 오답 0, p=1.10543e-75.
- bird_1_to_2: Δ +2.29%p, 95% CI [1.31, 3.27], 새 정답 47, 새 오답 12, p=5.12563e-06.
- bird_2_to_4: Δ +1.76%p, 95% CI [0.65, 2.88], 새 정답 52, 새 오답 25, p=0.00279905.
- bird_4_to_8: Δ +1.11%p, 95% CI [0.07, 2.16], 새 정답 42, 새 오답 25, p=0.0498001.
- bird_1_to_4: Δ +4.05%p, 95% CI [2.75, 5.36], 새 정답 86, 새 오답 24, p=2.23207e-09.
- bird_1_to_8: Δ +5.16%p, 95% CI [3.66, 6.60], 새 정답 108, 새 오답 29, p=6.6582e-12.

## KV 메모리·중복·전송

| 과제 | Beam | KV buffer+생성 피크 GiB | 중복 prefix 피크 GiB | H2D GiB/문항 | R₂ | R_all |
| --- | --- | --- | --- | --- | --- | --- |
| countdown | 1 | 0.556 | 0.000 | 0.468 | — | — |
| countdown | 2 | 1.112 | 0.412 | 0.947 | 40.88% | 40.88% |
| countdown | 4 | 2.225 | 1.284 | 1.915 | 65.68% | 50.33% |
| countdown | 8 | 4.450 | 3.086 | 3.875 | 80.63% | 49.91% |
| bird | 1 | 0.559 | 0.000 | 0.515 | — | — |
| bird | 2 | 1.119 | 0.456 | 1.049 | 39.90% | 39.90% |
| bird | 4 | 2.240 | 1.406 | 2.138 | 65.27% | 49.75% |
| bird | 8 | 4.485 | 3.356 | 4.370 | 80.18% | 49.10% |

각 값은 문항별 지표의 중앙값이다. KV 피크는 hot buffer 예약량과 생성 KV 저장 피크의 합이다. R₂는 같은 스텝에서 2개 이상 beam이 선택한 페이지의 중복 요청 비율, R_all은 모든 활성 beam이 선택한 페이지의 중복 요청 비율이다. H2D는 계측한 decode KV payload이며 전체 PCIe 전송량은 아니다. 이번 추가 평가는 품질·메모리·중복·전송 실험이고, 계측 실행의 wall time을 clean latency 비교에 사용하지 않는다.

![Beam 품질과 KV 비용](../assets/background-beam-1248/figures/quality-memory.png)

## 원본과 재현

- [고정 설정](../configs/background-beam-1248.json) · [실행 환경](../results/background-beam-1248/setup.json)
- 추가 원본（`runs/background-beam-1248/full`） · [재사용 원본과 해시](../results/background-beam-1248/reuse-manifest.json)
- [집계](../results/background-beam-1248/summary.json) · [문항별 CSV](../results/background-beam-1248/tables) · [재현 검증](../results/background-beam-1248/smoke-pass.json)

```bash
source configs/env.sh
bash src/run_beam_power2.sh
```

완료된 문항은 입력·설정이 같음을 확인하고 재사용한다. 기존 beam 1·8 원본을 변경하면 최종 검증이 실패한다.
