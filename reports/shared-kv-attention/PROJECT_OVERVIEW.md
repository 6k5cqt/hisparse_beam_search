# Quest + HiSparse + Beam Search: 공유 KV와 Attention 최적화

## 1. 연구 목표

여러 beam이 참조하는 동일 KV를 공유해 GPU 저장·CPU→GPU 전송 비용을 줄인다. 생성 경로의 공통 부분으로 공유를 확장하고, 공유 GPU 버퍼를 attention 계산에서 직접 활용해 decode 지연을 줄인다.

## 2. 현재 기준

- **주 비교 폭: beam 4.** Background와 지연 확장은 beam **1·2·4·8**이다. Beam 5 원본과 당시 보고서는 재현용으로 보존한다.
- **현재 전체 보고서:** [Background·Method·Evaluation](reports/17-shared-kv-attention-research.md).
- **활성 설정:** [current-experiment.json](configs/current-experiment.json) → [beam4-abcde.json](configs/beam4-abcde.json).
- **실행:** `source configs/env.sh` 후 `bash src/run_beam4.sh`.
- **진행과 완료 여부:** [진행 상태](results/beam4-abcde/progress.json), 실행 종료 시 `runs/beam4-abcde/pipeline-exit.json`.

## 3. Background: beam 폭과 품질·KV 비용

Countdown 1,024문항과 BIRD dev 1,534문항의 동일 입력에서 beam 1·2·4·8을 측정했다. BIRD는 기존 gold SQL 실행 가능 1,530문항을 채점한다.

| 과제 | Beam 1 | Beam 2 | Beam 4 | Beam 8 |
| --- | --- | --- | --- | --- |
| Countdown 최종 정답률 | 24.41% | 33.30% | 42.09% | 48.83% |
| BIRD 내부 실행 정답률 | 41.50% | 43.79% | 45.56% | 46.67% |

Countdown은 산술 검증 후, BIRD는 실행 결과 투표 후의 최종 선택 정답률이다. Beam 2에서도 품질 이득이 있으므로 4를 최소 유효 폭이나 전역 최적 폭으로 주장하지 않는다. 주 비교 조건을 4로 고정하고 전체 시스템 비용과 함께 평가한다.

Beam 4의 KV 버퍼+생성 저장 피크 중앙값은 Countdown 2.225 GiB, BIRD 2.240 GiB이고 중복 prefix 피크는 각각 1.284·1.406 GiB다. 선택 중복 R₂ 중앙값은 각각 65.68·65.27%, R₄는 50.33·49.75%다.

[Background 전체 결과·재현](reports/18-background-beam-1248.md) · [집계](results/background-beam-1248/summary.json)

## 4. Method: A–E

| 구성 | 저장·계산 경로 |
| --- | --- |
| A | vLLM·Quest·HiSparse baseline; beam별 입력 hot buffer와 생성 KV |
| B | 요청·레이어·KV head별 입력 prefix hot buffer를 한 벌 공유 |
| C | B + 모든 활성 beam의 공통 경로에서 완성된 생성 KV 페이지 공유 |
| D | C + HiSparse 주소표를 이용해 prefix KV를 attention 커널에서 직접 읽기 |
| E | C + 같은 KV head의 beam×GQA query를 묶어 읽은 prefix KV 타일을 재사용 |

현재 tail과 공통 경로 밖의 생성 KV는 beam별로 둔다. Query별 Quest 선택 마스크를 보존한다. D/E는 64페이지 단위 점수 계산과 주소표 직접 전달을 포함한다.

![공통 생성 경로에 따른 공유 범위](assets/shared-buffer-extension.png)

## 5. Beam 4 전체 평가와 순서

1. **원본 검증:** 기존 입력·모델·채점 코드·revision을 확인하고 beam 4 A의 2,558건을 재사용한다.
2. **정확성 smoke:** 두 과제 첫 문항의 A를 3회 반복한다. B/C는 A와 후보·EOS·페이지 경로·점수 완전 일치를 요구한다. D/E의 계측·clean 실행 후보 일치를 확인한다.
3. **고정 query 재생:** beam 4의 실제 query 6건에서 페이지 점수 일치, C/D/E attention 오차와 호출 임시 메모리를 측정한다. FP32 비교에 atol=1e-3, rtol=1e-2를 적용한다.
4. **전체 품질·KV·전송:** beam 4 B–E 10,232건을 새로 실행한다. 후보·선택 답·페이지 경로 일치와 task별 최종 정답률을 함께 기록한다. BIRD의 채점 가능 마스크는 기존 1,530문항으로 고정한다.
5. **지연 확장:** 같은 층화 표본의 beam 1·2·4·8에서 A–E를 새로 측정한다. Beam 4는 과제별 24문항, 다른 폭은 과제·폭별 12문항이다. 워밍업 600회·측정 1,800회, 요청·반복별 순서 균형, 문항별 3회 중앙값과 paired bootstrap을 사용한다.
6. **보고서 교체:** 최종 통계·CSV·PNG/PDF/SVG를 만들고 원본과 설정을 검증한 뒤 현재 통합 보고서를 beam 4 결과로 자동 갱신한다.

품질·메모리 계측 실행의 wall time을 clean latency 근거로 사용하지 않는다. A의 beam별 252페이지와 B–E의 공유 최대 512페이지는 고유 페이지 상주 범위가 다르므로 H2D 절감에 재복사 감소 효과가 포함된다. GPU DRAM 하드웨어 카운터는 권한 제약으로 미측정이며 다른 바이트 지표로 대체하지 않는다.

모델은 Qwen3-4B BF16 revision `1cfa9a7208912126459214e8b04321603b3df60c`, vLLM 0.34.0 upstream `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, RTX PRO 4000 Blackwell 24GB 한 장이다. Quest는 16토큰 페이지·과거 63페이지+tail이다. 입력 최대 8,192토큰, 출력 Countdown 40·BIRD 192, seed 42를 고정한다. 모델·데이터 revision과 패키지·GPU·소스 해시는 실행 폴더에 보존한다.

## 6. 후속 계획과 선행 결과

후속 주 비교 폭도 4로 통일한다. 기존 계획의 긴 생성 A/B/C 비교는 beam 4, 최대 4,096 출력 토큰, 256·1,024·4,096 토큰 checkpoint를 사용하며 아직 실행하지 않은 별도 계획이다. 생성 KV의 CPU offload는 이후 설계 과제다.

[선행 실험 색인](reports/README.md) · [이전 beam 5 통합 보고서](reports/17-shared-kv-attention-research-beam5.md). 기존 01–16 보고서와 원본은 당시 설정의 기록이며 현재 beam 4 측정으로 이름만 바꾸지 않는다.
