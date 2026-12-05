# 실험 보고서

| 보고서 | 실험 조건 | 확인한 결과 | 원본과 설정 |
| --- | --- | --- | --- |
| [01. Quest 페이지 중복률 파일럿](01-quest-pilot.md) | Mistral-7B FP16, 8K 입력, beam 8, K=64, 32개 프롬프트 | 활성 TOP 8의 첫 1–4스텝 R8 중앙값 47.73%. 페이지 중복으로 줄일 수 있는 논리적 KV 읽기량 | [TOP 8 집계](../results/active_beams/summary.json) · 실행 폴더（`runs/pilot`） · [설정](../configs/pilot.json) |
| [02. vLLM 베이스라인 확정](02-vllm-baseline.md) | Qwen3-4B BF16, vLLM 0.34.0, NarrativeQA 1건, 8K 입력, beam 5, K=64, 32스텝 | HiSparse를 사용한 실행의 페이지·beam 토큰·점수가 GPU-only Quest와 전 스텝 일치. GPU hot buffer 2.77 GiB | [통합 결과](../results/baseline/vllm-quest-integration.json) · 선택 페이지 원본（`runs/baseline/vllm-quest-page-ids.npz`） · [설정](../configs/baseline.json) |
| [03. Context 길이와 KV 메모리 증가](03-context-kv-memory.md) | Qwen3-4B BF16, LongBench v2 24건, 4K–32K 입력, beam 1·5·8, 128스텝 | Beam 5의 4K→32K에서 CPU KV 0.562→4.500 GiB, GPU hot 예약 2.77 GiB 고정, 2–128스텝 중복 H2D 1.90→22.05 MiB/스텝 | [집계](../results/context-memory/summary.json) · 실행 폴더（`runs/context-memory`） · [설정](../configs/context-memory.json) |
| [04. LongBench v2 beam 폭별 품질과 KV 메모리](04-beam-longbench.md) | 16K 입력, 단일 문서 QA 24건, beam 1·5·8 | 정답 beam 1 8/24, beam 5 4/24, beam 8 4/24. GPU hot 예약 0.55→4.43 GiB | [집계](../results/beam-longbench/summary.json) · 실행 폴더（`runs/beam-longbench`） |
| [05. Countdown 검증기와 beam 폭](05-countdown-verifier-beam.md) | 8K 입력, 고정 검증 48건, beam 1·5·8 | 검증 후 정답 19/48→25/48→27/48. GPU hot 예약 0.55→4.43 GiB | [집계](../results/beam-countdown/summary.json) · 실행 폴더（`runs/beam-countdown`） |
| [06. BIRD-SQL Background](06-background-bird.md) | 18건, beam 1·5·8 | 최종 정답 6/18→7/18→8/18. Beam 5에서 R2 70.6%, 중복 hot 1.99 GiB | [집계](../results/background-bird/summary.json) · 실행 폴더（`runs/background-bird`） |
| [07. REPOCOD Background](07-background-repocod.md) | 12건, beam 1·5·8 | 최종 정답 3/12→3/12→3/12. Beam 5에서 R2 68.3%, 중복 hot 2.06 GiB | [집계](../results/background-repocod/summary.json) · 실행 폴더（`runs/background-repocod`） |
| [08. Shared prefix hot buffer A/B](08-shared-prefix-ab.md) | BIRD-SQL 18건, REPOCOD 12건, beam 5 | BIRD-SQL 출력 18/18 일치, KV 피크 −74.5%, 총 H2D −80.7% · REPOCOD 출력 12/12 일치, KV 피크 −66.1%, 총 H2D −88.0% | [집계](../results/shared-prefix-ab/summary.json) · 실행 폴더（`runs/shared-prefix-ab`） |
| [09. 생성 KV 페이지 공유 A/B/C](09-shared-generated-abc.md) | BIRD-SQL 18건, REPOCOD 12건, beam 5 | BIRD-SQL 출력 18/18 일치, B→C 생성 KV 피크 45.0→42.2 MiB · REPOCOD 출력 12/12 일치, B→C 생성 KV 피크 163.1→86.1 MiB. B/C H2D 전 스텝 일치 | [집계](../results/shared-generated-abc/summary.json) · 실행 폴더（`runs/shared-generated-abc`） |
| [10. LongBench 자기평가 step beam](10-self-eval-longbench.md) | Qwen3-4B BF16, 16K, 24건, step beam 5 | 정답 greedy 8/24, step log-prob 5/24, 자기평가 5/24 | [집계](../results/self-eval-longbench/summary.json) · 실행 폴더（`runs/self-eval-longbench`） |
| [11. LongBench 학습된 PRM 재평가](11-prm-longbench.md) | GenPRM-1.5B, 기존 16K·24문항 완료 후보 고정 | step log-prob pool 5/24, 자기평가 pool 5/24; greedy 8/24 | [집계](../results/prm-longbench/summary.json) · 실행 폴더（`runs/prm-longbench`） |
| [12. Temperature 증가 4문항 파일럿](12-temperature-longbench.md) | 후보 T=0.7→1.0, PRM 분석 T=0·0.7 | 자기평가 1/4→1/4, 새 자기평가 pool PRM(T=0.7) 1/4 | [집계](../results/temperature-longbench/summary.json) · 원본（`runs/temperature-longbench`） |
| [13. Countdown·BIRD 대규모 A/B/C](13-large-countdown-bird.md) | Countdown 1,024·BIRD dev, beam 1·5·8 및 A/B/C | 평가 완료; 후보/EOS 일치 5116/5116, 95% CI·반복 지연 포함 | [집계](../results/large-countdown-bird/summary.json) · [발표 자료](../assets/large-countdown-bird/figures) |

| [14. D/E attention 커널](14-attention-de.md) | Countdown·BIRD 각 2문항, beam 5, 3회 반복과 고정 query 재생 | 직접 페이지 읽기와 query 묶음의 메모리·지연·수치 오차 비교 | 원본（`runs/attention-de`） |

| [15. D/E 임시 메모리 최적화](15-attention-de-compact.md) | 동일 4문항과 고정 query 재생 | 페이지 점수·주소표 작업 공간, attention 피크·지연 및 출력 일치 비교 | 원본（`runs/attention-de-compact`） |

| [16. 전체 A–E 평가](16-large-countdown-bird-de.md) | D/E 5,116건, 새 A–E 반복 지연 1,440회 | 전체 품질·KV·전송·출력 일치·지연 및 95% CI | 원본（`runs/large-countdown-bird-de`） |

| [17. Shared KV·Attention 통합 연구 보고서](17-shared-kv-attention-research.md) | 주 비교 beam 4; Background·지연 1·2·4·8 | Beam 4 A–E 전체 평가 완료; 품질·KV·전송·지연 | 현재 실행（`runs/beam4-abcde`） · [beam 5 보관본](17-shared-kv-attention-research-beam5.md) |

| [19. Beam 4 전체 A–E 평가](19-beam4-abcde.md) | B–E 10,232건, 새 A–E 반복 지연 1,800회 | 전체 품질·KV·전송·출력 일치·지연 및 95% CI | 원본（`runs/beam4-abcde`） |

## 다음 실험에서 먼저 볼 곳

- **Context 길이와 KV 메모리**는 02의 [통합 검증과 재현 명령](02-vllm-baseline.md#vllm-통합-검증-완료)에서 시작한다. GPU hot 예약량, CPU prefix 점유량, CPU→GPU 전송량을 비교 기준으로 가져간다.
- **활성 beam의 top-K 공유율**은 01의 [활성 TOP 8 집계와 지표 정의](01-quest-pilot.md#활성-top-8-전체의-kv-페이지-공유)를 사용한다. 02의 선택 페이지 원본은 새 vLLM 환경의 첫 8K 입력 기록이다.

새 실험 보고서는 이 폴더에 순번과 실험 이름을 붙여 저장한다. 각 보고서에는 실험 질문, 모델·데이터·설정, 핵심 결과와 해석 범위, 재현 명령, 선행 보고서와 원본 결과 링크를 적는다. 이 색인에는 한 줄 요약을 추가한다. 실험 로그와 원본 측정값은 해당 runs/ 실행 폴더에서 찾을 수 있다.

[프로젝트 목표와 실험 순서](../PROJECT_OVERVIEW.md#3-실험-계획)

| [18. Background beam 1·2·4·8](18-background-beam-1248.md) | Countdown 1,024·BIRD 1,534문항; A baseline | Beam 1·8 재사용, 2·4 추가 완료; 정확도·KV·중복·전송 비교 | [집계](../results/background-beam-1248/summary.json) · 원본（`runs/background-beam-1248`） |
