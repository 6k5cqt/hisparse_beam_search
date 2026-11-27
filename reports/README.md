# 실험 보고서

| 보고서 | 실험 조건 | 확인한 결과 | 원본과 설정 |
| --- | --- | --- | --- |
| [01. Quest 페이지 중복률 파일럿](01-quest-pilot.md) | Mistral-7B FP16, 8K 입력, beam 8, K=64, 32개 프롬프트 | 활성 TOP 8의 첫 1–4스텝 R8 중앙값 47.73%. 페이지 중복으로 줄일 수 있는 논리적 KV 읽기량 | [TOP 8 집계](../runs/active_beams/summary.json) · [실행 폴더](../runs/pilot/) · [설정](../configs/pilot.json) |
| [02. vLLM 베이스라인 확정](02-vllm-baseline.md) | Qwen3-4B BF16, vLLM 0.34.0, NarrativeQA 1건, 8K 입력, beam 5, K=64, 32스텝 | HiSparse를 사용한 실행의 페이지·beam 토큰·점수가 GPU-only Quest와 전 스텝 일치. GPU hot buffer 2.77 GiB | [통합 결과](../runs/baseline/vllm-quest-integration-summary.json) · 선택 페이지 원본 (재현 시 `runs/baseline/vllm-quest-page-ids.npz` 생성) · [설정](../configs/baseline.json) |
| [03. Context 길이와 KV 메모리 증가](03-context-kv-memory.md) | Qwen3-4B BF16, LongBench v2 24건, 4K–32K 입력, beam 1·5·8, 128스텝 | Beam 5의 4K→32K에서 CPU KV 0.562→4.500 GiB, GPU hot 예약 2.77 GiB 고정, 2–128스텝 중복 H2D 1.90→22.05 MiB/스텝 | [집계](../runs/context-memory/summary.json) · [실행 폴더](../runs/context-memory/) · [설정](../configs/context-memory.json) |
| [04. LongBench v2 beam 폭별 품질과 KV 메모리](04-beam-longbench.md) | 16K 입력, 단일 문서 QA 24건, beam 1·5·8 | 정답 beam 1 8/24, beam 5 4/24, beam 8 4/24. GPU hot 예약 0.55→4.43 GiB | [집계](../runs/beam-longbench/summary.json) · [실행 폴더](../runs/beam-longbench/) |
| [05. Countdown 검증기와 beam 폭](05-countdown-verifier-beam.md) | 8K 입력, 고정 검증 48건, beam 1·5·8 | 검증 후 정답 19/48→25/48→27/48. GPU hot 예약 0.55→4.43 GiB | [집계](../runs/beam-countdown/summary.json) · [실행 폴더](../runs/beam-countdown/) |
| [06. BIRD-SQL Background](06-background-bird.md) | 18건, beam 1·5·8 | 최종 정답 6/18→7/18→8/18. Beam 5에서 R2 70.6%, 중복 hot 1.99 GiB | [집계](../runs/background-bird/summary.json) · [실행 폴더](../runs/background-bird/) |
| [07. REPOCOD Background](07-background-repocod.md) | 12건, beam 1·5·8 | 최종 정답 3/12→3/12→3/12. Beam 5에서 R2 68.3%, 중복 hot 2.06 GiB | [집계](../runs/background-repocod/summary.json) · [실행 폴더](../runs/background-repocod/) |
| [08. Shared prefix hot buffer A/B](08-shared-prefix-ab.md) | BIRD-SQL 18건, REPOCOD 12건, beam 5 | BIRD-SQL 출력 18/18 일치, KV 피크 −74.5%, 총 H2D −80.7% · REPOCOD 출력 12/12 일치, KV 피크 −66.1%, 총 H2D −88.0% | [집계](../runs/shared-prefix-ab/summary.json) · [실행 폴더](../runs/shared-prefix-ab/) |
| [09. 생성 KV 페이지 공유 A/B/C](09-shared-generated-abc.md) | BIRD-SQL 18건, REPOCOD 12건, beam 5 | BIRD-SQL 출력 18/18 일치, B→C 생성 KV 피크 45.0→42.2 MiB · REPOCOD 출력 12/12 일치, B→C 생성 KV 피크 163.1→86.1 MiB. B/C H2D 전 스텝 일치 | [집계](../runs/shared-generated-abc/summary.json) · [실행 폴더](../runs/shared-generated-abc/) |

## 다음 실험에서 먼저 볼 곳

- **Context 길이와 KV 메모리**는 02의 [통합 검증과 재현 명령](02-vllm-baseline.md#vllm-통합-검증-완료)에서 시작한다. GPU hot 예약량, CPU prefix 점유량, CPU→GPU 전송량을 비교 기준으로 가져간다.
- **활성 beam의 top-K 공유율**은 01의 [활성 TOP 8 집계와 지표 정의](01-quest-pilot.md#활성-top-8-전체의-kv-페이지-공유)를 사용한다. 02의 선택 페이지 원본은 새 vLLM 환경의 첫 8K 입력 기록이다.

새 실험 보고서는 이 폴더에 순번과 실험 이름을 붙여 저장한다. 각 보고서에는 실험 질문, 모델·데이터·설정, 핵심 결과와 해석 범위, 재현 명령, 선행 보고서와 원본 결과 링크를 적는다. 이 색인에는 한 줄 요약을 추가한다. 실험 로그와 원본 측정값은 해당 runs/ 실행 폴더에서 찾을 수 있다.

[프로젝트 목표와 실험 순서](../PROJECT_OVERVIEW.md#3-실험-계획)
