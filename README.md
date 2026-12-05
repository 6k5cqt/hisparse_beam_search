# HiSparse beam search

Qwen3-4B BF16의 vLLM·Quest·HiSparse 환경에서 beam search의 KV 저장·전송과 attention 계산을 최적화하는 연구 코드와 실험 결과입니다.

## 전체 A–E 연구 보고서

**현재 주 비교 폭은 beam 4입니다.** [Background · Method · Evaluation 통합 보고서](reports/shared-kv-attention/README.md)에 최신 결과를 정리했습니다.

- Background: Countdown·BIRD의 beam **1·2·4·8** 정확도, KV 메모리, 페이지 중복과 전송량
- Beam 4: A–E 전체 **12,790건**, A의 2,558건 재사용 및 B–E 10,232건 추가 평가
- 지연: beam **1·2·4·8**, A–E 측정 **1,800회**와 워밍업 **600회**
- 검증: A 반복 재현, B/C 후보·EOS·페이지 경로 일치, D/E 실제 query 수치 오차와 출력 차이

실험과 최종 검증은 **2026-12-05 11:32 KST**에 완료됐습니다. 기존 beam 5 결과는 [보관본](reports/shared-kv-attention/reports/17-shared-kv-attention-research-beam5.md)에 유지합니다.

![A·B·C의 KV 저장 공유 구조](reports/shared-kv-attention/assets/research-report/figures/method-overview.png)

| 구성 | 바꾸는 부분 |
| --- | --- |
| A | Beam별 hot buffer와 생성 KV를 갖는 baseline |
| B | 입력 prefix KV 공유 |
| C | B + 모든 생존 beam의 공통 완성 생성 페이지 공유 |
| D | C + 공유 hot buffer에서 prefix KV 직접 읽기 |
| E | C + 같은 KV head의 query를 묶어 읽은 KV 타일 재사용 |

## 결과와 재현

- [Background 1·2·4·8](reports/shared-kv-attention/reports/18-background-beam-1248.md)
- [Beam 4 전체 A–E 평가](reports/shared-kv-attention/reports/19-beam4-abcde.md)
- [보고서 색인](reports/shared-kv-attention/reports/README.md)
- [프로젝트 개요](PROJECT_OVERVIEW.md) · [고정 설정](configs/beam4-abcde.json)
- [품질·시스템 집계](reports/shared-kv-attention/results/beam4-abcde/summary.json)
- [문항별 CSV](reports/shared-kv-attention/results/beam4-abcde/tables/)

실험은 `default` 컨테이너의 `/workspace/Develop/aisys_team`에서 실행했습니다. 모델·데이터·캐시·대규모 원본은 저장소에 포함하지 않으며, 고정 revision·입력 해시·환경과 원본 준비 절차는 전체 보고서를 따릅니다.

```bash
source configs/env.sh
bash src/run_beam4.sh
```

기존 파일럿 보고서와 당시 설정은 재현을 위한 기록으로 보존합니다.
