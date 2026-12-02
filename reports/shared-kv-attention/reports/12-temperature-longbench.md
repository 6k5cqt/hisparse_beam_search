# LongBench: temperature를 높인 4문항 파일럿

[보고서 색인](README.md) · [자기평가 선행 실험](10-self-eval-longbench.md) · [PRM 선행 실험](11-prm-longbench.md)

## 설정

- 기존 순서의 첫 4문항(00–03), 16,384 입력 토큰, 최대 128 출력 토큰, seed 42를 고정했다. 문항을 정답 여부로 다시 고르지 않았다.
- 후보 생성 temperature 0.7→1.0, top-p 0.9 유지. 부모별 첫 후보 greedy, 나머지만 sampling. 처음 10개, 이후 부모별 2개, beam 최대 5를 유지했다.
- 기존 0.7 실행의 첫 4문항을 비교 기준으로 재사용했다. Qwen3-4B, Quest/HiSparse, prompt, 모델·데이터 revision, 단계 경계와 점수 집계는 그대로다.
- 자기평가는 원본 Yes/No logits의 평균 log P(Yes)를 계속 사용한다. 점수 계산에 temperature를 곱하거나 나누지 않았다.
- PRM은 새 완료 후보의 각 단계를 GenPRM-1.5B로 재평가했다. 분석 생성 T=0 및 T=0.7을 모두 실행해 후보 생성 변경과 PRM 분석 변경의 효과를 나눴다. 분석 top-p=0.9, 최대 512토큰, 최종 Yes/No log-prob 추출은 원본 분포를 유지했다.
- PRM은 온라인 가지치기가 아닌 완료 후보 재평가다. 두 후보 pool은 합치지 않았다. 정답 라벨은 최종 채점에만 사용했다.

## 최종 선택 정답 수

| 선택 방식 | 후보 T=0.7, 기존 조건 | 후보 T=1.0 |
| --- | --- | --- |
| Step log-prob | 0/4 | 0/4 |
| 자기평가 | 1/4 | 1/4 |
| PRM 분석 T=0, log-prob pool | 0/4 | 1/4 |
| PRM 분석 T=0, 자기평가 pool | 1/4 | 1/4 |
| PRM 분석 T=0.7, log-prob pool | 미실행 | 0/4 |
| PRM 분석 T=0.7, 자기평가 pool | 미실행 | 1/4 |

## 후보 중 정답 존재

| 후보 pool | T=0.7 | T=1.0 |
| --- | --- | --- |
| step_logprob | 1/4 | 1/4 |
| self_eval | 1/4 | 1/4 |

문항별 초기 고유 토큰 후보 수의 합계는 20→29개로 증가했다. 그러나 정답 후보를 포함하는 문항 수는 두 pool 모두 1/4로 같았다. 선택지 수준의 정답 범위는 넓어지지 않았다.
PRM은 새 log-prob pool에서 분석 T=0일 때 0/4→1/4로 한 건 개선됐으나, 분석 T=0.7에서는 0/4였다. 자기평가와 해당 pool의 PRM은 최종 정답이 모두 1/4로 같았다. 4문항의 탐색적 관찰이며 일반적인 온도 효과로 해석하지 않는다.

실행 후 라벨로 확인한 후보 존재율이며 실제 탐색에는 사용하지 않았다. PRM은 같은 pool을 재평가하므로 분석 temperature를 바꿔도 후보 존재율 자체는 바뀌지 않는다.

## 문항별 선택

| 문항 | 정답 | 자기평가 T=0.7 | 자기평가 T=1.0 | 새 pool PRM 분석 T=0 | 새 pool PRM 분석 T=0.7 |
| --- | --- | --- | --- | --- | --- |
| 00 | D | A (X) | A (X) | A (X) | A (X) |
| 01 | C | B (X) | B (X) | B (X) | B (X) |
| 02 | D | D (O) | D (O) | D (O) | D (O) |
| 03 | C | A (X) | A (X) | A (X) | A (X) |

## 검증·해석 범위

- 원본과 새 실행의 문항·입력 해시가 일치하고, 두 선택 방식의 최초 후보 집합도 각 문항에서 같음을 확인했다. PRM 입력 소스 해시도 검증했다.
- 4문항·seed 하나의 탐색적 확인이다. 정확도 1건 차이가 25%p이므로 일반적인 향상·저하나 최적 temperature를 결정할 수 없다.
- 기존 생성은 재사용했으며 새 후보 생성은 실행했다. PRM 분석 temperature를 높인 결과에는 평가 자체의 sampling 변동도 포함된다.
- 후보 수와 토큰 수가 달라질 수 있어 총 연산량을 동일하게 맞춘 비교는 아니다. PRM 분석 한도와 수학 모델의 문서 QA 전이 한계도 유지된다.

## 재현 명령과 원본

기존 default 컨테이너의 /workspace/Develop/aisys_team에서 실행한다.

```bash
source configs/env.sh
bash src/run_temperature_longbench.sh
.venv-quest/bin/python src/summarize_temperature_longbench.py
```

- [고정 실행 계획](../results/temperature-longbench/plan.json) · [집계](../results/temperature-longbench/summary.json)
- [생성 설정](../configs/temperature-longbench-generation.json) · 생성 원본·환경·코드 스냅샷（`runs/temperature-longbench/generation/cases`）
- PRM 분석 T=0（`runs/temperature-longbench/prm-control/cases`） · PRM 분석 T=0.7（`runs/temperature-longbench/prm-raised/cases`）
- 생성 로그（`runs/temperature-longbench/generation.log`） · PRM T=0 로그（`runs/temperature-longbench/prm-control.log`） · PRM T=0.7 로그（`runs/temperature-longbench/prm-raised.log`）
