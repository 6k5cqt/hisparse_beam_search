# LongBench v2: 자기평가 P(Yes) 기반 step-level beam search

[보고서 색인](README.md) · [기존 LongBench 실험](04-beam-longbench.md) · [KV 공유 결과](09-shared-generated-abc.md)

자기평가 정답은 **5/24**로 기존 greedy **8/24**, 같은 후보 생성 규칙의 step log-prob **5/24**와 비교했다. 24문항의 탐색적 비교이며 이 결과만으로 일반적인 향상이나 저하를 확정하지 않는다.

## 정확도와 비용

| 방법 | 정답 | 정답률 | 답 추출 실패 | EOS 종료 | 출력 토큰 중앙값 | 실행 초 중앙값 |
| --- | --- | --- | --- | --- | --- | --- |
| 기존 token beam 1 | 8/24 | 33.3% | 0 | 24 | 75.5 | 5.09 |
| 기존 token beam 5 | 4/24 | 16.7% | 0 | 24 | 75.5 | 13.28 |
| 기존 token beam 8 | 4/24 | 16.7% | 0 | 24 | 73 | 19.17 |
| Step beam / 누적 log-prob | 5/24 | 20.8% | 0 | 24 | 72.5 | 26.56 |
| Step beam / 자기평가 P(Yes) | 5/24 | 20.8% | 0 | 24 | 77.5 | 85.36 |

기존 token beam 수치는 선행 실험 04의 원본 실행에서 가져왔다. 새 step beam 두 구성은 같은 실행에서 비교했다.
새 실행의 문항별 시간에는 최초 문서 prefill이 포함되지 않으며, 두 방법이 문서 prefill을 한 번 공유한다.
기존 시간에는 prefill과 계측이 포함되어 있어 기존/새 실행 시간의 직접 배율 비교는 하지 않는다.

- 기존 token beam 1 대비: 새로 맞힌 문항 0건, 새로 틀린 문항 3건, 차이 -12.5%p, exact McNemar p=0.2500.
- 기존 token beam 5 대비: 새로 맞힌 문항 1건, 새로 틀린 문항 0건, 차이 +4.2%p, exact McNemar p=1.0000.
- Step beam / 누적 log-prob 대비: 새로 맞힌 문항 1건, 새로 틀린 문항 1건, 차이 +0.0%p, exact McNemar p=1.0000.

| Step beam 선택 기준 | 생성 forward 토큰 중앙값 | 평가 forward 토큰 중앙값 | 평가 초 중앙값 | 생성된 완료 후보 중 정답 존재 |
| --- | --- | --- | --- | --- |
| Step beam / 누적 log-prob | 739 | 0 | 0.00 | 9/24 |
| Step beam / 자기평가 P(Yes) | 750 | 1584 | 58.78 | 9/24 |

완료 후보의 정답 존재 여부는 실행 후 라벨로 분석한 탐색 상한 지표다. 실제 선택에는 사용하지 않았다.
두 방법은 생성 규칙과 최대 경로 길이가 같지만 생존 경로와 총 생성 토큰 수가 달라지며,
자기평가는 추가 연산을 사용한다. 동일 총 연산량이나 동일 지연 예산 비교는 아니다.

## 자기평가 점수 분포

| 후보 구분 | 고유 후보 수 | 최소 P(Yes) | 중앙값 | 최대 | P(Yes) ≥ 0.99 |
| --- | --- | --- | --- | --- | --- |
| all_unique_steps | 652 | 0.000431 | 0.999999 | 1.000000 | 91.0% |
| correct_completed | 30 | 0.977023 | 1.000000 | 1.000000 | 96.7% |
| wrong_completed | 90 | 0.962673 | 1.000000 | 1.000000 | 98.9% |

동일 토큰열·평가 이력의 후보가 여러 라운드에 남으면 한 번만 센다.
완료 후보는 동일 완료 토큰열을 문항별 한 번만 세며, 정오는 최종 객관식 답으로만 나눈 것이다. 중간 단계의 정답 라벨은 없다.
이 표는 점수 포화 여부를 살피는 진단으로, 확률 보정 성능 측정은 아니다.

## 고정 설정

- Qwen3-4B BF16, thinking 비활성화. 모델 revision `1cfa9a7208912126459214e8b04321603b3df60c`.
- GPU: NVIDIA RTX PRO 4000 Blackwell, CUDA 13.0, PyTorch 2.14.0+cu130, vLLM 0.34.0.
  vLLM upstream commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`.
- LongBench v2의 기존 단일 문서 QA 24건, dataset revision `2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9`.
  기존 16,384토큰 입력 배열을 변경 없이 재사용하고 문항별 SHA-256을 확인했다.
  긴 문서의 앞부분만 남긴 기존 절단 조건도 그대로다.
- 기존 prompt의 짧은 설명/답 형식, 경로당 최대 128개 출력 토큰, EOS 허용 조건을 유지했다.
  별도 긴 추론용 prompt나 thinking 모드를 추가하지 않았다.
- Quest 16토큰 페이지, query head당 K=64와 vLLM HiSparseRuntime을 유지했다.
- 최대 beam 폭 5. 동일 토큰열과 종료 상태의 중복 후보를 제거하므로 실제 활성 경로는 5개보다 적을 수 있다. 최초 10개 후보, 이후 생존 parent당 2개 후보.
  parent별 첫 후보는 greedy, 나머지는 temperature 0.7, top-p 0.9로 생성했다.
  seed는 기본 42와 문항 index, depth, child index, parent 토큰의 SHA-256으로 결정했다.
  동일 parent에서는 방법에 상관없이 같은 후보가 나오며 24문항 모두 첫 후보 집합이 일치했다.
- 단계는 최소 4토큰 이후 문장 종결/개행에서 끊고, 경계를 만나지 못하면 최대 32토큰에서 끊었다.
  이는 문장 기준 휴리스틱이며 의미적으로 완전한 추론 단계 분리를 보장하지 않는다.
- `step_logprob`: 생성 토큰의 누적 원본 log-prob로 가지치기.
- `self_eval`: 각 단계 뒤 평가용 user turn을 붙이고 동일 모델의 Yes/No logit 두 개를
  softmax한 P(Yes)를 구했다. 각 단계를 동일하게 가중한 평균 log P(Yes)로 가지치기했다.
  평균 log P(Yes)는 `-softplus(no_logit - yes_logit)`로 직접 계산해, 표시용 확률이 1로 반올림되어도 점수의 차이를 유지했다.
  완료 경로는 추가 생성 없이 다음 라운드의 후보에 유지하고 최종 동일 기준으로 선택했다.
- 평가 질문: `Is the last step correct and useful for solving the problem, based on the document? Answer Yes or No.`
- Yes/No는 각각 단일 토큰인지 확인했다. 실제 ID와 전체 평가 토큰열은 setup.json에 보존했다.
  평가 토큰은 경로의 128토큰 제한에는 포함하지 않고 추가 연산량으로 별도 기록했다.
  P(Yes)는 정답 확률로 보정된 값이 아니다.
- 정답 라벨은 worker에 전달하지 않았다. 추론 완료 후 기존 답 추출 함수로만 채점했다.
  설정은 전체 실행 전에 고정했으며 이 24문항으로 prompt나 점수 가중치를 탐색하지 않았다.

## 구현 검증과 해석 범위

- Smoke에서 기존 greedy의 전체 생성 토큰열을 선행 실험과 대조했다.
- 평가 후 생성 KV 상태로 복구하고 다음 토큰 logit을 재계산해 오염 여부를 확인했다.
- 표시 확률이 모두 1로 반올림되는 logit 차이 20과 21에서도 로그 점수의 순서가 유지되는지 확인했다.
- 확률을 반올림한 뒤 log를 취하던 개발 실행은 중단해 `development-rounded-probabilities/`에 보존했으며, 최종 집계에서 제외했다.
- 평가 prompt는 별도 가지에만 붙이며 생성 경로에 남기지 않는다.
- 후보는 순차 처리하고 prefix hot buffer 한 벌을 재사용했다.
  이 실험은 정확도 확인을 위한 실행이며, 병렬 beam의 KV 중복이나 공유 버퍼 절감 실측이 아니다.
- 기본 모델과 평가 모델의 가중치는 동일하고 평가용 학습은 하지 않았다.
  평가 능력 부족, 자기 오류 반복, 단계 경계와 점수 누적 방식의 영향은 추가 분리 실험이 필요하다.
- 현재 prompt는 최대 세 문장 설명을 요구하고 thinking을 끈 조건이다.
  충분한 긴 추론을 유도하는 별도 step-search 설정 전체에 대한 결론으로 확장할 수 없다.

## 문항별 결과

| 문항 | 정답 | 기존 greedy 정오 | Step log-prob | Self-eval |
| --- | --- | --- | --- | --- |
| 00 | D | X | A (X) | A (X) |
| 01 | C | X | B (X) | B (X) |
| 02 | D | O | A (X) | D (O) |
| 03 | C | X | A (X) | A (X) |
| 04 | A | X | C (X) | C (X) |
| 05 | B | O | A (X) | A (X) |
| 06 | A | X | D (X) | D (X) |
| 07 | C | X | D (X) | D (X) |
| 08 | C | X | A (X) | A (X) |
| 09 | D | O | D (O) | C (X) |
| 10 | C | X | A (X) | A (X) |
| 11 | A | X | D (X) | D (X) |
| 12 | A | X | C (X) | C (X) |
| 13 | C | X | B (X) | B (X) |
| 14 | C | O | C (O) | C (O) |
| 15 | D | O | D (O) | D (O) |
| 16 | D | X | A (X) | A (X) |
| 17 | C | X | D (X) | D (X) |
| 18 | B | X | D (X) | D (X) |
| 19 | B | O | B (O) | B (O) |
| 20 | D | O | A (X) | A (X) |
| 21 | C | X | D (X) | D (X) |
| 22 | D | X | C (X) | B (X) |
| 23 | D | O | D (O) | D (O) |

## 재현 명령과 원본

기존 default 컨테이너의 /workspace/Develop/aisys_team에서 실행한다.

```bash
source configs/env.sh
bash src/run_self_eval_longbench.sh --smoke
bash src/run_self_eval_longbench.sh > runs/self-eval-longbench/run.log 2>&1
.venv-quest/bin/python src/summarize_self_eval_longbench.py
```

- [실험 설정](../configs/self-eval-longbench.json) · [드라이버](../src/self_eval_longbench.py)
- [실행 환경](../results/self-eval-longbench/cases/setup.json) · [실행 설정](../results/self-eval-longbench/cases/execution.json) · [패키지 버전](../results/self-eval-longbench/cases/packages.lock)
- 문항별 전체 후보와 점수（`runs/self-eval-longbench/cases`） · [집계](../results/self-eval-longbench/summary.json)
- [Smoke 검증](../results/self-eval-longbench/smoke/00.json) · 실행 로그（`runs/self-eval-longbench/run.log`）
- [실행 코드 스냅샷](../results/self-eval-longbench/cases/source.py) · [설정 스냅샷](../results/self-eval-longbench/cases/plan.json)
