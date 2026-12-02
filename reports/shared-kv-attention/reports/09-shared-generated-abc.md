# 생성 KV 페이지 공유 A/B/C

[보고서 색인](README.md) · [입력 prefix A/B](08-shared-prefix-ab.md) · [BIRD-SQL](06-background-bird.md) · [REPOCOD](07-background-repocod.md)

Qwen3-4B BF16·Quest·HiSparse에서 beam 5를 고정했다. 약 8K 입력의 기존 BIRD-SQL 18문항과 REPOCOD 12문항에 대해 C를 실행하고, [실험 08](08-shared-prefix-ab.md)의 동일 입력 A/B 원본을 대조했다. 각 벤치마크에서 실제 페이지가 공유되는 한 문항은 A/B/C를 새로 실행해 수치 정확성도 확인했다.

- **A**는 beam별 입력 prefix GPU hot buffer와 생성 KV를 사용한다.
- **B**는 입력 prefix hot buffer를 요청·레이어·KV head별로 한 벌 보관한다.
- **C**는 B 위에 생성 KV 공유를 추가한다. 각 스텝의 가지치기 이후 모든 활성 beam에 공통으로 남은 경로를 확인한다. 공통 경로의 완성 페이지는 살아남은 부모에서 복사해 GPU에 한 벌만 유지한다. Quest가 이 페이지를 선택하면 공용 위치에서 읽는다. 현재 tail과 아직 공유할 수 없는 경로는 beam별 저장을 유지한다.

## 출력 검증

| 벤치마크 | 최종 후보·EOS | 채점 출력 | 선택 페이지·활성 경로 | 정답 수 A / B / C | B/C 스텝별 H2D 일치 |
| --- | --- | --- | --- | --- | --- |
| BIRD-SQL | 18/18 | 18/18 | 18/18 | 7 / 7 / 7 (총 18건) | 18/18 |
| REPOCOD | 12/12 | 12/12 | 12/12 | 3 / 3 / 3 (총 12건) | 12/12 |

비트 단위 스모크는 BIRD-SQL 125스텝에서 7페이지, REPOCOD 155스텝에서 9페이지를 실제로 공유했다. 세 경로의 prefill logits, 스텝별 attention 출력과 logits 해시, 선택 페이지와 후보 점수가 일치했다. 전체 실행에서도 후보 누적 log-prob 최대 절대 오차는 0이었다. 활성 경로를 원본 토큰·부모 인덱스에서 다시 만들고, 그 공통 경로의 완성 페이지 수와 실제 저장 바이트가 일치하는지 별도로 검증했다.

## GPU KV 메모리

| 벤치마크 | 지표 | A | B | C |
| --- | --- | --- | --- | --- |
| BIRD-SQL | GPU KV 할당 피크 | 2.813 GiB | 1.169 GiB | 1.166 GiB |
| BIRD-SQL | GPU KV 유효 점유 피크 | 2.600 GiB | 0.663 GiB | 0.657 GiB |
| BIRD-SQL | 생성 KV 할당 피크 | 45.000 MiB | 45.000 MiB | 42.188 MiB |
| BIRD-SQL | 전체 CUDA 텐서 할당 피크 증가 | 3.564 GiB | 1.847 GiB | 1.847 GiB |
| REPOCOD | GPU KV 할당 피크 | 2.928 GiB | 1.246 GiB | 1.185 GiB |
| REPOCOD | GPU KV 유효 점유 피크 | 2.867 GiB | 0.973 GiB | 0.901 GiB |
| REPOCOD | 생성 KV 할당 피크 | 163.125 MiB | 163.125 MiB | 86.133 MiB |
| REPOCOD | 전체 CUDA 텐서 할당 피크 증가 | 3.552 GiB | 1.814 GiB | 1.814 GiB |

문항별 최대치의 중앙값이다. GPU KV 할당 피크는 input hot buffer 예약과 생성 KV 최대치를 합산한다. 유효 점유 피크는 유효 prefix 행과 생성 KV가 같은 시점에 차지한 바이트의 최대값이다. 가중치, 인덱스·메타데이터, 페이지 승격 중의 임시 복사와 attention 작업 공간은 KV 지표에서 분리했다. 전체 CUDA 텐서 할당 피크 증가는 prefill부터 decode까지 PyTorch의 최대 할당량에서 실행 전 할당량을 뺀 값이다.

| 벤치마크 | 공유가 생긴 문항 | 문항당 공유 페이지 중앙값 / 최대 | 같은 스텝의 최대 절감 중앙값 / 최대 | 문항별 할당 피크 감소 중앙값 |
| --- | --- | --- | --- | --- |
| BIRD-SQL | 13/18 | 2 / 7 | 18 / 63 MiB | 6.33 MiB |
| REPOCOD | 8/12 | 2 / 11 | 18 / 99 MiB | 4.22 MiB |

beam 5에서는 생성 페이지 하나를 공유할 때 BF16 KV가 **9 MiB** 줄어든다. 승격이 늦게 발생하면 같은 시점의 절감량과 실행 전체의 피크 감소량이 달라진다. 구성별 피크 중앙값은 A/B/C의 메모리 분포를, 문항별 피크 감소 중앙값은 같은 입력에서 얻는 전형적인 절감량을 보여준다.

## CPU→GPU 전송량

| 벤치마크 | A 전체 | B 전체 | C 전체 | A→C 감소율 |
| --- | --- | --- | --- | --- |
| BIRD-SQL | 56.929 GiB | 10.987 GiB | 10.987 GiB | 80.7% |
| REPOCOD | 76.683 GiB | 9.223 GiB | 9.223 GiB | 88.0% |

B와 C는 입력 prefix에 같은 HiSparse residency 경로를 사용하며, 생성 KV는 양쪽 모두 GPU에 유지된다. 따라서 이 실험에서 C의 생성 페이지 공유는 GPU KV를 절약했고 B/C의 CPU→GPU 전송은 스텝별로 동일했다.

![생성 KV 피크와 CPU→GPU 전송](../assets/shared-generated-abc/shared-generated-abc.png)

## 설정과 재현

- NVIDIA RTX PRO 4000 Blackwell 1장, CUDA 13.0, vLLM 0.34.0, 모델 revision `1cfa9a7208912126459214e8b04321603b3df60c`, upstream commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`. 출력 상한은 BIRD-SQL 192토큰, REPOCOD 256토큰이다.
- BIRD-SQL과 REPOCOD의 기존 준비 입력 및 A/B 원본이 필요하다. [실험 08 재현 절차](08-shared-prefix-ab.md#설정-및-재현)

```bash
source configs/env.sh
bash src/run_shared_prefix_ab.sh smoke --generated
bash src/run_shared_prefix_ab.sh full --generated
bash src/run_shared_prefix_ab.sh score --generated
.venv/bin/python src/summarize_shared_generated_abc.py
```

- [실험 설정](../configs/shared-generated-abc.json) · [모델·GPU 기록](../results/shared-generated-abc/cases/setup.json) · [패키지 기록](../results/shared-generated-abc/cases/packages.lock)
- [스모크 집계](../results/shared-generated-abc/smoke-parity.json) · [문항별 비교](../results/shared-generated-abc/summary.json)
- 재현 시 스모크 원본, 문항별 실행 기록, 실행 로그는 `runs/shared-generated-abc/` 아래에 생성된다.
