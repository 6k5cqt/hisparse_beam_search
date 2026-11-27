# Shared prefix hot buffer A/B

[보고서 색인](README.md) · [vLLM 기준선](02-vllm-baseline.md) · [BIRD-SQL Background](06-background-bird.md) · [REPOCOD Background](07-background-repocod.md)

Qwen3-4B BF16, beam 5, Quest K=64를 고정하고 BIRD-SQL 18문항과 REPOCOD 12문항에서 이전 Background 실험의 정확히 같은 입력 토큰으로 A와 B를 다시 실행했다.

- **A**는 기존 beam·레이어·KV head별 252페이지 GPU hot buffer를 사용한다.
- **B**는 요청·레이어·KV head별로 입력 prefix 페이지당 한 슬롯의 공용 용량을 예약한다. 각 스텝의 beam별 Quest 선택을 KV head별로 합친 뒤 기존 HiSparseRuntime이 미스 행을 한 번씩 올린다. 최초 접근 시에만 복사하며 8K 입력이면 최대 512페이지까지 한 벌을 유지한다. 모든 beam이 고른 경우와 일부 beam만 고른 경우에 모두 재사용한다. 생성 suffix와 현재 tail은 기존처럼 beam별이다. 16토큰 정렬 입력과 최대 512 prefix 페이지를 지원한다.

## 출력과 KV 선택

| 벤치마크 | 모델 1위 토큰·EOS | 전체 후보 순서·토큰·EOS | 채점에 제출한 출력 | 선택 페이지·활성 경로 | 최종 정답 A → B |
| --- | --- | --- | --- | --- | --- |
| BIRD-SQL | 18/18 | 18/18 | 18/18 | 18/18 | 7 → 7 / 18 |
| REPOCOD | 12/12 | 12/12 | 12/12 | 12/12 | 3 → 3 / 12 |

스모크는 벤치마크별 첫 문항을 최대 32스텝으로 실행했다. A 세 번과 B 한 번에서 prefill logits, 레이어별 decode attention 출력, decode logits의 바이트 해시까지 일치했다. 본실험은 기존 출력 상한과 EOS 조건으로 문항당 A/B를 한 번씩 실행하고 순서를 번갈아 적용했다. 모든 스텝에서 query head별 선택 페이지와 tail, 활성 토큰과 부모 인덱스를 비교했다. 최종 후보 누적 log-prob 최대 절대 오차는 BIRD-SQL 0.0, REPOCOD 0.0였다.

## GPU KV와 CPU→GPU

| 벤치마크 | 지표 | A | B | 감소율 |
| --- | --- | --- | --- | --- |
| BIRD-SQL | Hot buffer 예약 | 2.769 GiB | 1.125 GiB | 59.4% |
| BIRD-SQL | GPU KV 할당 피크 | 2.813 GiB | 1.169 GiB | 58.4% |
| BIRD-SQL | GPU KV 유효 점유 피크 | 2.600 GiB | 0.663 GiB | 74.5% |
| BIRD-SQL | CPU→GPU 전송 합계/문항 | 3.158 GiB | 0.624 GiB | 80.3% |
| BIRD-SQL | 첫 스텝 CPU→GPU 전송 | 1149.555 MiB | 289.527 MiB | 74.8% |
| BIRD-SQL | 첫 스텝 이후 평균 CPU→GPU 전송 | 27.844 MiB/스텝 | 5.199 MiB/스텝 | 81.3% |
| REPOCOD | Hot buffer 예약 | 2.769 GiB | 1.104 GiB | 60.1% |
| REPOCOD | GPU KV 할당 피크 | 2.928 GiB | 1.246 GiB | 57.5% |
| REPOCOD | GPU KV 유효 점유 피크 | 2.867 GiB | 0.973 GiB | 66.1% |
| REPOCOD | CPU→GPU 전송 합계/문항 | 7.744 GiB | 0.810 GiB | 89.5% |
| REPOCOD | 첫 스텝 CPU→GPU 전송 | 1210.711 MiB | 332.723 MiB | 72.5% |
| REPOCOD | 첫 스텝 이후 평균 CPU→GPU 전송 | 32.158 MiB/스텝 | 2.203 MiB/스텝 | 93.1% |

문항별 수치를 구한 뒤 중앙값을 비교했다. GPU KV 할당 피크는 hot 예약과 최대 suffix KV를 합한 값이고, 유효 점유 피크는 유효한 hot 행과 suffix KV가 동시에 점유한 합계의 최대값이다. 인덱스·resolver 메타데이터와 모델 가중치, 임시 연산 텐서는 이 KV 바이트에서 분리했다. A/B의 pinned CPU KV 원본 크기와 Quest 인덱스 크기는 같았다.

전체 입력의 전송량 합계도 별도로 비교했다.

| 벤치마크 | A 전체 전송 (GiB) | B 전체 전송 (GiB) | 감소율 |
| --- | --- | --- | --- |
| BIRD-SQL | 56.929 | 10.987 | 80.7% |
| REPOCOD | 76.683 | 9.223 | 88.0% |

CPU→GPU 수치는 HiSparse compact gather가 요청한 유효 K/V 행만 센다. B의 전체 prefix 용량에서는 row eviction이 없었고 각 prefix 행을 최대 한 번 가져왔다. 관측된 전송 절감에는 동일 스텝의 중복 복사 제거와 이후 스텝에서의 재복사 감소가 함께 들어 있다. 이번 비교는 약 8K 입력에서의 메모리·전송 결과다. 지연과 더 긴 입력에 필요한 공용 용량은 이 실험에서 측정하지 않았다.

![GPU KV 피크와 전송량](../runs/shared-prefix-ab/shared-prefix-ab.png)

## 설정 및 재현

- NVIDIA RTX PRO 4000 Blackwell 1장, vLLM 0.34.0, CUDA 13.0. 모델 revision은 `1cfa9a7208912126459214e8b04321603b3df60c`, vLLM upstream은 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`이다.
- [BIRD-SQL](06-background-bird.md)과 [REPOCOD](07-background-repocod.md)의 `prepare` 단계에서 만든 문항·입력 토큰을 사용한다. 출력 상한은 BIRD 192토큰, REPOCOD 256토큰이다. 후보 선택과 채점은 해당 Background 보고서와 같은 SQLite 실행 투표 및 공식 테스트를 적용했다.

```bash
source configs/env.sh
bash src/run_shared_prefix_ab.sh smoke
bash src/run_shared_prefix_ab.sh full
bash src/run_shared_prefix_ab.sh score
.venv/bin/python src/summarize_shared_prefix_ab.py
```

- [설정](../configs/shared-prefix-ab.json) · [실행 환경](../runs/shared-prefix-ab/cases/setup.json) · [패키지 버전](../runs/shared-prefix-ab/cases/packages.lock)
- [스모크 검증 집계](../runs/shared-prefix-ab/smoke-parity.json) · [문항별 집계](../runs/shared-prefix-ab/summary.json)
- 문항별 원본과 실행 로그는 재현 시 `runs/shared-prefix-ab/cases/`와 `runs/shared-prefix-ab/run.log`에 생성한다.
