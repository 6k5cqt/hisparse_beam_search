# D/E attention 커널 파일럿

D는 공유 hot buffer에서 prefix KV를 직접 읽는 Triton attention이다. E는 같은 KV head의 여러 beam 및 GQA query head를 한 타일로 묶어 prefix K/V 읽기를 재사용한다. 두 구성 모두 C의 생성 KV 공유를 사용한다.

Qwen3-4B BF16, seed 42, RTX PRO 4000 Blackwell, Quest 페이지 16토큰·query head당 63개 과거 페이지와 tail, beam 5. 이전 대규모 평가에서 고정한 Countdown·BIRD 입력의 0·1번 문항을 각각 사용했다. 각 구성은 워밍업 1회와 측정 3회를 수행했다. 기존 최대 생성 길이와 EOS 조건을 사용했다. 순서는 정방향과 역방향을 번갈아 적용했다. 표본은 각 과제 2문항이다.

| 과제 | 구성 | decode 중앙값 초 | C 대비 paired speedup 중앙값 | 1위 토큰/EOS 일치 | 전체 후보 일치 |
|---|---|---:|---:|---:|---:|
| countdown | B | 1.423 | 1.000× | 6/6 | 6/6 |
| countdown | C | 1.423 | 1.000× | 6/6 | 6/6 |
| countdown | D | 1.172 | 1.217× | 6/6 | 3/6 |
| countdown | E | 1.113 | 1.276× | 6/6 | 0/6 |
| bird | B | 5.596 | 1.001× | 6/6 | 6/6 |
| bird | C | 5.606 | 1.000× | 6/6 | 6/6 |
| bird | D | 3.363 | 1.652× | 6/6 | 0/6 |
| bird | E | 3.252 | 1.711× | 6/6 | 0/6 |

동일 문항의 반복 실행을 포함한 일치 건수다. 1위는 누적 모델 점수 기준이다. Countdown 검증기와 BIRD 실행 voting으로 선택한 최종 답의 품질은 이 파일럿에서 평가하지 않았다. 수치 오차가 beam 경로와 생성 길이에 영향을 줄 수 있으므로, 출력이 다른 실행의 전체 decode speedup에는 작업량 차이도 포함된다.

실제 각 과제 0번 문항의 첫 세 decode 스텝·첫 레이어에서 query와 생성 KV를 고정하여 C/D/E를 재생했다. 선택·HiSparse 주소 처리·attention을 포함하고, 각 호출을 워밍업 3회 후 10회 측정했다. 캐시를 가열한 조건이다. 아래 추가 메모리 피크는 해당 호출 중 allocator 할당 증가량이다.

| 과제 | step | 구성 | 호출 중앙값 ms | 추가 피크 MiB | 최대 절대 오차 | 오차 기준 통과 |
|---|---:|---|---:|---:|---:|---|
| bird | 0 | C | 1.642 | 120.10 | 0.000000 | True |
| bird | 0 | D | 1.251 | 129.40 | 0.000977 | True |
| bird | 0 | E | 1.171 | 129.40 | 0.000977 | True |
| bird | 1 | C | 1.375 | 120.44 | 0.000000 | True |
| bird | 1 | D | 1.234 | 129.40 | 0.000977 | True |
| bird | 1 | E | 1.154 | 129.40 | 0.000488 | True |
| bird | 2 | C | 1.375 | 120.34 | 0.000000 | True |
| bird | 2 | D | 1.225 | 129.94 | 0.000977 | True |
| bird | 2 | E | 1.147 | 129.94 | 0.000977 | True |
| countdown | 0 | C | 1.551 | 120.11 | 0.000000 | True |
| countdown | 0 | D | 1.247 | 130.16 | 0.000488 | True |
| countdown | 0 | E | 1.161 | 130.16 | 0.000488 | True |
| countdown | 1 | C | 1.384 | 120.23 | 0.000000 | True |
| countdown | 1 | D | 1.274 | 130.16 | 0.000977 | True |
| countdown | 1 | E | 1.189 | 130.16 | 0.000977 | True |
| countdown | 2 | C | 1.395 | 120.34 | 0.000000 | True |
| countdown | 2 | D | 1.290 | 130.16 | 0.000977 | True |
| countdown | 2 | E | 1.195 | 130.16 | 0.000977 | True |

합성 query 검증 18개 조건은 beam 1·5·8, private 생성 길이 1·33·129, 공유 생성 길이 0·32를 조합했다. 허용 오차는 프로젝트 기준 atol=1e-3, rtol=1e-2다. 통과 여부 원본은 kernel-check.json에 있다.

D/E는 prefix 영역을 32페이지 단위로 나누어 online softmax를 수행하고 partial 결과를 log-sum-exp로 합친다. 생성 KV는 별도 PyTorch 연산으로 softmax 통계를 계산해 합친다. 생성 영역에는 임시 텐서가 있으며, 긴 생성의 추가 최적화는 남아 있다. E는 선택 마스크로 각 query의 기존 페이지 집합을 유지한다. E의 tensor-core 연산은 BF16 확률을 사용하며 기존 SDPA와 연산 순서가 다르다.

실제 호출 전체의 추가 피크는 C 약 120 MiB, D/E 약 129–130 MiB였다. 이 구현에서 실제 호출 피크 메모리 절감은 확인되지 않았다. 요청 전체 피크도 prefill이 지배해 B/C/D/E가 같았다. D/E의 선택 통계 결합 및 페이지 주소 처리 임시 텐서를 추가로 줄여야 한다.

GPU DRAM 하드웨어 읽기량은 측정하지 않았다. 추가 피크 메모리와 지연을 직접 측정했다. 기존 A/B/C 12,790건 평가 결과와 구별되는 소규모 후속 실험이다.

재현은 작업 루트에서 configs/env.sh를 적용하고 .venv-quest Python과 PYTHONPATH=src를 사용해 src/check_attention_de.py, src/run_attention_de.py, src/run_attention_de_replay.py, src/summarize_attention_de.py 순으로 실행한다. 커널 체크와 모델 평가를 동시에 실행하지 않는다.

[선행 A/B/C 보고서](13-large-countdown-bird.md) · [집계](../results/attention-de/summary.json) · 실행 원본·버전·소스（`runs/attention-de`）

```sh
source configs/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_HOME=/usr/local/cuda PYTHONPATH="$AISYS_ROOT/src"
.venv-quest/bin/python src/check_attention_de.py
.venv-quest/bin/python src/run_attention_de.py
.venv-quest/bin/python src/run_attention_de_replay.py
.venv-quest/bin/python src/summarize_attention_de.py
```
