# Beam Search의 공유 KV 버퍼와 Attention 최적화

이 연구는 beam search의 KV 저장과 attention 계산을 단계적으로 최적화한다. **A는 vLLM·Quest·HiSparse 기반 baseline**이다. B는 입력 KV를 공유하고, C는 생성 KV까지 공유한다. D와 E는 C의 공유 버퍼를 읽는 attention 커널을 최적화한다.

평가 완료 2026-12-01 19:49 KST

Beam 5에서 입력 KV 공유는 KV 저장 피크 중앙값을 약 59%, 전체 decode KV 전송량을 약 77–79% 줄였다. D/E의 A 대비 decode speedup은 Countdown에서 각각 1.60·1.68배, BIRD에서 2.17·2.15배였다.

정답률 변화의 paired 신뢰구간은 모두 0을 포함했다. 일부 출력 토큰은 달라졌다. Beam 1에서는 D/E가 A보다 약 1.6배 느렸다.

## Background

### 연구 질문

Beam search는 여러 생성 경로를 동시에 유지한다. 경로마다 query는 달라져도, 긴 입력에서 선택하는 KV 페이지는 겹칠 수 있다. 같은 페이지를 beam마다 저장하고 옮기면 메모리와 전송 비용이 늘어난다.

본 연구는 이 중복을 줄인다. 먼저 KV 저장을 공유하고, 이어서 attention 안에서도 읽은 KV를 재사용한다. 목표는 beam search의 품질 이득을 유지하면서 메모리 사용량과 decode 지연을 줄이는 것이다.

실험은 세 질문에서 출발한다. Beam을 넓히면 출력 품질이 좋아지는가? 활성 beam들은 같은 KV 페이지를 얼마나 선택하는가? 이 중복을 줄이면 메모리와 실행 시간은 얼마나 달라지는가? 먼저 품질 이득이 있는 작업을 찾고, 그 조건에서 시스템 비용을 비교한다.

초기 Mistral-7B 파일럿은 KV 공유 가능성을 확인했다. Beam 8의 첫 1–4 decode 스텝에서 R₂는 79.75%, R₈은 47.73%였다. R₂는 두 개 이상 beam이 선택한 페이지의 중복 요청 비율이고, R₈은 모든 beam이 선택한 페이지의 중복 요청 비율이다.

이는 각 페이지를 한 번만 읽을 때 줄일 수 있는 논리적 요청량이다. 실제 메모리·전송량·지연은 본평가에서 측정한다. 파일럿과 본평가는 모델과 입력 구성이 다르다. [초기 페이지 중복 분석](reports/01-quest-pilot.md)

### 평가 과제의 선택

LongBench v2 단일 문서 QA 24건에서는 greedy가 8건, token beam 5·8이 각각 4건을 맞혔다. Step beam과 자기평가·PRM 실험에서도 개선을 확인하지 못했다.

이후 평가 대상을 Countdown과 BIRD로 정했다. Countdown은 생성한 식을 검증할 수 있고, BIRD는 SQL 실행 결과로 후보를 선택할 수 있다. [LongBench 결과](reports/04-beam-longbench.md) · [자기평가](reports/10-self-eval-longbench.md) · [PRM](reports/11-prm-longbench.md)

Countdown은 주어진 수를 한 번씩 사용한 식을 검사한다. 정확한 유리수 연산으로 결과가 목표값과 같은지 확인한다. BIRD는 생성 SQL을 읽기 전용 SQLite에서 실행한다. 같은 결과를 반환한 고유 SQL의 득표수로 답을 고른다. 이 선택 규칙으로 beam 폭에 따른 품질을 먼저 평가했다.

| 과제 | Beam 1 | Beam 5 | Beam 8 |
|---|---:|---:|---:|
| Countdown 최종 정답률 | 24.41% | 44.43% | 48.83% |
| BIRD 내부 실행 정답률 | 41.50% | 45.75% | 46.67% |

평가 분모는 Countdown 1,024문항과 BIRD 1,530문항이다. BIRD는 gold SQL을 실행할 수 있는 문항만 채점했다. Beam 1→5의 paired 정답률 변화는 Countdown +20.02%p, BIRD +4.25%p였다.

후보는 token beam search로 생성했다. Logits의 log-softmax를 누적했으며, sampling·temperature scaling·길이 정규화는 적용하지 않았다. 표의 정답률은 각 과제의 검증·선택 규칙을 적용한 결과다. [전체 beam 품질 평가](reports/13-large-countdown-bird.md)

![Beam 폭에 따른 품질과 KV 비용](assets/large-countdown-bird/figures/quality-memory.png)

그림 1. Beam 폭에 따른 품질과 KV 저장 비용. 위는 모델 1위와 검증·투표 후 선택의 정답률이다. 아래는 KV 버퍼와 생성 이력의 저장량이다.

주 비교의 beam 폭은 5로 정했다. Beam 1과 8에서는 지연이 어떻게 달라지는지도 측정했다. A~E의 품질은 동일 문항과 동일 선택 규칙으로 비교했다.

### KV 페이지의 중복

| 과제 | R₂ 중앙값 | R₅ 중앙값 | GPU hot 중복 상주 피크 중앙값 MiB |
|---|---:|---:|---:|
| COUNTDOWN | 71.34% | 50.73% | 1771.50 |
| BIRD | 70.98% | 50.19% | 1935.23 |

페이지 중복은 전체 A 평가의 beam 5에서 집계했다. Query head의 선택을 KV head별로 합친 뒤, 원본이 같은 KV 페이지를 추적했다.

R₂는 두 개 이상 beam이 고른 페이지의 중복 요청 비율이다. 각 페이지의 첫 요청을 제외한 나머지를 전체 논리적 요청 수로 나눈다. R₅는 모든 활성 beam이 함께 고른 페이지에서 같은 방식으로 계산한다. 문항 내 스텝·레이어를 합산한 뒤 문항별 비율의 중앙값을 보고한다.

이 지표는 KV 공유 기회를 나타낸다. 실제 GPU DRAM 트래픽 절감량을 확인하려면 추가 계측이 필요하다.

### 기반 기술

Quest는 페이지별 Key의 최솟값·최댓값과 현재 query로 중요한 KV 페이지를 고른다. 본 연구는 이 선택 규칙을 유지한다. 선택한 페이지의 저장·전송·읽기 경로를 단계적으로 바꾼다. [Quest 원 논문](https://arxiv.org/abs/2406.10774)

HiSparse는 CPU의 KV 원본과 GPU hot buffer를 관리한다. GPU에 없는 페이지는 CPU에서 가져온다. 본 연구는 기존 vLLM worker의 runtime을 사용하고, 여러 beam의 prefix 요청을 공유 버퍼에 연결한다. [vLLM 0.34 HiSparse 구조](https://docs.vllm.ai/en/v0.34.0/design/hisparse/)

Hydragen은 공유 prefix와 개별 suffix의 attention을 나누어 계산한다. 여러 query를 묶어 K/V 읽기도 재사용한다. 본 연구의 D/E는 이 원리를 query별 Quest 선택 마스크, HiSparse 주소표, 생성 KV 공유에 연결한다. [Hydragen 원 논문](https://arxiv.org/abs/2402.05099)

## Method

### 1. Shared buffer 최적화 · A, B, C

#### A — Beam별 KV 저장

그림 2는 세 beam이 같은 입력과 생성 경로를 거친 예시다. 세 beam은 같은 입력 페이지를 선택했다. 공통 경로에서 16토큰 페이지를 완성한 뒤 각자 다른 토큰을 생성한다.

A는 입력 페이지와 공통 생성 페이지를 beam마다 저장한다. B는 입력 페이지를 공유한다. C는 공통 경로의 완성된 생성 페이지까지 공유한다. 그림의 페이지 수는 이 예시에 해당한다.

![Figure 2](assets/research-report/figures/method-overview.png)

그림 2. 상단은 A·B·C에 공통인 beam 경로다. ×는 탈락한 경로를 뜻한다. 하단은 각 구성의 GPU 페이지 배치다. 상자 하나가 GPU 페이지 하나에 해당한다.

모든 구성은 16토큰을 한 페이지로 묶는다. Quest는 query head마다 과거 63페이지와 현재 tail을 선택한다. HiSparse는 필요한 입력 KV를 CPU에서 GPU로 가져온다.

입력 prefix는 모든 beam이 함께 받은 입력이다. 생성 KV는 decode 중 쌓인 경로별 이력이다. Hot buffer는 필요한 입력 KV를 GPU에 보관하는 공간이다. Tail은 현재 채우는 마지막 페이지를 뜻한다.

Quest의 페이지 점수는 다음과 같다.

`Σ_d [max(q_d, 0) × Kmax_d + min(q_d, 0) × Kmin_d]`

각 query head는 점수가 높은 과거 63페이지를 고른다. 여기에 현재 tail을 더해 attention 대상을 정한다.

| 구성 | Prefix 저장 | 생성 KV 저장 | Attention 계산 |
|---|---|---|---|
| **A (baseline)** | Beam별 hot buffer | Beam별 이력 | 선택 K/V를 모아 batched SDPA |
| B | 요청·레이어·KV head별 공유 hot buffer | Beam별 이력 | 선택 K/V를 모아 batched SDPA |
| C | B와 같은 prefix 공유 | 모든 활성 beam의 공통 완성 페이지 공유 | 선택 K/V를 모아 batched SDPA |
| D | C와 같은 저장 구조 | C와 같은 공유 조건 | 물리 페이지에서 직접 읽는 query별 attention |
| E | C와 같은 저장 구조 | C와 같은 공유 조건 | 같은 KV head의 query들을 묶어 K/V 타일 읽기 재사용 |

A→B는 입력 KV의 저장·전송 공유를 평가한다. B→C는 생성 KV 공유의 추가 효과를 확인한다. C→D는 attention 입력을 모으는 중간 텐서를 제거한다. D→E는 커널 안에서 K/V 타일을 재사용한다.

최종 D/E에는 64페이지 단위 점수 계산과 주소표 직접 전달도 적용했다. D/E의 속도에는 이 최적화의 효과가 함께 반영된다.

#### B — 입력 KV 공유

B는 여러 beam의 입력 요청을 레이어·KV head별로 합친다. 예를 들어 선택 페이지가 각각 {p1, p3}, {p1, p2}, {p1, p4}라면 요청 합집합은 {p1, p2, p3, p4}다.

p1이 GPU에 없으면 한 번 가져온다. 이후 각 beam은 같은 물리 슬롯을 참조한다. GPU에 이미 있는 페이지는 다시 옮기지 않는다.

일부 beam만 함께 선택한 페이지도 공유할 수 있다. 합집합은 GPU에 보관하고 전송할 페이지를 결정한다. 각 query의 attention은 자신이 선택한 페이지에만 적용한다.

![Figure 3](assets/research-report/figures/method-shared-buffer.png)

그림 3. Beam별 prefix 요청을 합치고, GPU에 없는 페이지를 공유 버퍼로 가져온다. 각 query는 자신의 선택 집합을 유지한다.

그림 2의 beam 분기와 물리 슬롯 표현은 PagedAttention 그림 9를 참고했다. 본 구현은 모든 활성 beam에 공통인 완성 페이지를 공유한다. [PagedAttention, 그림 9](https://arxiv.org/html/2309.06180)

A는 beam·레이어·KV head당 과거 252페이지를 예약한다. B~E는 입력 prefix의 최대 512페이지를 공유 저장한다. 현재 8K 입력에서는 공유 버퍼에 입력 전체를 담을 수 있다.

따라서 이 비교에는 중복 저장 제거와 고유 페이지 상주 범위 확대의 효과가 함께 포함된다.

#### C — 공통 생성 KV 공유

가지치기로 일부 경로가 탈락하면, 생존 beam의 공통 경로가 길어질 수 있다. C는 매 decode 스텝의 가지치기 후 이 공통 경로를 찾는다. 그 안에서 완성된 생성 페이지를 공유 영역으로 승격한다. 공유 사본은 생존 부모의 기존 KV를 복사해 만든다.

공유 가능한 길이는 다음 조건으로 정한다.

`공유 토큰 수 = 16 × floor(min(공통 경로 길이, 현재 경로 길이 − 1) / 16)`

공유 대상은 **모든 활성 beam에 공통인 완성 페이지**다. 미완성 페이지와 tail은 beam별로 유지한다. 공통 경로 밖의 branch도 각 beam에 저장한다.

![Figure 4](assets/research-report/figures/method-generated-sharing.png)

그림 4. 가지치기에 따른 공유 범위의 변화. 위는 첫 분기의 여러 경로가 생존한 경우다. 아래는 다른 경로가 탈락해 공통 경로가 길어진 경우다. C는 연두색 구간의 완성된 16토큰 페이지를 공유한다. PROJECT_OVERVIEW.md의 예시를 다시 그렸다.

Qwen3-4B는 36레이어, KV head 8개, head dimension 128을 사용한다. BF16 K와 V를 합치면 16토큰 페이지 하나는 전체 레이어에서 2.25 MiB다. Beam 5에서 같은 페이지의 GPU 사본을 5개에서 1개로 줄이면 9 MiB를 절약한다.

공유 시점과 메모리 피크 시점은 다를 수 있다. 따라서 같은 스텝의 절감량과 문항별 피크 절감량을 각각 측정한다.

### 2. 공유 버퍼를 읽는 attention 커널 최적화 · D, E

C는 KV 저장을 공유하지만, attention 입력을 만들 때는 query마다 같은 페이지를 모을 수 있다. D는 이 중간 복사를 제거한다. E는 한 GPU 프로그램이 읽은 타일을 여러 query 계산에 재사용한다.

#### D — Direct Read from Shared GPU Buffer

B/C는 여러 beam의 attention을 배치로 실행한다. 호출 직전에는 query별 선택 K/V를 임시 텐서에 모은다. 텐서의 형태는 `[beam, query head, selected token, head dimension]`이다. 여러 query가 같은 페이지를 고르면 이 텐서에 K/V가 중복된다.

D는 공유 GPU hot buffer에서 K/V를 직접 읽는다. HiSparse의 논리→물리 주소표를 Triton 커널에 전달하고, query별 선택 마스크로 읽을 페이지를 정한다.

Prefix는 32페이지 단위로 나눈다. 각 chunk에서 online softmax 출력과 정규화 정보를 계산한다. Query별 계산 타일을 유지하면서 중간 prefix K/V 텐서를 제거한다.

#### E — Grouped Attention for K/V Tile Reuse

E는 같은 KV head를 참조하는 query들을 한 GPU 프로그램으로 묶는다. GQA의 query head 축에 beam 축을 더해 `beam × GQA query head` 타일을 만든다.

프로그램이 읽은 prefix K/V 타일은 여러 query의 점수와 가중합 계산에 재사용한다. 점수 계산은 `Q_group × K_tileᵀ` 행렬 연산으로 수행한다.

각 query는 자신의 페이지 선택 마스크를 유지한다. Attention 점수와 softmax도 query별로 계산한다. E는 같은 타일을 사용하면서 각 query의 선택과 정규화를 보존한다.

![Figure 5](assets/research-report/figures/method-attention-kernel.png)

그림 5. 세 query 모두 P를 선택하고, q2만 R도 선택한다. C의 색칠한 칸은 모아 둔 K/V다. D/E의 칸은 선택 마스크를 뜻한다. 테두리는 GPU 프로그램 하나의 계산 범위다.

Hydragen 그림 2는 공통 prefix를 여러 query의 행렬 연산으로 처리하는 원리를 보여준다. E는 같은 KV head의 query를 묶고, 각 행에 Quest 선택 마스크를 적용한다. [Hydragen, 그림 2](https://arxiv.org/html/2402.05099v1#S1.F2)

#### Prefix와 생성 영역의 attention 결과 결합

D/E는 prefix chunk와 생성 이력의 attention을 따로 계산한 뒤 합친다. 영역 i의 정규화된 출력을 Oᵢ, softmax 분모의 로그를 Lᵢ라 하자. 결합식은 다음과 같다.

`L = logsumexp(L₁, L₂, …)`

`O = Σᵢ exp(Lᵢ − L) Oᵢ`

이 결합은 각 영역의 softmax 분모를 반영한다. 수학적으로 전체 영역의 attention과 같은 결과를 얻는다. 생성 영역은 별도 PyTorch 연산으로 계산한다.

BF16에서는 연산 순서에 따라 수치가 달라질 수 있다. 따라서 attention 오차와 실제 beam 출력 일치를 모두 검증한다.

![Figure 6](assets/research-report/figures/method-softmax-merge.png)

그림 6. 영역별 출력 Oᵢ와 log-normalizer Lᵢ의 결합. 각 영역의 softmax 분모로 가중치를 정한다.

#### 페이지 선택·주소 처리의 임시 메모리 제한

첫 D/E 파일럿의 attention 호출 추가 피크는 약 129–130 MiB였다. 페이지 점수 계산이 큰 임시 메모리를 사용했다. Query head별로 모든 페이지의 min/max 통계를 펼쳤기 때문이다.

이를 64페이지씩 계산하도록 바꿨다. 작은 페이지 점수 배열만 유지하며, 기존 PyTorch reduction 순서와 stable 정렬을 보존한다.

주소 처리도 단순화했다. 기존에는 물리 주소표를 query별 토큰 인덱스로 펼친 뒤 다시 주소표로 만들었다. 최종 구현은 HiSparse 주소표를 커널에 바로 전달한다. 생성 영역의 선택 마스크도 페이지 단위로 만든다.

![Figure 7](assets/research-report/figures/method-workspace.png)

그림 7. 페이지 점수를 64페이지씩 계산하고, HiSparse 주소표를 커널에 직접 전달한다. 두 변경으로 점수 계산과 주소 처리의 임시 메모리를 줄인다.

실제 query 6건을 재생했을 때 페이지 선택의 추가 피크 중앙값은 119.8→15.3 MiB로 줄었다. 주소 처리의 추가 피크는 5.26→1.40 MiB였다. 전체 호출 추가 피크는 약 130 MiB에서 15–16 MiB로 감소했다.

이 검증은 각 과제 0번 문항의 첫 세 스텝·첫 레이어를 사용했다. 전체 데이터셋의 요청 피크는 Evaluation에서 평가한다. [고정 query 검증 원본](reports/15-attention-de-compact.md)

## Evaluation

[원본 마크다운 표와 전체 평가](reports/17-evaluation-tables.md) · [표 이미지 생성 코드](src/render_evaluation_tables.py)

### 환경·데이터·비교 절차

![Experimental setup](assets/research-report/figures/table-setup.png)

Countdown은 1,024문항이다. 3개·4개 피연산자가 각각 512건이며, 기존 평가·예시와 피연산자 멀티셋이 겹치지 않는다. BIRD는 전체 스키마가 8K 입력 상한에 들어오는 dev 1,534문항을 사용했다.

기존 A/B/C 전체 평가 12,790건에 D/E beam 5 평가 5,116건을 추가했다. A~E의 지연은 새로 측정했다. 측정은 1,440회, 워밍업은 480회다.

Countdown은 유효한 식 중 모델 점수가 가장 높은 답을 선택한다. 유효한 식이 없으면 모델 1위를 제출한다. BIRD는 실행 가능한 고유 SQL의 결과 행 집합에 투표한다. 동점은 모델 순위로 결정한다.

Gold SQL은 선택 후 채점에만 사용한다. SQL timeout은 3초, 반환 상한은 100,000행이다. BIRD 점수는 순서를 무시한 행 집합의 실행 일치율이며, 프로젝트 내부 지표다.

메모리·전송량과 지연은 별도 실행으로 측정했다. 지연 실행에서는 상세 페이지·residency·해시 계측을 끈다. 각 decode 스텝을 동기화해 wall time과 CUDA event span을 기록한다.

Decode 시간에는 beam 확장·가지치기와 공통 경로 관리가 포함된다. 요청 사이의 garbage collection은 측정 구간 밖에서 수행한다. 구성별 실행 순서는 문항·반복마다 순환하고, 진행 방향도 번갈아 바꿨다.

### 전체 품질과 통계적 변화

주 지표는 최종 선택 정답률이다. 모델 1위의 정답 수와 후보 oracle도 기록한다. Oracle은 후보에 정답이 하나라도 있는 문항의 비율이다.

정확도에는 Wilson 95% 신뢰구간을 사용했다. 동일 문항의 정답률 변화는 paired bootstrap 10,000회로 구간을 구하고, exact McNemar 검정으로 평가했다. Bootstrap seed는 20261128이다.

![Answer quality at beam width 5](assets/research-report/figures/table-quality.png)

A/B/C의 정답 수는 같았다. D/E는 Countdown에서 각각 1·2건, BIRD에서 4·1건을 더 맞혔다. 그러나 A/C 대비 paired 정답률 변화의 95% 신뢰구간은 모두 0을 포함했다. 이 평가에서 정답률 차이는 통계적으로 명확하지 않았다.

![전체 A~E 품질](assets/large-countdown-bird-de/figures/quality-abcde.png)

그림 8. 상단은 정답률과 Wilson 95% 신뢰구간이다. 하단은 paired 정답률 변화와 bootstrap 95% 신뢰구간이다. p값은 exact McNemar 검정 결과다. 실행할 수 없는 BIRD gold SQL은 정답률 분모에서 제외했다.

![Paired changes in answer quality](assets/research-report/figures/table-paired-quality.png)

품질 변화는 동일 문항의 paired 결과로 해석한다. 개별 정확도 구간의 겹침만으로 차이를 판단하기는 어렵다. BIRD 난이도·이전 파일럿 노출 여부와 Countdown 피연산자 수별 결과는 전체 CSV에 제공한다.

D/E 커널 개발에 사용한 각 과제의 0·1번 문항을 제외해도 결과를 확인했다. 아래 표가 이 보조 분석이다. BIRD CSV의 `prior_pilot_exposed`는 이전 BIRD 파일럿의 노출 여부를 나타내는 별도 필드다.

![Sensitivity to kernel-development examples](assets/research-report/figures/table-sensitivity.png)

### KV 저장과 CPU→GPU 전송

![KV storage and host-to-device transfer](assets/research-report/figures/table-systems.png)

KV 저장은 두 지표로 평가한다. ‘KV 버퍼+생성 피크’는 hot buffer 예약량과 최대 생성 KV 저장량의 합이다. ‘유효 KV 피크’는 실제로 채운 hot 행과 생성 이력의 동시 점유량이다.

모델 가중치·페이지 인덱스·주소 처리 metadata·attention 작업 공간은 별도로 기록한다. 전체 H2D는 decode 중 HiSparse가 복사한 K/V payload를 모든 문항에 걸쳐 합산한 값이다.

![A~E의 KV 메모리와 전송량](assets/large-countdown-bird-de/figures/memory-transfer-abcde.png)

그림 9. 전체 평가의 KV 저장 피크와 decode KV 전송량. 저장 피크는 문항별 중앙값이며 단위는 GiB다. 그래프의 전송량은 TiB, 표의 전송량은 GiB로 표시했다.

주된 저장·전송 절감은 A→B에서 발생했다. 이 감소에는 중복 복사 제거와 재복사 감소가 함께 반영된다. A는 beam별 252페이지를, B~E는 공유 prefix 최대 512페이지를 유지한다. 두 설정의 고유 페이지 상주 범위가 다르기 때문이다.

B→C의 문항별 KV 피크 절감 중앙값은 두 과제 모두 0 MiB였다. 생성 KV 공유는 Countdown의 2.64%, BIRD의 47.33%에서 발생했다. BIRD의 생성 KV 피크 중앙값은 B 33.05 MiB, C 30.30 MiB였다.

구성별 피크 중앙값의 차이와 문항별 절감량의 중앙값은 다른 통계다. 짧은 생성과 공유 승격 시점이 C의 효과를 제한했다.

![Distribution of generated KV sharing savings](assets/large-countdown-bird-de/figures/generated-sharing-distribution.png)

그림 9b. B−C의 문항별 생성 KV 피크 차이의 누적분포. 절감량 0인 문항도 포함한다. 생성 공유 발생률과 피크 절감 중앙값을 함께 표시했다.

### 임시 메모리와 요청 전체 피크

D/E 호출 추가 피크는 attention 직전의 CUDA 할당량을 기준으로 측정했다. 최종 값은 15–16 MiB로, 초기 약 130 MiB보다 약 88% 작았다.

합성 18조건과 실제 query 6건은 attention 오차 기준 `atol=1e-3, rtol=1e-2`를 통과했다. 점수 계산과 정렬도 검증했다. 임시 메모리 수정 전후 D/E 파일럿의 후보와 점수는 일치했다.

요청 전체 피크는 prefill과 decode를 모두 포함한다. 이번 입력 범위에서는 prefill이 피크를 결정할 수 있다. 따라서 decode 작업 공간을 줄여도 요청 전체 피크는 같은 값에 머물 수 있다.

![Whole-request incremental GPU allocation](assets/research-report/figures/table-request-peak.png)

요청 추가 피크는 실행 직전의 모델 CUDA 할당량에서 증가한 바이트다. CUDA allocator reserved는 실행 사이의 캐시 상태에 영향을 받는다. 메모리 절감은 실제 할당량과 KV 저장량을 기준으로 해석한다.

### Decode 속도와 beam 확장

Speedup은 동일 문항의 decode 시간을 짝지어 계산했다. 먼저 각 구성의 3회 측정 중앙값을 구한다. 이어서 A 시간을 비교 구성의 시간으로 나눈다. 아래 표는 문항별 비율의 중앙값을 보고한다.

![Paired decode speedup at beam width 5](assets/research-report/figures/table-beam5-speedup.png)

![Incremental kernel speedup by beam width](assets/research-report/figures/table-kernel-speedup.png)

![Beam 확장과 A~E 속도](assets/large-countdown-bird-de/figures/latency-scaling-abcde.png)

그림 10. 상단은 beam 폭별 paired decode speedup과 95% 신뢰구간이다. 하단은 beam 5의 문항별 speedup 누적분포다. 과제별 표본은 beam 5에서 24문항, beam 1·8에서 각각 12문항이다.

E는 D보다 추가 속도 향상을 보였다. Beam 5의 paired speedup 중앙값은 Countdown 1.056배, BIRD 1.021배였다. Beam 8에서는 각각 1.095배, 1.087배였다.

Beam 1에서는 D/E가 느려졌다. A 대비 speedup은 Countdown 약 0.61배, BIRD 약 0.64배였다. 현재 구현에는 64페이지 단위 점수 계산과 prefix chunk 결과 병합 비용이 있다. 이 비용이 beam 폭에 따라 얼마나 기여하는지는 추가 계측이 필요하다.

각 비교의 paired ratio 중앙값은 독립적으로 계산한다. 따라서 A→D와 A→E의 중앙값을 나눈 값이 D→E의 중앙값과 같을 필요는 없다.

최종 D/E 속도에는 prefix 직접 읽기, 페이지 점수 작업 공간 제한, 주소 처리 변경이 함께 반영된다. D→E 비교는 이 경로에서 query 묶음의 추가 효과를 평가한다.

출력 후보나 길이가 달라지면 전체 decode의 작업량도 달라진다. 스텝 p50·p95와 winner·active-beam tokens/s는 원본 CSV에 기록했다.

### 출력 일치와 수치 오차

A/B/C는 전체 평가에서 후보·EOS와 활성 페이지·경로가 일치했다. 후보 점수의 최대 오차도 0이었다. D/E는 attention 연산 순서가 달라진다. 따라서 전체 후보, 모델 1위, 최종 선택 답, 활성 경로를 각각 비교했다.

![Exact output agreement with C](assets/research-report/figures/table-parity.png)

![출력 일치율](assets/large-countdown-bird-de/figures/output-parity-abcde.png)

그림 11. C와의 정확한 출력 일치율. 전체 후보, 모델 1위, 최종 선택 답을 비교한다. 답의 문자열이 달라도 정답 여부는 같을 수 있다.

경로 일치는 엄격한 문항 단위 지표다. 모든 스텝·레이어의 페이지 선택 해시와 활성 토큰·부모가 같아야 한다. 한 곳이라도 달라지면 해당 문항은 불일치로 집계한다.

작은 attention 오차도 점수가 가까운 후보의 순위를 바꿀 수 있다. 이후 생성 경로도 달라질 수 있다. 따라서 수치 오차 기준과 출력 일치를 각각 확인하고, 품질은 전체 문항의 재채점으로 평가했다.

### 결과와 한계

Countdown과 BIRD에서는 검증·실행 기반 선택으로 beam 확대의 품질 이득을 확인했다. 입력 KV 공유는 저장량과 H2D를 줄였고, A/B/C의 출력은 일치했다. 생성 KV 공유의 피크 절감은 짧은 출력에서 제한적이었다.

D/E는 공유 저장을 attention 계산에 연결했다. 임시 메모리를 줄이고 beam 5·8의 decode를 가속했다. Beam 1에서는 추가 비용이 속도 이득을 앞섰다.

이번 평가는 입력 최대 8K의 오프라인 단일 요청 조건이다. 동일한 총 hot buffer 예산에서 필요한 최소 용량을 찾는 실험은 후속 과제다. 16K·32K 입력, 최대 4,096토큰 생성, 생성 KV의 CPU offload, 동시 요청 serving도 추가 평가가 필요하다.

GPU DRAM 바이트는 성능 카운터 권한 제한으로 수집하지 못했다. 실제 H2D 바이트, CUDA 할당량, 지연은 각각 측정했다.

BIRD는 내부 실행 일치율로 채점하며 gold SQL 오류를 별도로 기록한다. Countdown은 목표값으로 식을 검증한다. 일반 QA로 결과를 확장하려면 해당 과제의 선택 규칙과 품질을 추가로 평가해야 한다.

### 재현·원본·그림

실험 루트는 `default` 컨테이너의 `/workspace/Develop/aisys_team`이다. 모델과 데이터 캐시를 준비한 뒤 다음 명령으로 평가를 재개하고 결과를 생성한다.

```sh
source configs/env.sh
bash src/run_large_de_pipeline.sh
```

보고서와 그림은 다음 명령으로 재생성한다.

```sh
source configs/env.sh
.venv/bin/python src/render_research_method.py
.venv/bin/python src/render_research_evaluation.py
.venv/bin/python src/build_research_report.py
```

[전체 A~E 결과표](reports/16-large-countdown-bird-de.md) · [전체 집계 JSON](results/large-countdown-bird-de/summary.json) · [문항별 품질·시스템·지연 CSV](results/large-countdown-bird-de/tables) · [고정 설정과 입력·소스 해시](results/large-countdown-bird-de/setup.json)

전체 D/E 원본（`runs/large-countdown-bird-de/full`） · 새 A~E 지연 원본（`runs/large-countdown-bird-de/timing`） · [사전 검증](results/large-countdown-bird-de/smoke-pass.json) · [완료 기록](results/large-countdown-bird-de/pipeline-exit.json)

[보고서 문체 편집](src/research_report_prose.py) · [공통 그림 스타일](src/research_figure_style.py) · [평가 그림 생성 코드](src/render_research_evaluation.py) · [Method 그림 생성 코드](src/render_research_method.py) · [보고서 생성 코드](src/build_research_report.py)

[Method 그림 PNG·PDF·편집 가능한 SVG](assets/research-report/figures) · [평가 그림 PNG·PDF·SVG](assets/large-countdown-bird-de/figures) · [실험 보고서 색인](reports/README.md)

## 저장소 파일 안내

이 README와 reports 폴더의 보고서는 GitHub에서 바로 읽을 수 있다. 그림은 assets 폴더에 PNG·PDF·SVG로, 결과표와 실행 설정은 results 폴더에 보관한다.

문항별 대규모 실행 폴더와 모델·데이터 캐시는 원래 실험 루트에 보관한다. 묶음에 포함되지 않은 파일은 보고서에 로컬 경로로 표시했다. 재현 명령은 원래 실험 루트의 환경을 기준으로 한다.
