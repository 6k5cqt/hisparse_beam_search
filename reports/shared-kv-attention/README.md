# Beam Search의 공유 KV 버퍼와 Attention 최적화

A는 Qwen3-4B에서 vLLM·Quest·HiSparse로 beam search를 실행하는 baseline이다. B·C는 입력·생성 KV를 공유하고, D·E는 공유 KV를 읽는 attention 계산을 바꾼다.

**현재 주 비교 폭은 beam 4다.** Background는 beam 1·2·4·8의 전체 평가를 사용한다. Beam 4 A–E 전체 품질·메모리·전송과 beam 1·2·4·8의 반복 지연 측정이 완료됐다.

[이전 beam 5 보고서 보관본](reports/17-shared-kv-attention-research-beam5.md) · [현재 진행 상태](results/beam4-abcde/progress.json) · [고정 계획](configs/beam4-abcde.json)

## Background

### 연구 질문과 과제

Beam 폭을 넓힐 때의 품질 이득과 GPU KV 비용을 함께 측정한다. 동일한 입력 KV 페이지가 여러 beam에 중복 저장·전송·읽히는 정도를 확인하고, 저장 공유와 attention 읽기 공유의 효과를 분리한다.

Countdown은 주어진 수를 한 번씩 사용하는 식을 정확한 유리수 산술로 검증한 뒤 통과 후보 중 모델 점수 1위를 선택한다. BIRD는 실행 가능한 고유 SQL의 반환 행 집합으로 투표하고 동점은 모델 순위로 결정한다. 정답 라벨과 정답 SQL은 후보 선택에 사용하지 않는다. Sampling·temperature scaling·길이 정규화 없이 누적 log-prob token beam을 사용한다.

Countdown은 1,024문항이고 BIRD는 1,534문항 중 기존 gold SQL 실행 가능 1,530문항을 채점한다. BIRD 점수는 내부 unordered row-set 실행 동등성이며 공식 leaderboard 점수가 아니다. [선행 과제 탐색](reports/04-beam-longbench.md) · [Background 전체 결과와 재현](reports/18-background-beam-1248.md)

### Beam 폭별 품질

| 과제 | Beam 1 | Beam 2 | Beam 4 | Beam 8 |
| --- | --- | --- | --- | --- |
| COUNTDOWN | 250/1024 (24.41%) | 341/1024 (33.30%) | 431/1024 (42.09%) | 500/1024 (48.83%) |
| BIRD | 635/1530 (41.50%) | 670/1530 (43.79%) | 697/1530 (45.56%) | 714/1530 (46.67%) |

Beam 1→4의 최종 정답률 변화는 Countdown +17.68%p, BIRD +4.05%p다. Beam 2부터도 품질 이득이 확인되므로 beam 4를 최소 유효 폭이나 전역 최적 폭으로 해석하지 않는다. 주 비교는 품질 이득이 확인되는 beam 4로 고정하고, 1·2·8에서 확장 양상을 확인한다.

![Beam 폭별 정확도와 KV 저장](assets/background-beam-1248/figures/quality-memory.png)

### KV 중복과 저장 비용

| 과제 (beam 4) | KV 버퍼+생성 피크 GiB | 중복 prefix 피크 GiB | R₂ | R₄ |
| --- | --- | --- | --- | --- |
| COUNTDOWN | 2.225 | 1.284 | 65.68% | 50.33% |
| BIRD | 2.240 | 1.406 | 65.27% | 49.75% |

표는 문항별 지표의 중앙값이다. R₂는 같은 스텝에서 둘 이상 beam이 선택한 페이지의 중복 요청 비율이고, R₄는 모든 활성 beam이 선택한 페이지의 중복 요청 비율이다. 동일 KV ID를 기준으로 집계한다. 선택 중복은 실제 GPU 중복 점유 및 H2D 전송과 구분한다.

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

Qwen3-4B는 36레이어, KV head 8개, head dimension 128을 사용한다. BF16 K와 V를 합치면 16토큰 페이지 하나는 전체 레이어에서 2.25 MiB다. Beam 4에서 같은 페이지의 GPU 사본을 4개에서 1개로 줄이면 6.75 MiB를 절약한다.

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

최종 D/E는 페이지 점수를 64페이지씩 계산해 큰 임시 텐서를 제한한다. 기존 PyTorch reduction 순서와 stable 정렬을 보존한다.

HiSparse의 논리→물리 주소표를 커널에 바로 전달해 query별 토큰 주소를 펼치는 중간 단계를 제거한다. 생성 영역의 선택 마스크도 페이지 단위로 만든다.

![Figure 7](assets/research-report/figures/method-workspace.png)

그림 7. 페이지 점수 계산의 동시 작업 범위를 제한하고 주소표를 직접 전달하는 구조.

실제 query의 수치 오차와 호출 추가 피크는 beam 4 고정 query 재생에서 다시 측정해 Evaluation에 게시한다.

## Evaluation

### 환경과 재현 조건

| 항목 | 고정 조건 |
| --- | --- |
| 모델 | Qwen3-4B BF16; revision `1cfa9a7208912126459214e8b04321603b3df60c` |
| 장비 | RTX PRO 4000 Blackwell 24GB 1장; CUDA 13.0 |
| 실행 | vLLM 0.34.0; eager worker; upstream `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` |
| 입력·출력 | 입력 최대 8,192토큰; Countdown 최대 40·BIRD 최대 192 출력 토큰; EOS 허용 |
| Sparse | 16토큰 페이지; query head당 과거 63페이지 + tail |
| 주 비교 | Beam 4; 같은 2,558문항의 A–E 품질·메모리·전송 |
| 지연 확장 | Beam 1·2·4·8; 같은 층화 표본; 워밍업 1회·측정 3회 |
| Seed | 생성 42; paired bootstrap 20261128, 10,000회 |

A의 beam 4 원본 2,558건은 완료된 Background에서 재사용한다. B/C/D/E 10,232건은 새로 실행한다. 고정 query 재생은 두 과제의 첫 문항, 첫 레이어의 첫 세 decode 스텝에서 C/D/E 출력을 비교한다. A는 3회 반복해 기존 후보·점수·페이지 경로 재현을 확인하고, B/C에는 A와 후보·EOS·선택 경로·점수의 완전 일치를 요구한다. D/E는 수치 오차와 후보·선택 답·페이지 경로의 차이를 별도로 기록한다.

지연은 상세 메모리·중복·선택 해시 계측을 끄고 새로 측정한다. 주 비교 표본은 과제별 24문항, beam 1·2·8은 과제·폭별 12문항이다. A–E 전체 1,800회와 워밍업 600회를 수행하고 문항·반복별 실행 순서를 순환한다. 속도 비율은 문항별 3회 decode 시간 중앙값으로 계산한다. 고정 query의 커널 시간과 전체 요청 decode 시간은 구분한다.

### 최종 품질와 출력 일치

| 과제 | 구성 | 정답/채점 가능 | 정답률 [Wilson 95% CI] | 모델 1위 정답 | 후보에 정답 |
| --- | --- | --- | --- | --- | --- |
| countdown | A | 431/1024 | 42.09% [39.10, 45.14] | 259 | 431 |
| countdown | B | 431/1024 | 42.09% [39.10, 45.14] | 259 | 431 |
| countdown | C | 431/1024 | 42.09% [39.10, 45.14] | 259 | 431 |
| countdown | D | 438/1024 | 42.77% [39.78, 45.83] | 256 | 438 |
| countdown | E | 434/1024 | 42.38% [39.39, 45.43] | 257 | 434 |
| bird | A | 697/1530 | 45.56% [43.07, 48.06] | 643 | 814 |
| bird | B | 697/1530 | 45.56% [43.07, 48.06] | 643 | 814 |
| bird | C | 697/1530 | 45.56% [43.07, 48.06] | 643 | 814 |
| bird | D | 700/1530 | 45.75% [43.27, 48.26] | 644 | 813 |
| bird | E | 702/1530 | 45.88% [43.40, 48.39] | 646 | 824 |

| 과제 | 비교 | 정답률 변화 %p [paired 95% CI] | McNemar p |
| --- | --- | --- | --- |
| countdown | A→D | +0.68 [-0.10, +1.56] | 0.1671 |
| countdown | A→E | +0.29 [-0.39, +1.07] | 0.6072 |
| countdown | C→D | +0.68 [-0.10, +1.56] | 0.1671 |
| countdown | C→E | +0.29 [-0.39, +1.07] | 0.6072 |
| countdown | D→E | -0.39 [-1.07, +0.29] | 0.424 |
| bird | A→D | +0.20 [-0.65, +1.11] | 0.7709 |
| bird | A→E | +0.33 [-0.59, +1.24] | 0.5682 |
| bird | C→D | +0.20 [-0.65, +1.11] | 0.7709 |
| bird | C→E | +0.33 [-0.59, +1.24] | 0.5682 |
| bird | D→E | +0.13 [-0.65, +0.92] | 0.8714 |

품질 차이는 동일 문항의 paired 결과로 해석한다. 전체 후보 문자열의 일치와 정답 여부의 일치는 서로 다른 지표다.

![Beam 4 A–E 정답률](assets/beam4-abcde/figures/quality.png)

### KV 저장·전송

| 과제 | 구성 | KV 버퍼+생성 피크 중앙값 GiB | 전체 decode H2D GiB | 생성 KV 피크 중앙값 MiB | 요청 추가 피크 중앙값 GiB |
| --- | --- | --- | --- | --- | --- |
| countdown | A | 2.225 | 1942.212 | 10.12 | 2.986 |
| countdown | B | 1.135 | 545.860 | 10.12 | 1.847 |
| countdown | C | 1.135 | 545.860 | 9.56 | 1.847 |
| countdown | D | 1.135 | 545.865 | 9.56 | 1.847 |
| countdown | E | 1.135 | 545.752 | 9.56 | 1.847 |
| bird | A | 2.240 | 3354.029 | 25.88 | 2.986 |
| bird | B | 1.150 | 865.640 | 25.88 | 1.847 |
| bird | C | 1.148 | 865.640 | 23.06 | 1.847 |
| bird | D | 1.148 | 865.633 | 23.06 | 1.847 |
| bird | E | 1.148 | 866.215 | 23.06 | 1.847 |

KV 버퍼 피크는 hot buffer 예약량과 생성 KV 저장 피크의 합이다. 전체 CUDA 추가 피크는 prefill을 포함한다. A는 beam별 과거 252페이지, B–E는 입력 prefix 최대 512페이지를 한 벌 예약하므로 고유 페이지 상주 범위가 다르다. H2D 절감에는 중복 제거와 재복사 감소가 함께 포함되며 동일 총 캐시 예산 실험은 아니다. H2D는 decode KV payload이고 전체 PCIe 트래픽은 아니다.

![Beam 4 A–E KV와 H2D](assets/beam4-abcde/figures/memory-transfer.png)

### 반복 지연과 beam 확장

| 과제 | Beam | A 대비 구성 | decode speedup [paired 95% CI] | 문항 |
| --- | --- | --- | --- | --- |
| countdown | 1 | B | 0.991× [0.990, 0.991] | 12 |
| countdown | 1 | C | 0.991× [0.990, 0.993] | 12 |
| countdown | 1 | D | 0.604× [0.602, 0.605] | 12 |
| countdown | 1 | E | 0.602× [0.601, 0.604] | 12 |
| countdown | 2 | B | 1.035× [1.032, 1.040] | 12 |
| countdown | 2 | C | 1.035× [1.032, 1.040] | 12 |
| countdown | 2 | D | 0.830× [0.825, 0.850] | 12 |
| countdown | 2 | E | 0.829× [0.823, 0.851] | 12 |
| countdown | 4 | B | 1.065× [1.061, 1.071] | 24 |
| countdown | 4 | C | 1.065× [1.061, 1.071] | 24 |
| countdown | 4 | D | 1.374× [1.333, 1.417] | 24 |
| countdown | 4 | E | 1.372× [1.333, 1.416] | 24 |
| countdown | 8 | B | 1.098× [1.088, 1.111] | 12 |
| countdown | 8 | C | 1.098× [1.088, 1.111] | 12 |
| countdown | 8 | D | 1.803× [1.722, 1.866] | 12 |
| countdown | 8 | E | 1.907× [1.885, 2.038] | 12 |
| bird | 1 | B | 0.991× [0.991, 0.992] | 12 |
| bird | 1 | C | 0.999× [0.997, 1.006] | 12 |
| bird | 1 | D | 0.630× [0.612, 0.634] | 12 |
| bird | 1 | E | 0.630× [0.615, 0.634] | 12 |
| bird | 2 | B | 1.012× [1.008, 1.021] | 12 |
| bird | 2 | C | 1.012× [0.953, 1.021] | 12 |
| bird | 2 | D | 0.980× [0.907, 0.993] | 12 |
| bird | 2 | E | 0.977× [0.905, 0.986] | 12 |
| bird | 4 | B | 1.022× [1.020, 1.024] | 24 |
| bird | 4 | C | 1.009× [0.968, 1.021] | 24 |
| bird | 4 | D | 1.757× [1.676, 1.776] | 24 |
| bird | 4 | E | 1.727× [1.619, 1.762] | 24 |
| bird | 8 | B | 1.029× [1.026, 1.056] | 12 |
| bird | 8 | C | 1.028× [0.972, 1.056] | 12 |
| bird | 8 | D | 2.573× [2.300, 2.644] | 12 |
| bird | 8 | E | 2.790× [2.511, 2.870] | 12 |

1보다 크면 A보다 빠르다. 후보나 생성 길이가 다르면 전체 decode의 작업량도 달라진다. step p50·p95와 winner·active-beam tokens/s는 문항별 CSV에 제공한다.

![Beam 1·2·4·8 지연 확장](assets/beam4-abcde/figures/latency-scaling.png)

### D/E 수치 검증과 후보 차이

| 과제 | 구성 | 문항 | C와 전체 후보 일치 | 1위 일치 | 선택 답 일치 | 페이지 경로 일치 |
| --- | --- | --- | --- | --- | --- | --- |
| countdown | D | 1024 | 477 | 948 | 942 | 0 |
| countdown | E | 1024 | 463 | 952 | 948 | 0 |
| bird | D | 1534 | 489 | 1289 | 1273 | 0 |
| bird | E | 1534 | 520 | 1304 | 1263 | 0 |

| 과제 | Decode step | 구성 | 최대 절대 오차 | allclose 통과 | 호출 추가 피크 MiB |
| --- | --- | --- | --- | --- | --- |
| countdown | 0 | D | 0.000488281 | True | 12.65 |
| countdown | 0 | E | 0.000488281 | True | 12.65 |
| countdown | 1 | D | 0.000976562 | True | 12.65 |
| countdown | 1 | E | 0.000976562 | True | 12.65 |
| countdown | 2 | D | 0.000976562 | True | 12.65 |
| countdown | 2 | E | 0.000976562 | True | 12.65 |
| bird | 0 | D | 0.000976562 | True | 12.63 |
| bird | 0 | E | 0.000976562 | True | 12.63 |
| bird | 1 | D | 0.000976562 | True | 12.63 |
| bird | 1 | E | 0.000488281 | True | 12.63 |
| bird | 2 | D | 0.000976562 | True | 12.63 |
| bird | 2 | E | 0.000976562 | True | 12.63 |

고정 query에서 FP32로 변환해 atol=1e-3, rtol=1e-2를 적용했다. 호출 추가 피크는 커널 검증의 지표이고 요청 전체 GPU 피크와 구분한다.

![C 대비 D/E 후보와 답 일치](assets/beam4-abcde/figures/output-parity.png)

### 한계

Qwen3-4B·8K 입력·단일 GPU·한 요청씩 실행한 범위다. 서빙 동시 처리량이나 다른 모델·긴 생성으로의 일반화를 측정하지 않았다. 생성 KV 공유는 모든 활성 beam의 공통 경로에서 완성된 페이지만 대상으로 한다. GPU DRAM hardware counter는 기존 환경의 권한 제약으로 측정하지 못했으며 논리적 KV 바이트로 대신하지 않는다.

### 재현과 원본

```bash
source configs/env.sh
bash src/run_beam4.sh
```

- [Background 보고서](reports/18-background-beam-1248.md) · Background 원본（`runs/background-beam-1248`）
- [Beam 4 계획](configs/beam4-abcde.json) · Beam 4 실행 폴더（`runs/beam4-abcde`）
- [기존 beam 5 보관본](reports/17-shared-kv-attention-research-beam5.md)

- [A–E 상세 결과](reports/19-beam4-abcde.md) · [통계 JSON](results/beam4-abcde/summary.json) · [CSV](results/beam4-abcde/tables) · [재현 환경과 해시](results/beam4-abcde/setup.json)

## 저장소 파일 안내

이 README와 reports 폴더의 보고서는 GitHub에서 바로 읽을 수 있다. 그림은 assets 폴더에 PNG·PDF·SVG로, 결과표와 실행 설정은 results 폴더에 보관한다.

문항별 대규모 실행 폴더와 모델·데이터 캐시는 원래 실험 루트에 보관한다. 묶음에 포함되지 않은 파일은 보고서에 로컬 경로로 표시했다. 재현 명령은 원래 실험 루트의 환경을 기준으로 한다.
