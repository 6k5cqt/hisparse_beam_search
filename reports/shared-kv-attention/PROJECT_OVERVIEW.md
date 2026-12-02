# Quest + Offloading (HiSparse) + Beam Search

## 1. 프로젝트 목표
HiSparse + Beam Search에서 공유 버퍼를 사용하여 불러오는 메모리를 최대한 줄여보자

2. **Shared buffer**: top K page에 대해 공유 버퍼를 사용하여 메모리를 절약해보자
3. **Further optimization**: shared buffer의 배정을 prefix에만 적용하지 말고, tree의 상태에 따라 확장하자

Further optimization 추가 설명

![첫 분기 이후 생존 경로에 따른 공유 버퍼 범위](assets/shared-buffer-extension.png)

- **위:** 첫 분기의 여러 갈래가 살아 있어 입력 prefix까지 공유한다.
- **아래:** 한 갈래만 살아남으면 다시 갈라지기 직전까지의 완성된 KV 페이지도 공유할 수 있다.

## 2. 흐름

1. **Background**
   1. Beam을 넓힐 때 최종 출력 품질이 얼마나 좋아지는지, 그 품질을 얻는 데 GPU KV 메모리가 얼마나 필요한지 확인한다.
   2. Tree에서 활성 beam들의 top-K 페이지가 많이 겹치는 것을 확인한다. HiSparse를 베이스라인으로 쓰면 해당 환경에서 top-K 중복을 다시 측정한다.
2. **Solution** (위와 동일)
   1. **Shared buffer**
   2. **Further optimization**
3. **Evaluation**
  단계별로 어떤 결과를 뽑을지 논의한다. Beam 폭별 품질·GPU KV 메모리와 top-K 중복률을 측정한다. 품질 이득이 확인된 beam 폭에서 shared buffer를 적용해 GPU hot buffer를 얼마나 줄일 수 있는지, 그때 전송량과 decode 지연이 어떻게 변하는지 확인한다.
4. **Limitations**
  미정

## 3. 실험 계획

이전 실험은 [보고서 색인](reports/README.md)에서 찾을 수 있다.

### 3.1 Background

**1. 베이스라인 확정** (HiSparse)

- **장비와 모델:** `default` 컨테이너의 **RTX PRO 4000 Blackwell 24GB 1장**, **Qwen3-4B BF16**, vLLM V1. 추가 GPU와 가중치 오프로딩 없이 진행한다. Qwen3-4B의 기본 context 한도는 40,960토큰이므로 **32K 입력**까지 사용한다. [Qwen3-4B vLLM 레시피](https://recipes.vllm.ai/Qwen/Qwen3-4B) · [모델 설정](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json)
- **Sparse + offload:** vLLM 0.34.0 worker에서 Quest가 **16토큰 페이지, query head당 K=64(과거 63개 + tail)**를 선택하고, HiSparseRuntime이 pinned CPU KV의 미스와 GPU hot buffer를 처리한다. GPU hot buffer는 **beam·레이어·KV head당 과거 252페이지**, 현재 tail은 beam별 GPU에 저장한다. [HiSparse 구조](https://docs.vllm.ai/en/v0.34.0/design/hisparse/)
- **첫 실행 통과:** LongBench NarrativeQA 1건, **8K 입력 / beam 5 / 32스텝**. vLLM worker에서 기존 GPU KV 2 GiB를 해제하고 오프라인 beam 그룹으로 실행했다. GPU-only Quest와 모든 페이지 ID·beam 토큰·누적 점수가 같았다. GPU hot buffer는 2.77 GiB였다.
- **Beam search:** 공식 vLLM beam을 dense 출력 기준으로 사용하고, 오프라인 실험 드라이버가 다음 스텝까지 활성 beam과 suffix를 유지한다. Width **5**가 기본이고, **1**은 중복 없는 기준, **8**은 기존 파일럿과의 비교에 쓴다. [vLLM beam search](https://docs.vllm.ai/en/stable/models/generative_models/#llmbeam_search)
- 계획, 재현 명령, CPU→GPU 전송과 페이지 원본은 [베이스라인 검증](reports/02-vllm-baseline.md)에 정리했다.

**2. Beam 폭에 따른 품질과 KV 메모리 측정**

- **실험 질문** — Beam을 넓혀 얻는 품질 이득에 GPU KV 메모리가 얼마나 드는가? 품질 이득이 확인된 beam 폭에서 beam별 hot buffer의 예약량과 중복 점유량을 재고, 공유 버퍼로 줄일 수 있는 부분을 확인한다.
- **품질 비교** — 실제 평가에 사용할 [LongBench v2](https://huggingface.co/datasets/zai-org/LongBench-v2)에서 우선 기존 단일 문서 QA **24건**을 다시 사용한다. **16K 입력**으로 고정하고 동일 모델, Quest 설정, 최대 128 출력 토큰과 EOS 조건에서 beam **1·5·8**을 비교한다. 짧은 근거를 생성한 뒤 선택지를 답하도록 하고, 누적 log-prob 상위 한 답의 **객관식 정답률**과 디코딩에 사용한 토큰 수를 기록한다. 정답 라벨은 최종 채점에 사용한다.
- **메모리 비교** — 같은 입력 길이와 decode 시점에서 **GPU hot buffer 예약량·유효 점유량**, beam그 ㄷ별 suffix KV, GPU 인덱스, pinned CPU KV를 분리해 기록한다. 각 layer·KV head에서 여러 beam의 hot buffer에 동시에 상주한 **동일 prefix KV의 중복 바이트**를 실제 KV ID 기준으로 계산한다. GPU 전체 피크 메모리와 CPU→GPU 전송량도 함께 기록한다.
- **비교 기준** — [기존 길이 스윕](reports/03-context-kv-memory.md)에서 beam 5의 hot buffer 예약량은 4K–32K에서 **2.77 GiB**였고, beam 8의 8K·16K에서는 **4.43 GiB**였다. 같은 문서에서 고정 길이 메모리·전송 비교와 beam 폭별 정답률을 연결한다.
- **초기 결과** — 16K·24건에서 beam 1은 8건, beam 5·8은 각각 4건을 맞혔다. GPU KV 피크의 중복 prefix KV는 beam 5에서 1.96 GiB, beam 8에서 3.49 GiB였다. 이 조건에서는 beam을 넓힐 품질 이득이 확인되지 않았다. [실험 04](reports/04-beam-longbench.md)
- **검증 가능한 과제에서의 결과** — 별도 8K Countdown 통제 실험의 검증 세트 48건에서 산술 검증 후 beam 1·5·8의 정답은 19·25·27건이었다. GPU KV 피크 시 중복 prefix KV는 beam 5에서 1.73 GiB, beam 8에서 3.09 GiB였다. 이 사례는 후보의 정답 여부를 추론 시점에 판별할 수 있을 때 넓은 beam의 품질 이득과 메모리 부담이 함께 발생하는 조건을 보여준다. [실험 05](reports/05-countdown-verifier-beam.md)
- **BIRD-SQL·REPOCOD Background 결과** — Beam 1·5·8에서 BIRD 실행 정답은 6·7·8/18건, REPOCOD 테스트 통과는 모두 3/12건이었다. Beam 5의 GPU KV 피크 시 중복 상주는 각각 1.99·2.06 GiB, 모든 활성 beam 선택 기준 R5는 49.2·44.1%였다. 정답률과 같은 실행의 KV 선택·동시 miss를 각 보고서에 연결했다. [BIRD-SQL](reports/06-background-bird.md) · [REPOCOD](reports/07-background-repocod.md)
- **공유 버퍼 필요성 판단** — Beam 1 대비 품질 이득이 확인되는 최소 beam 폭을 후속 비교에 사용한다. 그 폭에서 중복 상주 KV가 GPU 예산을 얼마나 차지하는지 보고, A→B에서 **같은 품질과 비슷한 CPU→GPU 전송량을 유지하는 데 필요한 최소 hot buffer 예약량**을 비교한다. 품질 이득이나 메모리 절감 여지가 작으면 측정 결과를 그대로 보고한다.

**3. Top-K 패턴 공유 측정**

- 품질 이득이 확인된 beam 폭의 실행과 LongBench v2 메모리 비교 실행에서 **매 스텝 함께 디코딩한 활성 beam 전체**의 선택을 수집한다. 부모가 같은지로 거르지 않는다. 각 layer에서 실제 KV ID 기준으로 **선택 중복률 R2부터 활성 beam 전체의 중복률까지**와 **동시에 미스가 난 KV의 중복 전송 바이트**를 계산한다. 서로 다른 beam의 같은 위치는 같은 KV를 가리킬 때만 합친다. Quest 페이지별 선택, hot buffer 중복 상주, 실제 전송 바이트를 각각 집계한다.
- **제시할 결과:** Beam 폭별 최종 품질과 GPU KV 메모리를 나란히 보여주는 그림 1개와, top-K 선택 중복·hot buffer 중복 상주·동시 미스를 비교하는 그림 1개. 기존 Quest 파일럿의 TOP 8 결과는 동기 자료로 남긴다. [Quest 파일럿의 활성 TOP 8 결과](reports/01-quest-pilot.md#활성-top-8-전체의-kv-페이지-공유)

### 3.2 Solution

| 비교군 | 바꾸는 부분 |
|---|---|
| **A. vLLM + Quest + HiSparse 기반 offload + Beam Search** | 기본 prefix caching과 기존 hot buffer를 사용하는 베이스라인 |
| **B. A + Shared buffer** | 요청·레이어·KV head별 입력 prefix hot buffer를 한 벌 둔다. 각 스텝에서 여러 beam이 선택한 동일 prefix KV를 한 번 로드해 재사용한다. 현재 구현은 최대 512 prefix 페이지를 지원한다. |
| **C. B + 생성 KV 공유** | 가지치기 뒤 모든 활성 beam의 공통 경로에서 완성된 생성 KV 페이지를 GPU에 한 벌 유지. 현재 생성 중인 페이지와 공통 경로 밖의 페이지는 beam별로 유지 |

- **BIRD-SQL·REPOCOD A/B 실측** — Beam 5에서 30문항의 최종 후보·EOS와 채점에 제출한 출력이 전부 일치했다. BIRD-SQL·REPOCOD의 GPU KV 할당 피크 중앙값이 각각 58.4%·57.5%, CPU→GPU 전체 전송량은 80.7%·88.0% 줄었다. [Shared prefix A/B 결과](reports/08-shared-prefix-ab.md)
- **BIRD-SQL·REPOCOD A/B/C 실측** — Beam 5에서 기존 30문항의 최종 후보·EOS, 채점 출력, 활성 경로가 모두 일치했다. B→C의 문항별 GPU KV 피크 절감량 중앙값은 BIRD-SQL 6.33 MiB, REPOCOD 4.22 MiB였다. 두 구성의 CPU→GPU KV 전송량은 모든 스텝에서 같았다. [생성 KV 공유 결과](reports/09-shared-generated-abc.md)
- **공유 버퍼 효과(A→B)** — 품질 이득이 확인된 beam 폭에서 동일 평가 입력과 출력 선택 규칙을 사용한다. 동일 top-K, CPU KV 예산, prefix caching 설정에서 hot buffer 예산을 바꿔 가며 **같은 품질과 비슷한 CPU→GPU 전송량을 유지하는 최소 예약량**을 비교한다. 고정 길이 성능 비교에는 LongBench v2 **8K·16K / 256스텝**을 사용하고 GPU hot buffer 예산을 맞춘다. **GPU DRAM 읽기 바이트/스텝, CPU→GPU 바이트/스텝, 전체 decode 스텝 지연 p50·p95, 출력 tokens/s**를 측정한다. 공유 후보를 찾고 hot slot을 갱신하는 시간도 전체 지연에 포함한다.
- **긴 생성 후속 실험(A/B/C)** — [LongBench-Write](https://github.com/THUDM/LongWriter/blob/main/evaluation/longbench_write.jsonl)에서 **2,000~4,000단어를 요구하는 영어 프롬프트 12건**을 seed 42로 고정한다. Width **5**, 최대 **4,096 출력 토큰**, EOS 허용으로 실제 긴 생성을 실행한다. **256·1,024·4,096 생성 토큰**에서 KV 점유량과 전송량을 비교하고, 각 지점에 도달한 프롬프트 수도 함께 적는다. 새로 공유한 완성 페이지 수와 **공통 prefix 탐색·참조 갱신·페이지 이동 시간**을 따로 잰다.
- **생성 KV의 CPU offload 후속 설계** — GPU에서 빠진 공유 생성 페이지를 CPU에 한 벌 두고, 같은 스텝에 여러 beam에서 미스가 나면 한 번 가져와 함께 사용하는 경로를 검토한다.
- **정확성 통과 기준:** A에서 수집한 query와 top-K를 고정해 B·C에 재생한다. **beam별 KV ID와 토큰 마스크의 완전 일치**를 요구하고, attention 출력과 다음 토큰 log-prob를 비교한다. 수치 비교는 FP32로 변환해 우선 `atol=1e-3, rtol=1e-2`를 적용한다. A를 3회 반복해 이 기준이 베이스라인 변동을 설명하는지 먼저 확인하고, B·C 결과를 보기 전에 기준을 고정한다. 이후 EOS를 허용한 실제 생성에서 **최종 1위 beam의 토큰열과 EOS 위치**를 A/B/C로 비교하고, LongBench v2의 **객관식 정답률**도 함께 기록한다. 두 최적화의 최종 출력이 같다고 보고하려면 평가 입력의 **최종 토큰열과 EOS가 100% 일치**해야 한다. 차이가 나면 일치율과 첫 불일치 스텝 및 후보 점수차를 기록한다.
- **비교표:** A/B/C마다 동일 입력으로 **워밍업 1회, 측정 3회**를 수행한다. 결과표에 **출력 일치율, CPU·GPU 피크 KV, GPU DRAM 읽기, CPU→GPU 전송, decode p50·p95, 처리량, 추가 관리 시간**을 나란히 놓는다. Nsight 프로파일링은 지연 측정과 별도 실행으로 수집한다.


### 3.3 Countdown·BIRD 대규모 검증

2026-11-28에 고정한 계획으로 Countdown 새 holdout 1,024문항과 BIRD dev 1,534문항을 평가한다. A의 beam 1·5·8 품질 비교와 beam 5의 A/B/C 출력 일치·메모리·전송량을 전 문항에서 측정한다. 별도 층화 표본에서 워밍업 1회·측정 3회의 clean latency와 beam 확장을 비교한다. [평가 계획 및 결과](reports/13-large-countdown-bird.md), [고정 설정](configs/large-countdown-bird.json), [실행 상태](results/large-countdown-bird/progress.json)를 확인한다. 기존 자기평가·PRM 방식은 사용하지 않는다.

### 3.4 D/E attention 커널

D는 prefix 페이지를 직접 읽고 E는 같은 KV head의 beam query를 묶어 읽기를 공유한다. Countdown·BIRD 각 2문항, beam 5에서 반복 지연과 고정 query 수치 오차를 비교했다. 1위 후보는 같았고 하위 후보 차이가 있었으며 실제 호출 피크 메모리 개선은 확인되지 않았다. [결과와 재현](reports/14-attention-de.md)

D/E 임시 메모리 최적화에서는 페이지 점수를 64페이지씩 계산하고 HiSparse 주소표를 커널에 직접 전달했다. 실제 고정 query에서 호출 추가 피크가 약 130 MiB에서 15–16 MiB로 줄었다. 동일 4문항의 반복 측정에서 수정 전 D/E와 후보·점수가 완전히 같았다. 요청 전체 피크는 prefill이 지배했다. [후속 결과](reports/15-attention-de-compact.md)

### 3.5 전체 D/E 후속 평가

현재 compact D/E 설정을 고정해 기존 Countdown 1,024·BIRD 1,534문항에서 beam 5의 품질·메모리·전송 5,116건을 평가한다. A/B/C 전체 원본을 재사용하고 동일 층화 표본·beam 1·5·8의 A–E clean 지연 1,440회와 워밍업 480회를 새로 측정한다. 후보·선택 답·페이지 경로 차이를 기록하고 기존 산술 검증기·SQL voting을 사용한다. [진행 상태](results/large-countdown-bird-de/progress.json) · [고정 설정과 해시](results/large-countdown-bird-de/setup.json). 완료 시 reports/16-large-countdown-bird-de.md와 CSV·그림을 생성한다.

2026-12-01 19:49 KST에 D/E 전체 5,116건과 새 A–E 지연 1,440회·워밍업 480회가 완료됐다. [전체 A–E 결과](reports/16-large-countdown-bird-de.md)와 [Background·Method·Evaluation 통합 보고서](reports/17-shared-kv-attention-research.md)에 품질·메모리·전송·속도·출력 일치와 구조 그림을 정리했다. Beam 5에서 D/E는 A 대비 Countdown 약 1.60·1.68배, BIRD 약 2.17·2.15배였다. 정답률 paired 변화 구간은 0을 포함했고, beam 1에서는 D/E의 속도 저하가 관찰됐다.
