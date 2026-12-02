# Quest top-K KV 페이지 중복률 파일럿

[보고서 색인](README.md) · [후속 vLLM 베이스라인](02-vllm-baseline.md)

GSM8K train 32문제의 자연 beam에서 분기 후 첫 4스텝의 **논리적 KV 읽기 절감 상한 중앙값**은 **64.46% (95% CI 64.19–64.80%)**였다. 초기 판정 기준인 25%를 넘었다.

같은 프롬프트·깊이에서 부모가 서로 다른 대조군을 확보한 8개 프롬프트의 짝 비교 차이는 **+3.22%p (95% CI 1.27–3.84%p)**였다. 이 비교에 포함된 group-step은 11개였다. 같은 32개 입력에서 부모 배정을 고정해 수행한 보조 비교의 짝 차이는 **+2.70%p (95% CI 0.85–3.64%p)**였다. 두 비교의 부트스트랩 신뢰구간 하한이 모두 0보다 컸다.

## 자연 beam 결과

| 분기 후 스텝 | R2 | R3 | R4 | 적격 프롬프트 | 생존/관찰 대상 group-step | 매칭 group-step |
|---|---:|---:|---:|---:|---:|---:|
| 1–4 | 64.46% | 58.98% | 48.44% | 32 | 143/185 | 11 |
| 5–8 | 64.32% | 58.68% | 48.38% | 23 | 48/173 | 0 |
| 9–16 | 63.32% | 57.37% | 46.38% | 6 | 25/314 | 0 |

분기 후 9–16스텝에서는 네 형제 경로가 모두 살아 있는 프롬프트가 6개였다. 이 구간 결과는 해당 생존 경로의 관측치다. 대조군이 부족한 자연 beam을 보완하기 위해 최고 점수 부모에서 네 형제를 분기시키고, 나머지 네 부모에서 각각 한 경로를 생성하는 보조 실험을 첫 4스텝에 적용했다. 보조 실험은 같은 입력에서 분기 구조를 통제한 비교다.

## 활성 TOP 8 전체의 KV 페이지 공유

부모 관계와 관계없이 매 스텝 함께 실행된 활성 beam 8개 전체를 집계했다. 32문제의 16스텝에서 512개 배치를 분석했다. Rt는 t개 이상의 beam이 고른 페이지를 한 번만 읽을 때 전체 논리적 KV 읽기량에서 줄일 수 있는 비율이다. 각 값은 프롬프트별 절감률의 중앙값이다.

| 생성 스텝 | R2 | R3 | R4 | R5 | R6 | R7 | R8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1–4 | 79.75% | 77.58% | 74.21% | 69.83% | 64.53% | 57.84% | 47.73% |
| 5–8 | 79.58% | 77.19% | 73.67% | 69.42% | 63.86% | 57.11% | 47.11% |
| 9–16 | 79.25% | 76.95% | 73.50% | 69.09% | 63.70% | 56.55% | 46.61% |
| 전체 1–16 | 79.49% | 77.28% | 73.94% | 69.54% | 64.17% | 57.30% | 47.40% |

**첫 1–4스텝의 R8은 47.73%였다.** TOP 8이 모두 고른 페이지는 한 번만 가져와 여덟 beam이 함께 쓰면 된다. 이 공유만으로 각 beam이 독립적으로 읽을 때보다 전체 KV 읽기량을 이론상 절반 가까이 줄일 수 있다는 뜻이다. 47.73%는 관측된 절감률의 중앙값이며, 스텝마다 보장되는 최소 절감률과 실제 GPU 전송량은 별개의 지표다.

[스텝별 CSV](../results/active_beams/by_step.csv) · [집계 및 95% 신뢰구간](../results/active_beams/summary.json)

## 실행과 검증

- `default` Docker의 `/workspace/Develop/aisys_team` 안에서 실행했다. 장치는 RTX PRO 4000 Blackwell이며, CUDA 13.0과 PyTorch 2.10.0+cu130을 사용했다.
- Mistral-7B-Instruct-v0.3 FP16, seed 42, 8,192토큰 prefix, beam width 8, 형제 4개, 16토큰 페이지, 64페이지 예산을 사용했다. 예산에는 항상 읽는 tail 1페이지가 포함되며, 첫 두 layer는 dense로 실행했다. 배경 문서는 NarrativeQA 20개와 GovReport 12개였다. 세 체크포인트 shard의 SHA-256을 검증했다. [실행 설정](../configs/pilot.json)
- 공식 Quest estimator와 top-k CUDA 커널의 독립 실행을 확인한 뒤 파일럿을 시작했다. 전체 CUDA 확장도 CUDA 13에서 컴파일·로딩했고, GPU에서 페이지 점수와 top-k 및 sparse attention 출력을 대조했다. FP16 합성 검증의 top-k 일치율은 99.06%였고, 같은 페이지에 대한 attention 최대 절대 오차는 0.000122였다. 빌드 로그（`runs/setup/quest-build-native.log`） · [수치 대조](../results/setup/quest-parity.json)
- 파일럿의 beam은 PyTorch Quest 참조 구현의 sparse attention logits로 진행했다. 집계는 GQA의 KV head 안에서 query head별 페이지 선택을 합집합으로 만든 뒤, 브랜치 사이에서 동일 KV를 재사용한다고 가정했다. R2·R3·R4는 sparse layer에서의 논리적 읽기량을 기준으로 계산했다. 실제 GPU DRAM·PCIe 전송량과 지연은 후속 시스템 계측이 필요하다.

[자연 beam 통계](../results/pilot/summary.json) · [스텝별 CSV](../results/pilot/by_step.csv) · [그래프](../assets/pilot/overlap.svg) · [보조 매칭 통계](../results/matched/summary.json) · 실행 로그（`runs/setup/pilot.log`） · [패키지 버전](../results/setup/requirements.lock)

### 재현

작업 루트에서 bash src/run_pilot.sh로 파일럿을 실행한다. 활성 TOP 8 집계는 환경을 불러온 뒤 .venv/bin/python src/analyze_active_beams.py로 재생성한다.

[파일럿 실행 스크립트](../src/run_pilot.sh) · [활성 TOP 8 집계 코드](../src/analyze_active_beams.py)
