"""Build the readable research report from finalized, verified measurements."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path('runs/large-countdown-bird-de')
OUT=Path('reports/17-shared-kv-attention-research.md')

def read(path):
    return json.loads(path.read_text())

def percent(part,total):
    return 100*part/total if total else 0

def main():
    s=read(ROOT/'summary.json');assert s['complete']
    completion=read(ROOT/'pipeline-exit.json');assert completion['completed'] and completion['exit_code']==0
    with (ROOT/'tables/per-question-system.csv').open() as handle:sysrows=list(csv.DictReader(handle))
    def quality(name,variant):
        return next(r for r in s['quality'] if r['benchmark']==name and r['variant']==variant and r['group']=='all')
    def system(name,variant):
        return next(r for r in s['systems'] if r['benchmark']==name and r['variant']==variant)
    def speed(name,variant,width=5,left='a'):
        return next(r for r in s['latency'] if r['benchmark']==name and r['width']==width and r['left']==left and r['right']==variant)
    def image(name,caption):
        return f'\n![{caption}](../runs/research-report/figures/{name}.png)\n\n{caption}\n'
    text='''# Beam Search의 공유 KV 버퍼와 Attention 최적화

**A가 이 연구의 baseline이다.** A는 Qwen3-4B에서 vLLM·Quest·HiSparse로 beam search를 실행하며, 각 beam이 GPU hot buffer를 따로 갖는다. B·C는 KV를 저장하는 방식을, D·E는 C의 공유 페이지로 attention을 계산하는 방식을 바꾼다.

평가 완료 2026-12-01 19:49 KST

입력 KV 공유로 beam 5의 KV 버퍼·생성 저장 피크 중앙값은 약 59%, 전체 decode KV H2D는 약 77–79% 줄었다. 최종 D/E의 A 대비 decode speedup은 Countdown 1.60·1.68배, BIRD 2.17·2.15배였다. 정답률의 paired 변화 구간은 모두 0을 포함하며 출력 토큰은 일부 달라졌다. Beam 1에서는 D/E가 약 1.6배 느려지는 결과도 확인했다.

## Background

### 연구 질문과 실험의 출발점

Beam search는 여러 생성 경로를 함께 유지한다. 각 경로가 서로 다른 query를 만들더라도 긴 입력에서 참조하는 KV 페이지는 상당 부분 겹칠 수 있다. 이때 경로마다 같은 입력 KV를 GPU에 보관하고 옮기는 비용이 발생한다. 연구 목표는 **여러 beam이 참조하는 KV를 공유해 메모리와 전송 비용을 줄이고, attention 계산 중에도 이 공유를 활용해 decode 지연을 줄이는 것**이다.

처음 계획은 세 질문으로 나뉜다. Beam을 넓혔을 때 실제 출력 품질이 좋아지는지, 활성 beam들이 같은 KV 페이지를 얼마나 선택하는지, 이 중복을 제거했을 때 메모리와 실행 시간이 얼마나 달라지는지 확인한다. 품질 이득이 있는 작업에서 시스템 비용을 비교해야 beam을 유지할 이유와 최적화의 효용을 함께 설명할 수 있다.

초기 Mistral-7B 파일럿에서는 beam 8이 선택한 페이지를 한 번씩 읽는다고 가정할 때, 첫 1–4 decode 스텝의 논리적 중복 읽기 절감 상한 R₂가 79.75%, 모든 beam이 선택한 페이지에 해당하는 R₈이 47.73%였다. 이 수치는 공유 기회를 보여준다. 실제 메모리·전송·지연은 뒤의 시스템 평가에서 측정한다. 초기 파일럿과 본평가는 모델과 입력 구성이 다르다. [초기 페이지 중복 분석](01-quest-pilot.md)

### 품질 이득이 확인되는 작업으로 평가 범위 확정

LongBench v2 단일 문서 QA 24건의 초기 실험에서는 greedy가 8건, token beam 5·8이 각각 4건을 맞혔다. 별도 step beam과 자기평가·PRM 실험에서도 이 설정의 개선 근거를 확보하지 못했다. 이후 후보의 타당성을 추론 중 검증할 수 있는 Countdown과 SQL 실행 결과를 활용할 수 있는 BIRD를 시스템 비교 대상으로 선택했다. [LongBench 결과](04-beam-longbench.md) · [자기평가](10-self-eval-longbench.md) · [PRM](11-prm-longbench.md)

Countdown에서는 주어진 수를 한 번씩 사용하고 정확한 유리수 연산 결과가 목표값과 같은지 검사할 수 있다. BIRD에서는 생성 SQL을 읽기 전용 SQLite에서 실행하고, 같은 결과를 반환하는 고유 SQL의 득표수로 후보를 선택할 수 있다. 이 선택 방식에서 beam 폭에 따른 품질을 먼저 확인했다.

| 과제 | Beam 1 | Beam 5 | Beam 8 |
|---|---:|---:|---:|
| Countdown 최종 정답률 | 24.41% | 44.43% | 48.83% |
| BIRD 내부 실행 정답률 | 41.50% | 45.75% | 46.67% |

Countdown 분모는 1,024문항, BIRD는 gold SQL 실행이 가능한 1,530문항이다. Beam 1→5의 paired 정답률 변화는 Countdown +20.02%p, BIRD +4.25%p였다. Sampling 없이 logits의 log-softmax를 누적한 원래 token beam으로 후보를 생성했다. 별도 temperature scaling과 길이 정규화는 적용하지 않았다. 각 작업의 검증·선택 규칙을 적용한 결과다. [전체 beam 품질 평가](13-large-countdown-bird.md)

![Beam 폭에 따른 품질과 KV 비용](../runs/large-countdown-bird/figures/quality-memory.png)

그림 1. Beam 폭에 따른 최종 선택 품질과 KV 저장 비용. 위쪽은 원점수 1위와 검증·투표 후 선택의 차이를, 아래쪽은 beam 폭에 따라 늘어나는 KV 버퍼·생성 저장량을 보여준다.

이 결과를 바탕으로 주 비교 폭을 5로 고정하고, beam 1과 8에서는 지연의 확장 양상을 추가로 측정한다. 이후 A~E의 품질은 동일 문항·동일 선택 규칙으로 다시 확인한다.

### 기반 기술과 설계의 위치

Quest는 페이지별 Key의 최솟값·최댓값과 현재 query로 중요한 KV 페이지를 고르는 방법이다. 본 실험에서는 이 선택 규칙을 유지하고, 선택된 페이지를 저장·전송·읽는 경로를 단계별로 바꾼다. [Quest 원 논문](https://arxiv.org/abs/2406.10774)

HiSparse는 CPU KV 원본과 GPU hot cache 사이의 residency·miss 처리를 제공한다. 본 연구는 기존 vLLM worker의 runtime을 사용하며, beam들이 요청한 prefix 페이지를 공유 버퍼에 연결한다. [vLLM 0.34 HiSparse 구조](https://docs.vllm.ai/en/v0.34.0/design/hisparse/)

공유 prefix와 개별 suffix의 attention을 분해하고 여러 query를 묶어 K/V 읽기를 재사용하는 선행 연구로 Hydragen이 있다. 이 보고서의 D/E는 query별 Quest 선택 마스크와 HiSparse 주소표, 활성 beam의 생성 KV 공유를 연결해 검증한 구현이다. [Hydragen 원 논문](https://arxiv.org/abs/2402.05099)

## Method

### 1. Shared buffer 최적화 · A, B, C

#### A · Baseline에서 같은 KV 페이지가 beam마다 중복 저장되는 이유

그림 2는 프로젝트 계획도의 아래쪽 사례를 한 시점에서 멈춘 것이다. 살아남은 세 beam은 같은 입력 페이지를 모두 선택했고, 첫 분기 뒤 같은 16토큰 생성 페이지를 완성한 다음 서로 다른 토큰을 생성한다. A에서는 같은 입력 페이지와 공통 생성 페이지가 beam마다 중복 저장된다. B는 입력 페이지를 공유하고, C는 공통 경로의 완성된 생성 페이지까지 공유한다. 그림의 슬롯 수는 이 예시에 표시한 페이지만 센 값이다.

'''
    text+=image('method-overview','그림 2. 위에는 모든 구성에 공통인 생존 beam 경로를 한 번 표시하고, 아래에는 A·B·C의 실제 GPU 페이지 배치를 나란히 비교했다. ×는 탈락한 경로다. 입력 페이지와 공통 경로의 완성 페이지를 언제 공유하는지 비교한다. 아래 상자 하나는 GPU 페이지 하나다.')
    text+='''
모든 구성은 Quest로 query head별 과거 페이지를 고르고, HiSparse로 CPU에 저장된 입력 KV의 필요한 행을 GPU에 가져온다. 16토큰을 한 페이지로 묶고, query head마다 과거 63페이지와 현재 tail을 사용한다. 입력 prefix는 모든 beam이 공유하는 원래 입력이며, 생성 KV는 decode 중 쌓이는 경로별 이력이다. Hot buffer는 CPU 원본 중 필요한 KV를 GPU에 보관하는 공간이고, tail은 현재 채우는 중인 마지막 페이지다.

Quest는 각 페이지의 Key min/max와 query 부호를 이용해 `Σ_d [max(q_d, 0) × Kmax_d + min(q_d, 0) × Kmin_d]` 점수를 계산한다. 각 query head는 점수가 높은 과거 63페이지를 고르고 현재 tail을 더한다. 이 선택 집합을 기준으로 아래의 저장·계산 경로가 동작한다.

| 구성 | Prefix 저장 | 생성 KV 저장 | Attention 계산 |
|---|---|---|---|
| **A (baseline)** | Beam별 hot buffer | Beam별 이력 | 선택 K/V를 모아 batched SDPA |
| B | 요청·레이어·KV head별 공유 hot buffer | Beam별 이력 | 선택 K/V를 모아 batched SDPA |
| C | B와 같은 prefix 공유 | 모든 활성 beam의 공통 완성 페이지 공유 | 선택 K/V를 모아 batched SDPA |
| D | C와 같은 저장 구조 | C와 같은 공유 조건 | 물리 페이지에서 직접 읽는 query별 attention |
| E | C와 같은 저장 구조 | C와 같은 공유 조건 | 같은 KV head의 query들을 묶어 K/V 타일 읽기 재사용 |

최종 D/E에는 64페이지 단위 점수 계산과 주소표 직접 전달도 함께 적용한다. A→B는 입력 KV의 저장·전송 공유, B→C는 생성 KV 저장 공유, C→D는 prefix K/V staging 제거, D→E는 attention 내부의 K/V 타일 재사용을 비교한다. 최종 D/E의 속도에는 점수·주소 처리 최적화의 효과도 포함된다.

#### B — 입력 prefix를 공유 hot buffer에 한 벌 유지

A는 각 beam의 hot buffer에 같은 입력 KV가 들어갈 수 있다. B에서는 레이어·KV head별로 beam들의 요청을 합친다. 예를 들어 beam 1이 {p1, p3}, beam 2가 {p1, p2}, beam 3이 {p1, p4}를 골랐다면 입력 요청 집합은 {p1, p2, p3, p4}가 된다. p1이 GPU에 없으면 한 번 가져오고, 각 beam은 같은 물리 슬롯을 참조한다. 이미 상주한 페이지는 다시 옮기지 않는다.

공유는 일부 beam끼리만 겹치는 페이지에도 적용한다. 각 query는 자신이 선택한 페이지 집합을 유지하며, 합집합 전체에 attention을 수행하지 않는다. 합집합은 residency와 전송을 결정하는 데 사용한다.
'''
    text+=image('method-shared-buffer','그림 3. 여러 beam의 prefix 요청을 KV head별로 합치고, CPU→GPU miss를 공유 버퍼에 한 번씩 반영하는 흐름. query별 선택 집합과 저장 요청의 합집합을 함께 표시했다.')
    text+='''
그림 2의 물리 슬롯 표기는 PagedAttention 논문 그림 9의 beam 분기와 블록 공유 표현을 참고했다. 본 구현에서 생성 페이지를 공유하는 조건은 모든 활성 beam에 공통인 완성 페이지다. [PagedAttention, 그림 9](https://arxiv.org/html/2309.06180)

현재 A는 beam·레이어·KV head당 최대 과거 252페이지를 예약한다. B~E는 입력 prefix의 최대 512페이지를 공유 저장한다. 따라서 본 비교에는 중복 제거와 더 넓어진 고유 페이지 상주 범위의 효과가 함께 들어간다. 입력이 8K인 현재 범위에서 공유 prefix 캐시는 전체 입력을 담을 수 있다.

#### C — 가지치기 후 공통 생성 페이지 승격

생성 경로가 갈라졌다가 일부 후보가 가지치기되면, 살아 있는 모든 beam이 더 긴 공통 조상 경로를 가질 수 있다. C는 매 decode 스텝의 가지치기 이후 모든 활성 경로의 공통 부분을 찾고, 완성된 생성 페이지를 공유 영역으로 승격한다. 살아남은 부모의 기존 KV를 복사해 공유 사본으로 삼는다.

공유 가능한 길이는 다음 조건으로 정한다.

`공유 토큰 수 = 16 × floor(min(공통 경로 길이, 현재 경로 길이 − 1) / 16)`

공통 경로 안에서도 아직 완성되지 않은 페이지와 현재 생성 중인 tail은 private로 유지한다. 공통 경로 밖의 branch도 beam별 이력으로 유지한다. 현재 구현은 **모든 활성 beam에 공통인 경로**를 대상으로 한다.
'''
    text+=image('method-generated-sharing','그림 4. PROJECT_OVERVIEW.md의 분기 예시를 공통 양식으로 다시 그렸다. 위에서는 첫 분기의 여러 갈래가 살아 있어 입력까지만 공유한다. 아래에서는 × 표시한 가지가 탈락해 연두색 구간이 모든 생존 beam의 공통 이력이 된다. C는 이 구간에서 완성된 16토큰 페이지를 공유한다.')
    text+='''
Qwen3-4B는 36레이어, KV head 8개, head dimension 128을 사용한다. BF16 K와 V를 합친 16토큰 페이지 하나는 전체 레이어에서 2.25 MiB다. Beam 5에서 동일 페이지의 GPU 사본 수를 5개에서 1개로 줄이면 9 MiB를 절약한다. 공유가 생기는 시점과 전체 실행의 피크 시점은 다를 수 있으므로, 같은 스텝의 절감량과 문항별 피크 절감량을 각각 기록한다.

### 2. 공유 버퍼를 읽는 attention 커널 최적화 · D, E

C에서는 동일 입력 페이지가 GPU에 공유 저장되어도 attention 입력을 만들 때 세 query가 각각 P를 모은다. D는 이 복사를 없애고, E는 한 프로그램에서 읽은 타일을 여러 query 계산에 쓴다. 그림 5는 같은 페이지 선택을 세 구현에서 추적한다.

#### D — Direct Read from Shared GPU Buffer

B/C의 attention 호출은 beam들을 이미 배치로 묶고 있다. 다만 attention 직전에 각 query가 고른 K/V를 모아 `[beam, query head, selected token, head dimension]` 모양의 입력 텐서를 만든다. 같은 물리 페이지를 여러 query가 고르면 이 중간 텐서에 같은 K/V가 반복해서 들어갈 수 있다.

D는 HiSparse가 만든 논리→물리 주소표를 Triton attention 커널에 넘긴다. 커널은 query의 선택 마스크를 보고 공유 hot buffer에서 필요한 prefix K/V 타일을 직접 읽는다. Prefix를 32페이지 단위로 나누고 각 chunk에서 online softmax의 출력과 정규화 정보를 계산한다. 중간 prefix K/V staging 텐서를 제거하고, query별 계산 타일을 유지한다.

#### E — Grouped Attention for K/V Tile Reuse

GQA에서는 여러 query head가 하나의 KV head를 참조한다. E는 여기에 beam 축을 더해 같은 KV head에 속한 `beam × GQA query head`를 한 query 타일로 묶는다. 한 GPU 프로그램이 prefix K/V 타일을 읽고, 여러 query와의 점수 및 가중합 계산에 재사용한다. 점수 계산은 `Q_group × K_tileᵀ` 형태의 행렬 연산을 사용한다.

Query마다 선택한 페이지가 다르므로 개별 마스크를 유지한다. 같은 K/V를 읽더라도 query별 attention 점수와 softmax 정규화는 각각 계산한다. 공유 캐시를 두는 B/C와, 커널 내부에서도 읽은 타일을 재사용하는 E의 차이가 여기에 있다.
'''
    text+=image('method-attention-kernel','그림 5. q1~q3은 모두 P를 선택하고 q2만 R도 선택한다. C의 색칠한 칸은 모아 둔 K/V를, D·E에서는 각 query의 선택 마스크를 뜻한다. 테두리는 GPU 프로그램 하나의 계산 범위다. E에서도 각 행은 따로 정규화한다.')
    text+='''
Hydragen 그림 2는 여러 query가 공통 prefix를 행렬 연산으로 처리하는 원리를 보여준다. 여기서는 같은 KV head에 속한 query를 묶고, 각 행에 Quest 선택 마스크를 적용한다. [Hydragen, 그림 2](https://arxiv.org/html/2402.05099v1#S1.F2)

#### Prefix와 생성 영역의 attention 결과 결합

D/E는 prefix chunk들의 출력과 생성 이력의 출력을 각각 계산한 뒤 log-sum-exp로 합친다. 부분 영역 i의 정규화된 출력이 Oᵢ, softmax 분모의 로그가 Lᵢ라면 전체 정규화 정보는 `L = logsumexp(L₁, L₂, …)`이며, 최종 출력은 `Σᵢ exp(Lᵢ − L) Oᵢ`다.

각 부분의 확률 질량을 반영하므로 prefix와 생성 이력 전체를 한 번에 attention한 수학적 결과에 대응한다. 구현에서는 BF16 연산 순서가 달라질 수 있다. 따라서 attention 오차 기준과 실제 beam 출력 일치를 모두 확인한다. 생성 영역은 현재 짧은 출력 범위에 맞춰 별도 PyTorch 연산으로 계산한다.
'''
    text+=image('method-softmax-merge','그림 6. Prefix chunk와 생성 이력에서 얻은 출력·log-normalizer를 결합하는 과정. 부분 출력의 단순 평균 대신 각 영역의 softmax 분모를 반영한다.')
    text+='''
#### 페이지 선택·주소 처리의 임시 메모리 제한

첫 D/E 파일럿에서는 staging 텐서를 없애도 attention 호출 전체의 추가 피크가 약 129–130 MiB였다. 페이지 점수 계산에서 min/max 통계를 query head별 전체 페이지·차원으로 펼치는 작업이 피크를 만들었다. 이를 64페이지씩 계산하도록 바꾸고 작은 페이지 점수 배열만 남긴다. 기존 PyTorch reduction 순서와 stable 정렬을 유지한다.

주소 처리에서는 물리 주소표를 query별 토큰 인덱스로 펼친 뒤 주소표로 재구성하던 중간 단계를 제거한다. HiSparse 주소표를 커널에 바로 전달하고, 생성 영역의 선택 마스크도 페이지 단위로 만든다.
'''
    text+=image('method-workspace','그림 7. 최종 D/E의 임시 메모리 최적화. 점수 계산의 동시 작업 범위를 제한하고, 주소표를 직접 전달해 query별 토큰 주소의 중간 표현을 줄였다.')
    text+='''
같은 실제 query 6건의 재생 검증에서 페이지 선택 추가 피크 중앙값은 119.8→15.3 MiB, 주소 처리는 5.26→1.40 MiB였다. 전체 호출 추가 피크는 약 130 MiB에서 15–16 MiB로 줄었다. 이 수치는 각 과제 0번 문항의 첫 세 스텝·첫 레이어에서 측정한 커널 검증 결과다. 전체 데이터셋의 요청 피크는 Evaluation에서 따로 다룬다. [고정 query 검증 원본](15-attention-de-compact.md)

## Evaluation

### 환경·데이터·비교 절차

| 항목 | 고정 조건 |
|---|---|
| 모델 | Qwen3-4B BF16, revision `1cfa9a7208912126459214e8b04321603b3df60c` |
| 장비 | RTX PRO 4000 Blackwell 24GB 한 장, CUDA 13.0 |
| 실행 | vLLM 0.34.0, eager 오프라인 beam worker |
| vLLM upstream | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` |
| Sparse 설정 | 16토큰 페이지, query head당 과거 63페이지 + tail |
| 입력·출력 | 입력 최대 8,192토큰, Countdown 최대 40·BIRD 최대 192 출력 토큰, EOS 허용 |
| 주 비교 | Beam 5에서 동일 문항의 A~E 품질·메모리·전송 |
| 지연 확장 | Beam 1·5·8, 동일 층화 표본, 워밍업 1회·측정 3회 |
| 재현 | Seed 42, 모델·데이터 revision, 입력·소스 해시, 패키지·GPU 기록 저장 |

Countdown은 기존 평가·예시와 피연산자 멀티셋이 겹치지 않는 1,024문항이며 3개·4개 피연산자가 각각 512건이다. BIRD는 스키마 전체가 8K 상한에 들어오는 dev 문항 1,534건을 사용한다. 원래 A/B/C 전체 12,790건 평가에 D/E beam 5의 5,116건을 추가했다. 새 A~E 지연 측정은 1,440회, 워밍업은 480회다.

Countdown은 유효한 식 중 모델 점수 1위를 선택하고 유효한 식이 없으면 원점수 1위를 제출한다. BIRD는 실행 가능한 고유 SQL의 결과 행 집합에 투표하고 동점은 모델 순위로 해결한다. 정답 SQL은 선택이 끝난 후 채점에 사용한다. SQL timeout은 3초, 최대 반환 행은 100,000개다. BIRD 점수는 프로젝트 내부의 unordered row-set 실행 일치 지표다.

메모리·전송 본평가와 clean 지연 실행을 나눴다. 지연에서는 상세 페이지·residency·해시 계측을 끄고, 각 decode 스텝을 동기화해 wall time과 CUDA event span을 수집한다. Beam 확장·가지치기와 공통 경로 관리는 decode 시간에 포함한다. 요청 간 garbage collection은 측정 구간 밖에서 수행한다. A~E 지연은 이번 실행에서 모두 새로 수집했고, 순서는 문항·반복마다 순환하며 방향을 번갈아 적용했다.

### 전체 품질과 통계적 변화

최종 선택 정답률을 주 지표로 사용하고 원점수 1위와 후보 oracle을 함께 기록한다. Oracle은 후보 중 정답이 하나라도 있는 비율이다. 정확도 신뢰구간은 Wilson 95%, 같은 문항의 변화는 exact McNemar 및 문항 단위 paired bootstrap 10,000회로 계산했다. Bootstrap seed는 20261128이다.

| 과제 | 구성 | 최종 정답 / 채점 가능 | 정답률 [95% CI] | 원점수 1위 정답 | 후보 oracle 정답 |
|---|---|---:|---|---:|---:|
'''
    for name in ('countdown','bird'):
        for variant in 'abcde':
            r=quality(name,variant)
            text+=f"| {name.upper()} | {variant.upper()} | {r['correct']} / {r['scorable']} | {r['accuracy_pct']:.2f}% [{r['accuracy_ci_pct'][0]:.2f}, {r['accuracy_ci_pct'][1]:.2f}] | {r['raw_correct']} | {r['oracle_correct']} |\n"
    text+='\nA/B/C의 정답 수는 같았다. D/E는 Countdown에서 각각 +1·+2건, BIRD에서 +4·+1건이었으며 모든 A/C 대비 paired 정답률 변화의 95% 신뢰구간이 0을 포함했다. 이 실험에서 정답률 차이가 통계적으로 명확하게 관찰되지는 않았다.\n\n![전체 A~E 품질](../runs/large-countdown-bird-de/figures/quality-abcde.png)\n\n그림 8. 전체 문항에서 최종 선택 정답률과 Wilson 95% 신뢰구간. BIRD의 채점 불가 gold SQL은 정답률 분모에서 분리했다.\n\n'
    text+='| 과제 | 비교 | 새 정답 / 새 오답 | 정답률 변화 [95% CI], %p | McNemar p |\n|---|---|---:|---|---:|\n'
    for r in s['quality_comparisons']:
        text+=f"| {r['benchmark'].upper()} | {r['left'].upper()}→{r['right'].upper()} | {r['gains']} / {r['losses']} | {r['delta_pp']:+.2f} [{r['delta_ci_pp'][0]:+.2f}, {r['delta_ci_pp'][1]:+.2f}] | {r['exact_mcnemar_p']:.4g} |\n"
    text+='\n개별 정확도 신뢰구간의 겹침과 paired 변화의 신뢰구간은 서로 다른 통계다. 최적화에 따른 품질 변화는 동일 문항의 paired 결과로 해석한다. BIRD 난이도·이전 파일럿 노출 여부와 Countdown 피연산자 수별 결과는 전체 CSV에 제공한다.\n\n### KV 저장과 CPU→GPU 전송\n\n'
    text+='| 과제 | 구성 | KV 버퍼+생성 피크 중앙값 GiB | 유효 KV 피크 중앙값 GiB | 전체 decode KV H2D GiB | A 대비 H2D 감소 |\n|---|---|---:|---:|---:|---:|\n'
    with (ROOT/'tables/per-question-system.csv').open() as handle:sysrows=list(csv.DictReader(handle))
    for name in ('countdown','bird'):
        reference=system(name,'a')
        for variant in 'abcde':
            r=system(name,variant)
            occupied=np.median([float(x['peak_kv_stored_bytes']) for x in sysrows if x['benchmark']==name and x['variant']==variant])
            reduction=100*(1-r['total_h2d_bytes']/reference['total_h2d_bytes'])
            text+=f"| {name.upper()} | {variant.upper()} | {r['median_kv_buffer_and_generation_peak_bytes']/2**30:.4f} | {occupied/2**30:.4f} | {r['total_h2d_bytes']/2**30:.3f} | {reduction:.2f}% |\n"
    text+='''
KV 버퍼+생성 피크는 hot buffer 예약량과 최대 생성 KV 저장량의 합이다. 유효 KV 피크는 실제로 채워진 hot 행과 생성 이력이 같은 시점에 차지하는 최대 바이트다. 모델 가중치·페이지 인덱스·resolver metadata·attention 작업 공간은 별도 지표다. 전체 H2D는 HiSparse가 decode 중 복사한 유효 K/V payload의 문항별 합계다.

![A~E의 KV 메모리와 전송량](../runs/large-countdown-bird-de/figures/memory-transfer-abcde.png)

그림 9. KV 저장 비용과 전체 decode KV H2D. Prefix 공유의 효과와 생성 페이지·계산 경로 변경의 추가 영향을 같은 축에서 비교한다.

A→B에서 입력 KV 공유가 주된 저장·전송 절감을 만든다. A의 beam별 252페이지와 B~E의 공유 prefix 전체 최대 512페이지는 고유 상주 범위가 다르다. 따라서 이 감소율에는 같은 스텝의 중복 복사 제거와 이후 재복사 감소가 함께 들어 있다.

기존 A/B/C 전체 평가에서 B→C의 문항별 KV 피크 절감 중앙값은 두 과제 모두 0 MiB였다. 생성 공유가 발생한 문항은 Countdown 2.64%, BIRD 47.33%였으며, BIRD의 구성별 생성 KV 피크 중앙값은 B 33.05 MiB·C 30.30 MiB였다. 구성별 피크 중앙값의 차이와 문항별 절감량의 중앙값은 각각 계산한다. 짧은 생성과 공유 승격 시점이 C의 효과를 제한했다.

### 임시 메모리와 요청 전체 피크

고정 query 재생에서 확인한 D/E 호출 추가 피크 15–16 MiB는 attention 호출 직전 대비 allocator 증가량이다. 이전 D/E의 약 130 MiB 대비 약 88% 감소했다. 합성 18조건과 실제 query 6건에서 attention `atol=1e-3, rtol=1e-2` 기준을 통과했고, 점수·정렬 및 수정 전후 D/E 파일럿 후보·점수 일치를 확인했다.

요청 전체 피크는 prefill부터 decode까지의 최대값을 포함한다. 이번 입력 범위에서는 prefill이 피크를 지배할 수 있어, decode 작업 공간 감소가 요청 전체 피크 감소로 바로 나타나지 않는다.

| 과제 | A 요청 추가 피크 중앙값 GiB | B | C | D | E |
|---|---:|---:|---:|---:|---:|
'''
    for name in ('countdown','bird'):
        text+='| '+name.upper()+' | '+' | '.join(f"{system(name,v)['median_cuda_increment_peak_bytes']/2**30:.4f}" for v in 'abcde')+' |\n'
    text+='\n추가 피크는 모델이 이미 올라간 실행 직전 CUDA 할당량에서 증가한 바이트다. GPU 전체 사용량과 구분한다. CUDA allocator reserved는 실행 사이 캐시의 영향을 받으므로 독립 구성의 메모리 절감 근거로 삼지 않는다.\n\n### Decode 속도와 beam 확장\n\n문항별 3회 decode 시간의 중앙값을 먼저 구하고, 같은 문항에서 A 시간 ÷ 비교 구성 시간의 비율을 계산했다. 아래 속도 향상은 그 paired ratio의 중앙값이다.\n\n| 과제 | 구성 | A 대비 beam 5 speedup [95% CI] |\n|---|---|---|\n'
    for name in ('countdown','bird'):
        text+=f'| {name.upper()} | A | 1.000× |\n'
        for variant in 'bcde':
            r=speed(name,variant)
            text+=f"| {name.upper()} | {variant.upper()} | {r['speedup_median']:.3f}× [{r['speedup_ci'][0]:.3f}, {r['speedup_ci'][1]:.3f}] |\n"
    text+='\n| 과제 | Beam | C→D speedup [95% CI] | C→E speedup [95% CI] | D→E speedup [95% CI] |\n|---|---:|---|---|---|\n'
    for name in ('countdown','bird'):
        for width in (1,5,8):
            values=[speed(name,'d',width,'c'),speed(name,'e',width,'c'),speed(name,'e',width,'d')]
            text+=f'| {name.upper()} | {width} | '+' | '.join(f"{r['speedup_median']:.3f}× [{r['speedup_ci'][0]:.3f}, {r['speedup_ci'][1]:.3f}]" for r in values)+' |\n'
    text+='''
![Beam 확장과 A~E 속도](../runs/large-countdown-bird-de/figures/latency-scaling-abcde.png)

그림 10. Beam 1·5·8의 paired decode speedup과 95% 신뢰구간. Beam 5는 과제별 24문항, beam 1·8은 과제별 12문항의 고정 층화 표본이다.

Beam 5에서 E의 D 대비 paired speedup 중앙값은 Countdown 1.056배, BIRD 1.021배였고, beam 8에서는 각각 1.095배·1.087배였다. Beam 1에서는 A 대비 D/E speedup이 Countdown 약 0.61배, BIRD 약 0.64배로 감소했다. 현재 구현은 64페이지씩 점수를 계산하는 반복과 prefix chunk partial 결과를 병합하는 비용을 가진다. 이 비용의 beam 폭별 기여를 분해하는 추가 계측이 필요하다.

각 paired ratio의 중앙값을 별도로 계산하므로 A→D, A→E, D→E의 중앙값은 곱셈·나눗셈 관계를 그대로 보존하지 않는다.

최종 D/E 속도에는 직접 prefix 읽기와 제한된 페이지 점수 작업 공간, 주소 처리 변경이 함께 반영된다. D→E 표는 같은 최종 경로에서 query 묶음의 추가 효과를 보여준다. 후보·길이가 달라진 실행의 전체 decode 속도에는 수행한 생성 작업량의 차이도 들어간다. 각 스텝 p50·p95와 winner·active-beam tokens/s는 원본 CSV에 기록했다.

### 출력 일치와 수치 오차

A/B/C 전체 평가에서는 후보·EOS, 활성 페이지·경로가 일치하고 후보 점수 최대 오차가 0이었다. D/E는 attention 계산 순서가 바뀌므로 같은 문항에서 전체 후보, 모델 1위, 검증·투표 후 선택 답, 활성 경로를 각각 비교했다.

| 과제 | 구성 | 문항 | C와 전체 후보 일치 | C와 모델 1위 일치 | C와 최종 선택 답 일치 | C와 활성 페이지·경로 일치 |
|---|---|---:|---:|---:|---:|---:|
'''
    for r in s['parity']:
        keys=('same_candidates_as_c','same_top1_as_c','same_selected_response_as_c','same_active_page_path_as_c')
        text+=f"| {r['benchmark'].upper()} | {r['variant'].upper()} | {r['count']} | "+' | '.join(f"{r[k]} ({percent(r[k],r['count']):.2f}%)" for k in keys)+' |\n'
    text+='''
![출력 일치율](../runs/large-countdown-bird-de/figures/output-parity-abcde.png)

그림 11. C를 기준으로 한 전체 후보, 모델 1위, 최종 선택 답의 정확한 문자열·토큰 일치율. 선택 답이 달라도 정답 여부는 같을 수 있으므로 품질 표와 함께 해석한다.

경로 일치는 한 문항의 모든 스텝·레이어의 페이지 선택 해시와 활성 토큰·부모가 동시에 일치하는 엄격한 문항 단위 지표다. 어느 한 스텝에서라도 차이가 생기면 해당 문항은 불일치로 집계한다.

수치 오차 기준 통과와 후보 토큰의 완전 일치는 각각 확인한다. 작은 attention 차이가 접전 후보의 순위를 바꾸고 이후 경로를 바꿀 수 있다. 따라서 D/E의 품질은 전체 문항의 재채점 결과로 판단한다.

### 연구 계획에서 확인한 내용과 남은 평가 범위

Beam 폭 확대의 품질 이득은 검증·실행 기반 선택을 적용한 Countdown과 BIRD에서 확인했다. 입력 KV 공유는 전체 평가에서 KV 저장과 H2D를 줄였고 A/B/C의 출력은 같았다. 생성 KV 공유는 공통 완성 페이지가 생길 때 저장을 줄였으며, 짧은 생성에서는 문항별 피크 절감 중앙값이 작았다. D/E는 저장 공유를 attention 경로까지 연결하고 페이지 선택·주소 처리의 임시 메모리를 제한했다.

이번 결과의 입력 범위는 8K 상한이고, 한 요청씩 실행한 오프라인 평가다. 원래 계획의 동일 총 hot buffer 예산에서 최소 용량을 찾는 실험, 16K·32K 입력, 최대 4,096토큰 장문 생성, 생성 KV의 CPU offload, 동시 요청 serving 평가는 후속 범위로 남았다. GPU DRAM 바이트는 성능 카운터 권한 제한으로 수집하지 못했다. 실제 H2D 바이트·allocator 메모리·지연은 각각 측정했다.

BIRD는 내부 실행 동등성 지표이며 gold SQL 오류를 별도로 기록한다. Countdown은 입력의 목표값으로 정답을 검증할 수 있다. 두 과제의 결과를 일반 QA 전체로 확장하려면 해당 작업의 출력 선택 규칙과 품질을 추가로 검증해야 한다.

### 재현·원본·그림

모든 실험은 기존 `default` 컨테이너의 `/workspace/Develop/aisys_team`에서 실행한다. 전체 데이터와 모델 캐시가 준비된 상태에서 다음 명령으로 평가를 재개하고 표·그림을 생성한다.

```sh
source configs/env.sh
bash src/run_large_de_pipeline.sh
```

통합 보고서와 Method 그림은 다음 명령으로 재생성한다.

```sh
source configs/env.sh
.venv/bin/python src/render_research_method.py
.venv/bin/python src/render_research_evaluation.py
.venv/bin/python src/build_research_report.py
```

[전체 A~E 결과표](16-large-countdown-bird-de.md) · [전체 집계 JSON](../runs/large-countdown-bird-de/summary.json) · [문항별 품질·시스템·지연 CSV](../runs/large-countdown-bird-de/tables/) · [고정 설정과 입력·소스 해시](../runs/large-countdown-bird-de/setup.json)

[전체 D/E 원본](../runs/large-countdown-bird-de/full/) · [새 A~E 지연 원본](../runs/large-countdown-bird-de/timing/) · [사전 검증](../runs/large-countdown-bird-de/smoke-pass.json) · [완료 기록](../runs/large-countdown-bird-de/pipeline-exit.json)

[보고서 문체 편집](../src/research_report_prose.py) · [공통 그림 스타일](../src/research_figure_style.py) · [평가 그림 생성 코드](../src/render_research_evaluation.py) · [Method 그림 생성 코드](../src/render_research_method.py) · [보고서 생성 코드](../src/build_research_report.py)

[Method 그림 PNG·PDF·편집 가능한 SVG](../runs/research-report/figures/) · [평가 그림 PNG·PDF·SVG](../runs/large-countdown-bird-de/figures/) · [실험 보고서 색인](README.md)
'''
    overlap = '\n### 실제 beam의 페이지 중복과 공유 기회\n\n| 과제 | R₂ 중앙값 | R₅ 중앙값 | GPU hot 중복 상주 피크 중앙값 MiB |\n|---|---:|---:|---:|\n'
    for name in ('countdown','bird'):
        rows=[r for r in sysrows if r['benchmark']==name and r['variant']=='a']
        r2=float(np.median([float(r['R2']) for r in rows if r.get('R2') not in (None,'','None')]))
        r5=float(np.median([float(r['R_all']) for r in rows if r.get('R_all') not in (None,'','None')]))
        duplicate=float(np.median([float(r['peak_duplicate_prefix_bytes']) for r in rows]))/2**20
        overlap+=f'| {name.upper()} | {100*r2:.2f}% | {100*r5:.2f}% | {duplicate:.2f} |\n'
    overlap+='\n전체 A 평가의 beam 5에서 query head 선택을 KV head별로 합친 뒤 같은 KV 원본 페이지의 beam 간 선택 중복을 집계했다. R₂는 두 개 이상 beam이 선택한 페이지에서 첫 요청을 제외한 요청 수가 전체 논리적 페이지 요청에서 차지하는 비율이다. R₅는 모든 활성 beam이 함께 선택한 페이지의 중복 요청에 해당한다. 문항 내 스텝·레이어를 합산하고 문항별 비율의 중앙값을 표시했다. 이 값은 논리적 공유 기회이며, 실제 GPU DRAM 트래픽 절감량은 별도 계측이 필요하다.\n'
    text=text.replace('### 기반 기술과 설계의 위치',overlap+'\n### 기반 기술과 설계의 위치')
    sensitivity='\n개발 노출에 대한 보조 확인으로 D/E 커널 파일럿에 사용한 각 과제의 0·1번 문항을 제외했다. BIRD CSV의 prior_pilot_exposed 필드는 이전 BIRD 파일럿 노출을 나타내며, 아래 표는 이번 D/E 개발 문항의 추가 제외 결과다.\n\n| 과제 | 구성 | D/E 개발 문항 제외 정답 / 채점 가능 | 정답률 |\n|---|---|---:|---:|\n'
    with (ROOT/'tables/per-question-quality.csv').open() as handle:question_quality=list(csv.DictReader(handle))
    for name in ('countdown','bird'):
        for variant in 'ade':
            rows=[r for r in question_quality if r['benchmark']==name and r['variant']==variant and r['scorable']=='True' and int(r['index']) not in (0,1)]
            k=sum(r['correct']=='True' for r in rows)
            sensitivity+=f'| {name.upper()} | {variant.upper()} | {k} / {len(rows)} | {percent(k,len(rows)):.2f}% |\n'
    text=text.replace('### KV 저장과 CPU→GPU 전송',sensitivity+'\n### KV 저장과 CPU→GPU 전송')
    from render_evaluation_tables import publish_tables
    from research_report_prose import edit_prose
    OUT.write_text(edit_prose(publish_tables(text)))
    index=Path('reports/README.md');content=index.read_text()
    if OUT.name not in content:
        content=content.replace('\n## 다음 실험','\n| [17. Shared KV·Attention 통합 연구 보고서](17-shared-kv-attention-research.md) | Background → Method → Evaluation | A~E 전체 평가와 shared buffer·커널 구조 그림 6개를 연결한 통합 보고서 | [구조 그림](../runs/research-report/figures/) · [전체 원본](../runs/large-countdown-bird-de/) |\n\n## 다음 실험')
        index.write_text(content)
    print(OUT)

if __name__=='__main__':
    if Path('configs/beam4-abcde.json').exists():
        from build_beam4_report import main as current_main
        current_main()
    else:
        main()
