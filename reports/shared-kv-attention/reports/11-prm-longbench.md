# LongBench v2: 학습된 GenPRM으로 기존 후보 재평가

[보고서 색인](README.md) · [이전 자기평가](10-self-eval-longbench.md) · [기존 beam 비교](04-beam-longbench.md)

## 결과

| 고정된 후보 집합 | 기존 온라인 선택 | 같은 pool·기존 점수 재선택 | PRM 선택 | 후보에 정답 존재 |
| --- | --- | --- | --- | --- |
| step_logprob | 5/24 | 5/24 | 5/24 | 9/24 |
| self_eval | 5/24 | 5/24 | 5/24 | 9/24 |

기존 greedy는 8/24다. 각 행은 해당 방법의 모든 라운드에서 생성된 고유 완료 후보를 고정하고 재평가했다. 두 집합은 합치지 않았다. 기존 선택은 온라인 탐색에서 남은 최종 후보 중의 선택이고, 이번 재평가는 과거 라운드에서 탈락한 완료 후보도 포함하므로 선택 시점의 후보 가용성은 다를 수 있다. 이를 분리하기 위해 같은 완료 pool을 기존 점수로 다시 선택한 대조군도 계산했다. 주 비교는 이 고정 pool 대조군과 PRM 선택이다.

## 판단과 후속 범위

두 고정 pool 모두 기존 점수 대조군과 PRM 선택이 5/24로 같았고, greedy 8/24를 넘지 못했다. 이 설정에서 온라인 PRM 가지치기로 확장할 품질 근거는 얻지 못해 이번 실행은 후보 재평가까지 진행했다.

같은 단계에서 점수 포화는 감소했지만 정답 선택의 순이득으로 이어지지 않았다. 분석 길이 제한, 반복 출력, 수학 학습 모델의 문서 QA 전이가 한계다. 후속 실험에서는 별도 개발 문항에서 문서 근거 판단 능력과 충분한 분석 예산을 검증한 뒤 온라인 탐색을 비교해야 한다.

## 설정과 재현

- 생성 모델·후보·입력은 실험 10 원본을 재사용했다. 추가 후보 생성이나 PRM 학습은 하지 않았다.
- 평가 모델: `GenPRM/GenPRM-1.5B`, revision `a0fa69768f4524257e1730fec639aa7781c7fa82`, BF16. 모델 설정의 context 한도는 131,072토큰이며 실행 한도는 24,576토큰이다.
- Skywork 1.5B와 Qwen Math PRM 7B는 기본 context 설정이 4,096이어서 이 16K 비교에서 제외했다. RoPE 연장이나 문서 추가 절단은 하지 않았다.
- 기존 16,384 Qwen3 토큰 입력의 보존된 문서·질문·선택지를 그대로 복원하고 PRM tokenizer로 다시 인코딩했다. 생성용 출력 형식 지시문만 제거했다. 입력 해시와 문항 ID를 전부 확인했다.
- 공식 GenPRM analyze-only 방식을 문서 QA로 적용했다. 이전 해결 단계와 마지막 평가 대상을 제공하고, 최대 512토큰 분석 뒤 boxed Yes/No 판단 위치의 두 토큰 log-prob를 정확하게 요청했다. code verification과 외부 도구 실행은 하지 않았다.
- chat template은 모델 카드 예제와 같이 `add_generation_prompt=True`를 사용했다. 공식 예제의 sampling 대신 greedy, seed 42, 평가 샘플 1개를 사용했다. 분석 종료 경계에 도달하지 않으면 512토큰에서 끊고 명시적으로 판단 단계로 전환했다. 이전 PRM 비평은 다음 단계 입력에 넣지 않고 해결 단계만 제공했다. 공식 벤치마크 설정의 완전 재현은 아니다.
- 점수는 비어 있지 않은 생성 단계별 `mean(log P(Yes))`. EOS만 생성한 단계는 중복 가산하지 않았다. 동점은 생성 토큰열 사전순으로 처리했다. 정답을 사용한 설정 탐색은 하지 않았다.
- 정답 라벨은 입력 준비 함수의 반환값과 PRM prompt에서 제외했고, 별도 집계 단계에서 최종 객관식 답만 채점했다. 중간 단계의 정답 라벨은 없다.
- PRM은 별도 프로세스에서 dense attention, prefix caching, KV cache 6 GiB로 실행했다. 생성 모델과 동시 탑재하거나 Quest/HiSparse beam에 통합한 실행은 아니다.

```bash
source configs/env.sh
bash src/run_prm_longbench.sh --smoke > runs/prm-longbench/smoke.log 2>&1
bash src/run_prm_longbench.sh > runs/prm-longbench/run.log 2>&1
.venv-quest/bin/python src/summarize_prm_longbench.py
```

현재 드라이버에는 실행 후 검증을 위해 `--output-dir` 옵션을 추가했다. 본실행 당시 코드 스냅샷은 `runs/prm-longbench/cases/source.py`에 있다. 현재 코드로 재현할 때는 `--output-dir runs/prm-longbench/reproduction`처럼 비어 있는 별도 출력 폴더를 지정한다. 기존 setup과 코드 해시가 다른 경우 원본 결과에 덮어쓰지 않도록 실행을 거부한다.

## 진단과 해석 범위

- 고유 단계 692개, 분석 출력 267,245토큰. 분석 한도 도달 291개.
- P(Yes) 중앙값 0.936285, 0.99 이상 비율 11.3%.
- 분석 입력 길이 16,449–16,596 PRM 토큰. 두 pool의 공통 단계 평가를 공유한 평가 시간 합계 460.4초. 모델 로딩은 제외한다.
- 분석 출력 일부에서 문장 반복과 평가 대신 자체 답 생성이 관찰됐다. 원본 분석 출력을 함께 보존했다.
- GenPRM은 수학 데이터로 학습된 모델이다. 긴 입력을 수용하는 설정은 긴 문서 QA 평가 능력을 보장하지 않는다. 이 결과는 문서 QA로의 zero-shot 전이 파일럿이다.
- 후보의 최종 정답 여부로 계산한 AUROC는 중간 단계 평가 정확도가 아니다. 후보 간 상대 순위의 진단이며 정답 확률 보정 결과도 아니다.
- 24문항은 이전과 같은 탐색용 표본이다. 추가 계산량이 들며 동일 시간·연산량 비교가 아니다. 온라인 PRM beam search의 품질이나 KV 공유 효과로 일반화하지 않는다.

- 같은 자기평가 후보 단계 526개에서 0.99 이상 점수 비율: 기존 자기평가 91.8%, GenPRM 10.6%. 표본을 일치시킨 포화 진단이다.
- 첫 문항 smoke/본실행의 13단계 재실행: 분석 토큰열 전부 일치=False, log P(Yes) 최대 차이=0.5200153064921631. 단순 정오 fixture 구분=True.
- Smoke와 본실행의 입력 prompt 해시는 전부 일치했고 두 pool의 선택 후보도 같았다. 다만 fixture 평가를 먼저 수행한 smoke와 본실행 사이에 분석 토큰과 점수는 달라졌으므로 bitwise 재현성을 가정하지 않는다.
- Fixture 없이 본실행과 같은 조건으로 첫 문항을 추가 반복: 분석 토큰열 전부 일치=True, log P(Yes) 최대 차이=2.5464686276288617e-08, 입력 해시 전부 일치=True, 두 pool 선택 후보 일치=True. 24문항 전체 반복 검증은 아니다. 원본（`runs/prm-longbench/replay`）
- step_logprob: 고정 pool 대조군 대비 새 정답 0건, 새 오답 0건, exact McNemar p=1.0000. 기존 온라인 선택 대비 새 정답 0건, 새 오답 0건, exact McNemar p=1.0000. 정오 후보가 함께 있는 6문항의 문항 내 AUROC 평균 0.7638888888888888.
- self_eval: 고정 pool 대조군 대비 새 정답 1건, 새 오답 1건, exact McNemar p=1.0000. 기존 온라인 선택 대비 새 정답 1건, 새 오답 1건, exact McNemar p=1.0000. 정오 후보가 함께 있는 6문항의 문항 내 AUROC 평균 0.4027777777777778.

## 문항별 결과

| 문항 | 정답 | step log-prob | 해당 pool PRM | 자기평가 | 해당 pool PRM |
| --- | --- | --- | --- | --- | --- |
| 00 | D | A (X) | A (X) | A (X) | A (X) |
| 01 | C | B (X) | B (X) | B (X) | B (X) |
| 02 | D | A (X) | A (X) | D (O) | D (O) |
| 03 | C | A (X) | A (X) | A (X) | A (X) |
| 04 | A | C (X) | C (X) | C (X) | C (X) |
| 05 | B | A (X) | A (X) | A (X) | A (X) |
| 06 | A | D (X) | D (X) | D (X) | C (X) |
| 07 | C | D (X) | D (X) | D (X) | D (X) |
| 08 | C | A (X) | A (X) | A (X) | A (X) |
| 09 | D | D (O) | D (O) | C (X) | D (O) |
| 10 | C | A (X) | A (X) | A (X) | A (X) |
| 11 | A | D (X) | D (X) | D (X) | D (X) |
| 12 | A | C (X) | C (X) | C (X) | C (X) |
| 13 | C | B (X) | B (X) | B (X) | B (X) |
| 14 | C | C (O) | C (O) | C (O) | C (O) |
| 15 | D | D (O) | D (O) | D (O) | A (X) |
| 16 | D | A (X) | A (X) | A (X) | A (X) |
| 17 | C | D (X) | D (X) | D (X) | D (X) |
| 18 | B | D (X) | C (X) | D (X) | C (X) |
| 19 | B | B (O) | B (O) | B (O) | B (O) |
| 20 | D | A (X) | A (X) | A (X) | A (X) |
| 21 | C | D (X) | D (X) | D (X) | D (X) |
| 22 | D | C (X) | C (X) | B (X) | C (X) |
| 23 | D | D (O) | D (O) | D (O) | D (O) |

## 원본과 관련 자료

- [고정 설정](../configs/prm-longbench.json) · [드라이버](../src/prm_longbench.py) · [집계 코드](../src/summarize_prm_longbench.py)
- [집계 JSON](../results/prm-longbench/summary.json) · 모든 후보·단계 평가와 분석 출력（`runs/prm-longbench/cases`） · 실행 로그（`runs/prm-longbench/run.log`）
- [모델 선정 시 확인한 설정](../results/prm-longbench/model-screening.json) · [환경·revision·commit](../results/prm-longbench/cases/setup.json) · [패키지 버전](../results/prm-longbench/cases/packages.lock) · [GPU 정보](../results/prm-longbench/cases/gpu.txt)
- [GPU 로드 후 관측](../results/prm-longbench/cases/gpu-loaded.txt) · [간단한 정오 판별 smoke](../results/prm-longbench/smoke/fixture.json) · [첫 문항 smoke](../results/prm-longbench/smoke/00.json)
- [GenPRM 공식 모델](https://huggingface.co/GenPRM/GenPRM-1.5B) · [공식 코드](https://github.com/RyanLiu112/GenPRM) · [논문](https://arxiv.org/abs/2504.00891)
