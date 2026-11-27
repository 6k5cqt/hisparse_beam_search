# Context 길이와 KV 메모리 증가

[보고서 색인](README.md) · [vLLM 베이스라인](02-vllm-baseline.md#vllm-통합-검증-완료) · [Quest 파일럿](01-quest-pilot.md)

Qwen3-4B BF16과 vLLM 0.34.0 기반 HiSparse에서 context 길이가 KV 메모리와 CPU→GPU 전송량에 미치는 영향을 측정했다. 4K·8K·16K·32K에서 beam 1과 5를 비교했고, beam 8은 8K·16K에서 측정했다. 24개 문서 × 10개 조건 × 128스텝으로 총 30,720 decode 스텝을 기록했다.

## 결과

- Beam 5에서 입력이 4K→32K로 길어질 때 pinned CPU KV는 0.562→4.500 GiB, Quest 인덱스는 36→288 MiB로 증가했다. 1,024 입력 토큰당 각각 144 MiB, 9 MiB다. 논리 KV는 beam별 참조를 합산하므로 같은 구간에서 1,024 토큰당 720 MiB 증가했다.
- Beam 5의 GPU hot buffer는 2.77 GiB를 예약했다. Hot 점유와 beam별 suffix를 합한 GPU KV 피크의 문서 중앙값은 4K에서 2.38 GiB, 32K에서 2.76 GiB였다.
- Beam 5의 2–128스텝 CPU→GPU 전송량은 4K에서 9.92, 32K에서 121.95 MiB/스텝이었다. 같은 스텝에 여러 beam이 동일한 CPU KV 행을 가져오면서 추가로 발생한 전송은 각각 1.90, 22.05 MiB/스텝이었다. Beam 1의 중복 전송은 전체 스텝에서 0바이트였다.

![Context 길이별 KV 메모리와 CPU에서 GPU로의 전송](../runs/context-memory/context-kv-memory.png)

### 메모리

단위는 MiB이며 각 조건에서 24문서의 중앙값이다. 논리 KV는 마지막 스텝에서 활성 beam이 참조하는 prefix와 생성 KV의 합이다. CPU KV는 공유 prefix 원본 한 벌이다. GPU KV 피크는 실제 할당되어 유효한 물리 hot 슬롯과 beam별 GPU suffix의 합이다. 여러 beam의 hot 슬롯에 같은 CPU KV가 각각 들어가면 각 슬롯을 한 번씩 센다. Hot 예약에는 빈 슬롯과 sentinel이 포함된다. Quest 인덱스는 GPU에 상주하는 prefix 키의 페이지별 최솟값·최댓값이다. Resolver 표는 상주 인덱스, 매핑 테이블과 스왑 작업 버퍼의 합이다.

| 입력 | Beam | 논리 KV | CPU KV | GPU KV 피크 | Hot 점유 피크 | Hot 예약 | Quest 인덱스 | Resolver 메타데이터 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4K | 1 | 594.00 | 576.00 | 490.09 | 472.09 | 567.28 | 36.00 | 25.20 |
| 4K | 5 | 2,970.00 | 576.00 | 2,435.22 | 2,345.22 | 2,835.28 | 36.00 | 124.90 |
| 8K | 1 | 1,170.00 | 1,152.00 | 563.98 | 545.98 | 567.28 | 72.00 | 25.48 |
| 8K | 5 | 5,850.00 | 1,152.00 | 2,817.95 | 2,727.95 | 2,835.28 | 72.00 | 126.31 |
| 8K | 8 | 9,360.00 | 1,152.00 | 4,509.63 | 4,365.63 | 4,536.28 | 72.00 | 201.92 |
| 16K | 1 | 2,322.00 | 2,304.00 | 567.55 | 549.55 | 567.28 | 144.00 | 26.05 |
| 16K | 5 | 11,610.00 | 2,304.00 | 2,837.37 | 2,747.37 | 2,835.28 | 144.00 | 129.12 |
| 16K | 8 | 18,576.00 | 2,304.00 | 4,543.39 | 4,399.39 | 4,536.28 | 144.00 | 206.42 |
| 32K | 1 | 4,626.00 | 4,608.00 | 564.68 | 546.68 | 567.28 | 288.00 | 27.17 |
| 32K | 5 | 23,130.00 | 4,608.00 | 2,825.52 | 2,735.52 | 2,835.28 | 288.00 | 134.74 |

조건별 중앙값 차이를 1,024 입력 토큰당 MiB로 환산했다.

| Beam | 입력 구간 | 논리 KV | CPU KV | GPU KV 피크 | Hot 예약 | Quest 인덱스 | Resolver 메타데이터 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4K–32K | +144.00 | +144.00 | +2.66 | +0.00 | +9.00 | +0.07 |
| 1 | 4K–8K | +144.00 | +144.00 | +18.47 | +0.00 | +9.00 | +0.07 |
| 1 | 8K–16K | +144.00 | +144.00 | +0.45 | +0.00 | +9.00 | +0.07 |
| 1 | 16K–32K | +144.00 | +144.00 | -0.18 | +0.00 | +9.00 | +0.07 |
| 5 | 4K–32K | +720.00 | +144.00 | +13.94 | +0.00 | +9.00 | +0.35 |
| 5 | 4K–8K | +720.00 | +144.00 | +95.68 | +0.00 | +9.00 | +0.35 |
| 5 | 8K–16K | +720.00 | +144.00 | +2.43 | +0.00 | +9.00 | +0.35 |
| 5 | 16K–32K | +720.00 | +144.00 | -0.74 | +0.00 | +9.00 | +0.35 |
| 8 | 8K–16K | +1152.00 | +144.00 | +4.22 | +0.00 | +9.00 | +0.56 |

### CPU→GPU KV 전송

전송량 단위는 MiB다. 각 문서의 해당 스텝 구간 평균을 구한 뒤 24개 문서의 중앙값을 표시했다. 중복 전송 바이트는 각 층에서 HiSparse compact gather가 실제 복사한 전체 바이트에서 해당 스텝의 서로 다른 CPU 원본 행을 한 번씩 복사할 때의 바이트를 뺀 값이다. 원본 행에는 KV head와 토큰 위치가 포함된다.

| 입력 | Beam | 첫 스텝 전송 | 전체 전송/스텝 | 전체 중복/스텝 | 2–128스텝 전송/스텝 | 2–128스텝 중복/스텝 |
| --- | --- | --- | --- | --- | --- | --- |
| 4K | 1 | 213.02 | 3.69 | 0.00 | 2.02 | 0.00 |
| 4K | 5 | 1,066.40 | 18.33 | 8.04 | 9.92 | 1.90 |
| 8K | 1 | 229.96 | 8.59 | 0.00 | 6.88 | 0.00 |
| 8K | 5 | 1,144.69 | 41.90 | 11.89 | 32.98 | 5.59 |
| 8K | 8 | 1,831.41 | 65.24 | 23.28 | 51.09 | 11.71 |
| 16K | 1 | 240.24 | 16.85 | 0.00 | 15.07 | 0.00 |
| 16K | 5 | 1,204.48 | 82.94 | 18.89 | 74.40 | 12.52 |
| 16K | 8 | 1,927.72 | 132.66 | 40.15 | 118.61 | 28.61 |
| 32K | 1 | 250.79 | 24.91 | 0.00 | 23.13 | 0.00 |
| 32K | 5 | 1,259.27 | 130.88 | 28.65 | 121.95 | 22.05 |

## 설정과 해석 범위

- 기본 장비는 NVIDIA RTX PRO 4000 Blackwell 1장, CUDA 13.0, PyTorch 2.14.0+cu130다. vLLM upstream은 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, Qwen3-4B revision은 `1cfa9a7208912126459214e8b04321603b3df60c`이다. vLLM 내부의 기본 GPU KV 캐시 5.00 GiB를 해제하고 오프라인 worker에서 한 문서씩 실행했다. 모델 적재 메모리 7.56 GiB는 KV 표에서 분리했다.
- LongBench v2 Single-Document QA에서 Qwen 토크나이저 기준 문서 본문이 32,768토큰 이상인 24건을 seed 42로 고정했다. 문서의 앞부분을 잘라 문서 안내문·질문·선택지와 이어 붙였다. 각 문서·길이의 정확한 입력 토큰과 해시는 원본에 저장했다. [LongBench v2 데이터 카드](https://huggingface.co/datasets/zai-org/LongBench-v2)
- Quest 페이지는 16토큰, query head당 K=64다. Hot 슬롯은 beam·층·KV head당 과거 252페이지다. EOS를 무시하고 매번 128스텝을 수행했다. 문서마다 prefix KV를 한 번 prefill했다. vLLM 요청 스케줄러는 실행 중 일시 중지 상태였으며 scheduler preemption 및 이에 따른 재계산 이벤트는 0건이다.
- KV 값, persistent 인덱스, hot 예약과 옮긴 행의 양을 보고한다. 모델 가중치, PyTorch allocator 예약, 연산 임시 텐서는 KV 수치에서 분리된다. 실험용 GPU allocator 피크와 실행 환경은 원본 JSON에 별도로 저장했다.

## 재현과 원본

```bash
cd /workspace/Develop/aisys_team
source configs/env.sh
HF_HUB_DISABLE_XET=1 .venv-quest/bin/hf download zai-org/LongBench-v2 data.json \
  --repo-type dataset --revision 2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9
bash src/run_context_memory.sh --prepare
bash src/run_context_memory.sh --smoke
bash src/run_context_memory.sh
.venv/bin/python src/summarize_context_memory.py
```

- [실행 설정](../configs/context-memory.json) · [실행 환경](../runs/context-memory/cases/setup.json) · [패키지 버전](../runs/context-memory/cases/packages.lock) · GPU 정보 (재현 시 `runs/context-memory/cases/gpu.txt` 생성)
- [문서 ID와 프롬프트 해시](../runs/context-memory/cohort.json) · 입력 토큰 원본 (재현 시 `runs/context-memory/prompts.npz` 생성)
- [조건별 집계와 문서 범위](../runs/context-memory/summary.json) · [조건별 스텝 원본](../runs/context-memory/cases/) · 실행 로그 (재현 시 `runs/context-memory/run.log` 생성)
