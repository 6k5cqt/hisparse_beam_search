# 베이스라인 확정

[보고서 색인](README.md) · [선행 Quest 파일럿](01-quest-pilot.md) · [통합 검증 결과](#vllm-통합-검증-완료)

vLLM 0.34.0, Qwen3-4B BF16, 단일 GPU, beam width 5, Quest 페이지 16토큰, query head당 top-K 64(현재 tail 포함). seed는 42로 고정한다.

| 검사 | 입력과 조건 | 통과 기준 |
| --- | --- | --- |
| vLLM beam 기준 | 짧은 산술 문장, LongBench NarrativeQA 1건을 8,192토큰으로 구성 | 짧은 입력에서 EOS 허용 beam 실행. 8K 입력에서 beam 5개 × 32토큰, 누적 logprob 순위 확인 |
| HiSparse 복사 | Qwen3-4B와 같은 BF16 GQA KV 배치 한 층. Quest가 고른 과거 페이지를 빈 GPU hot buffer에서 두 번 요청 | 첫 요청에서 CPU→GPU miss 전송, 두 번째 요청에서 해당 전송 0바이트, 두 경우 KV가 원본과 비트 단위로 동일 |
| 통합 베이스라인 | 8K 입력 같은 모델에서 vLLM beam 5개를 32스텝 실행. Quest와 HiSparse를 같은 decode에 연결 | beam 그룹에 KV 상태 유지. 선택한 페이지를 실제 attention에 사용. 실제 요청에서 miss/hit, GPU KV 바이트, 선택 ID와 토큰을 기록 |

공개 vLLM beam API는 한 스텝마다 1토큰 요청을 만들어 결과 비교에 쓴다. 연구 베이스라인에는 beam별 KV 상태를 이어서 보존하는 구현이 필요하다. Query head마다 Quest 페이지가 다르므로 각 beam의 KV head별 합집합 크기를 확인한 뒤 GPU hot buffer의 저장 단위를 정한다.

- [vLLM v0.34.0 HiSparse 설계](https://docs.vllm.ai/en/v0.34.0/design/hisparse/)
- [vLLM v0.34.0 beam 구현](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/entrypoints/generate/beam_search/offline.py)

재현 명령은 작업 루트에서 bash src/run_baseline_checks.sh. 실행 설정, 모델 revision, 패키지 lock과 CUDA 정보는 runs/baseline에 저장한다.

## 구현 경계와 메모리 단위

- v0.34.0의 네이티브 HiSparse 레이아웃은 sparse MLA + indexer KV 사양으로 host/hot 그룹을 만든다. Qwen3-4B dense GQA에는 host 그룹이 생기지 않는다. 이 버전에서 재사용할 지점은 HiSparseRuntime의 residency resolver와 compact gather다. 현재 upstream QSA의 일반 K/V 지원은 이후 연결 코드의 참고로 삼는다. [고정 버전 레이아웃](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/hisparse/layout.py) · [최신 QSA 레이아웃 문서](https://docs.vllm.ai/en/latest/design/hisparse/#qsa-models)
- Quest top-K는 query head마다 고른다. Qwen3-4B는 query head 32개, KV head 8개다. 전체 KV head를 묶어 복사하면 한 beam에서 query head 32개의 합집합 페이지를 준비해야 한다. KV head별 복사에서는 담당 query head 네 개의 합집합을 쓴다.
- 합성 Qwen형 데이터(GPU 실행)에서 K=63 과거 페이지의 전체 head 합집합은 beam당 495~499/512개였다. 이 값은 용량 설정을 깨뜨릴 수 있는 사례다. 실제 체크포인트에서 36개 층 × 활성 beam 5개의 합집합을 따로 기록한다.
- Qwen3-4B BF16 KV는 캐시 메타데이터를 빼면 8K 입력당 약 1.125 GiB, 32K 입력당 4.5 GiB다(36층, 8 KV head, head dim 128, K와 V, 원소당 2바이트). GPU hot buffer 공유 여부를 비교할 때 CPU backing의 공통 prefix 저장 방식은 동일하게 둔다.

## 실행 결과

- 장비는 default 컨테이너의 RTX PRO 4000 Blackwell 24GB 1장이다. vLLM 소스는 v0.34.0 커밋 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca, Qwen3-4B는 1cfa9a7208912126459214e8b04321603b3df60c로 고정했다.
- **HiSparse CUDA 커널 검사 통과.** 5 beams에서 각각 query head 1개가 고른 과거 63페이지를 가져왔다. 첫 요청은 beam당 1,008 KV 행을 복사해 총 20,643,840바이트였다. 동일 요청 재선택은 0바이트였다. 두 경우 모두 CPU 원본 KV와 비트 단위로 같았다. 공식 resolver와 compact gather를 고정 소스에서 빌드했으며 PyTorch 바인딩만 독립 검사에 맞게 변경했다. 커널 결과 (재현 시 `runs/baseline/hisparse-pages-standalone.json` 생성)
- **축소 Qwen 구조에서 32스텝 정확성 검사 통과.** 8,192토큰 NarrativeQA 입력, BF16 GQA 2층(무작위 초기화), beam 5. CPU pinned prefix와 beam별 GPU hot buffer를 사용하는 구현의 매 스텝 상위 5개 토큰 경로 및 누적 로그확률이 GPU-only Quest와 모두 일치했다. 축소 모델 결과 (재현 시 `runs/baseline/qwen-offload-random.json` 생성)

독립 CUDA 검사 재현은 작업 루트에서 환경 설정을 불러온 뒤 아래 명령을 사용한다.

    PATH="$AISYS_ROOT/.venv-quest/bin:$PATH" CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2 .venv/bin/python src/build_hisparse_probe.py
    .venv/bin/python src/check_hisparse_pages.py --standalone
    .venv/bin/python src/check_hisparse_pages.py --real --standalone
    .venv/bin/python src/check_qwen_offload.py

마지막 두 명령은 가중치 준비와 bash src/run_baseline_checks.sh capture 실행을 전제로 한다.

## 통합 베이스라인에서 고정할 항목

1. vLLM 모델·토크나이저를 동일 revision으로 유지한다. 공개 beam API에서 기록한 EOS·순서·토큰열을 beam 그룹 구현의 짧은 입력 대조군으로 쓴다.
2. prefix의 원본은 pinned CPU에 한 번 저장한다. 각 beam의 GPU hot slot은 독립으로 두고, 생성한 suffix와 현재 tail은 해당 beam에 유지한다. 부모가 바뀌는 스텝의 suffix와 점수는 새 활성 beam으로 함께 재배치한다.
3. Head별 top-K와 최종 attention 마스크를 보존한다. 전체 head를 한 KV 행에 묶는 경로와 KV head별 슬롯 구성을 같은 선택으로 비교한 뒤 32K에서도 쓸 GPU hot 용량을 정한다.
4. cold miss와 hot hit는 전송 행 개수로 세고, GPU hot **예약**과 스텝에서 읽은 KV **유효량**을 각각 기록한다. 공식 vLLM beam에서 같은 입력을 dense로 돌린 로그는 beam 실행 기준으로 보관한다.

32K에서도 head별 마스크를 유지하면서 in-flight 집합을 한 번에 올리는 경우, KV head 하나에 query head 4개이므로 과거 페이지 합집합의 상한은 4×63=252페이지다. KV head별로 고정 252개를 예약하면 36층×5 beams에서 약 2.77 GiB다. 같은 조건에서 32개 query head의 결과를 전체 K/V row로 가져오는 구현은 최악 2,016페이지를 필요로 한다. 이 숫자는 예약 하한을 판단하기 위한 계산이며 성능 측정값은 별도로 기록한다.


## 실제 Qwen3-4B 결과

LongBench NarrativeQA 1건, 8,192 입력 토큰, BF16, beam 5, 32스텝. 모델 가중치 3개 샤드는 배포 SHA-256과 대조했다.

- **128페이지는 부족했다.** 첫 decode에서 전체 query head의 과거 페이지 합집합은 층·beam당 225~401개였다(180/180건이 128 초과). KV head별로 잘라도 76~173개였으며 207/1,440건이 128을 초과했다. 층별 선택 (재현 시 `runs/baseline/qwen-page-union.json` 생성)
- **실제 KV에 대해 HiSparse miss/hit를 확인했다.** 첫 번째 층에서 각 beam의 32 query head가 선택한 페이지를 모두 가져왔다. cold 요청은 84,541,440바이트, 동일 페이지 재요청은 0바이트였다. 반환된 K/V는 두 요청 모두 원본과 비트 단위로 같았다. 실제 KV 전송 (재현 시 `runs/baseline/hisparse-qwen-pages-standalone.json` 생성)
- **전체 36층에서 32스텝을 실행했다.** 아래 두 참조 경로와 GPU-only Quest의 매 스텝 상위 5개 토큰 경로와 누적 로그확률이 전부 일치했다. 측정은 Transformers에서 vLLM HiSparse CUDA 커널을 호출한 참조 실행이다.

| CPU→GPU 복사 단위 | GPU hot 예약 | 32스텝 H2D 전송 | GPU-only Quest와 beam 일치 |
| --- | ---: | ---: | ---: |
| 모든 KV head를 한 행으로 묶음 | 5.63 GiB | 5.21 GiB | 32/32, 점수 오차 0 |
| KV head별 페이지, head당 최대 252개 | 2.77 GiB | 3.71 GiB | 32/32, 점수 오차 0 |

첫 행은 beam당 512페이지를 예약한 8K 참조 구현이다. 둘째 행의 252페이지는 query head 4개가 고르는 과거 페이지 합집합의 상한이다. 생성 중인 tail은 beam별 GPU에 둔다. **통합 후보는 KV head별 페이지 구성으로 확정한다.** 동일한 beam 간 공유 버퍼는 이후 비교 대상으로 남긴다. [두 경로 원본 집계](../runs/baseline/reference-summary.json) · KV head별 32스텝 (재현 시 `runs/baseline/qwen-offload-reference-kv-head.json` 생성)

## vLLM 통합 검증 완료

**단일 GPU 실험 베이스라인은 vLLM 0.34.0의 Qwen3-4B BF16 worker + Quest + HiSparseRuntime + 오프라인 beam 그룹으로 확정했다.** GPU hot buffer는 beam·레이어·KV head당 과거 252페이지다. 16토큰 페이지, query head당 K=64(과거 63개 + tail), beam 5를 적용했다.

| 확인 | 실제 결과 |
| --- | --- |
| 공식 vLLM dense beam | 21토큰 입력에서 EOS로 끝난 beam 3개. 8,192토큰 NarrativeQA 입력에서 상위 beam 5개가 각각 32토큰 생성 |
| 설치된 HiSparseRuntime | 실제 Qwen 첫 층에서 첫 선택 80.63 MiB, 동일 선택 재실행 0바이트. 반환된 KV는 원본과 비트 단위 일치 |
| vLLM 내 Quest + HiSparse | 8,192토큰·36층·beam 5·32스텝. 같은 vLLM worker의 GPU-only Quest와 **페이지 ID·활성 beam 토큰·누적 로그확률 전부 일치** |
| 통합 실행 KV 메모리 | 기존 vLLM GPU KV 2.00 GiB를 해제했다. 실험용 GPU hot buffer는 2.77 GiB, 실제 pinned CPU prefix는 약 1.13 GiB였다 |
| 통합 실행의 CPU→GPU 전송 | 첫 스텝 1,249.45 MiB, 둘째 스텝 311.44 MiB, 32스텝 합계 3.66 GiB |

통합 실험은 vLLM worker에 등록한 오프라인 드라이버가 beam의 부모와 suffix를 관리한다. 공개 요청 스케줄러를 일시 중지한 뒤 worker에서 직접 실행한다. 이 범위에서 Quest와 HiSparse는 같은 decode에 연결되어 있다. 공식 dense beam 결과는 별도 기준으로 보관했고 통합 비교는 32스텝 고정 생성으로 수행했다. CPU 8 GiB는 이후 실험에서 사용할 풀 상한 후보이며, 이번 검사는 실제 prefix만 할당했다.

재현 명령은 작업 루트에서 bash src/run_baseline_checks.sh integrated.

- 공식 beam 결과 (재현 시 `runs/baseline/vllm-beam.json` 생성) · [네이티브 레이아웃 확인](../runs/baseline/vllm-native-layout.json) · 설치된 HiSparseRuntime 검사 (재현 시 `runs/baseline/hisparse-qwen-pages.json` 생성)
- [통합 테스트 결과](../runs/baseline/vllm-quest-integration-summary.json) · 선택 페이지 원본 (재현 시 `runs/baseline/vllm-quest-page-ids.npz` 생성)

[고정 실행 설정](../configs/baseline.json) · [재현 스크립트](../src/run_baseline_checks.sh) · [vLLM 패키지 버전](../runs/baseline/requirements-vllm.lock)
