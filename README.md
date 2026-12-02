# HiSparse beam search

Qwen3-4B BF16의 Quest + HiSparse 환경에서 beam 폭별 품질, GPU KV 메모리, 선택 페이지 중복을 측정한 연구 코드와 실험 결과입니다.

- [프로젝트 개요](PROJECT_OVERVIEW.md) — 연구 질문, 베이스라인, 평가 계획
- [보고서 색인](reports/README.md) — 파일럿부터 BIRD-SQL·REPOCOD까지 여덟 건
- [BIRD-SQL](reports/06-background-bird.md) · [REPOCOD](reports/07-background-repocod.md) — beam 1·5·8 품질, GPU KV 피크, top-K 선택 및 동시 miss 중복
- [Shared prefix A/B](reports/08-shared-prefix-ab.md) — beam 5에서 출력 일치와 GPU KV·CPU→GPU 전송 비교
- [BIRD-SQL 집계](runs/background-bird/summary.json) · [REPOCOD 집계](runs/background-repocod/summary.json)

## 전체 A~E 연구 보고서

[Background · Method · Evaluation 통합 보고서](reports/shared-kv-attention/README.md)

**A는 beam마다 GPU hot buffer를 두는 baseline입니다.** 아래에서 세 beam이 같은 입력과 생성 이력을 참조할 때 A·B·C의 물리 페이지 배치를 비교할 수 있습니다. 보고서 후반부에서는 C의 공유 페이지를 직접 읽는 D와 여러 query가 읽은 타일을 재사용하는 E를 비교합니다. Countdown 1,024문항·BIRD dev 1,534문항의 전체 A~E 비교, 메모리·전송량·출력 일치, 반복 지연과 95% 신뢰구간을 정리했습니다.

![세 beam의 GPU 페이지 배치. 예시에서 A는 9개, B는 7개, C는 5개 슬롯을 사용한다.](reports/shared-kv-attention/assets/research-report/figures/method-overview.png)

## 저장소 구성

`src/`에는 실험 실행기·채점기·집계 코드, `configs/`에는 고정 실험 조건, `reports/`에는 해석과 재현 명령이 있습니다. `runs/`에서 집계, 그래프, 선택 문항 ID와 입력 해시, 버전 기록을 볼 수 있습니다. 문항의 원문·정답, 모델 출력·스텝별 trace, 모델 가중치와 DB는 보고서의 절차로 작업 루트에 준비하거나 생성합니다.

## 재현

실험은 Linux 컨테이너의 `/workspace/Develop/aisys_team`에서 Python 3.12, RTX PRO 4000 Blackwell 24GB, CUDA 13.0으로 수행했습니다. 다른 위치에서 실행할 때는 `configs/env.sh`의 `AISYS_ROOT`를 체크아웃 경로에 맞춥니다. CUDA/Python/vLLM 기준은 [베이스라인 보고서](reports/02-vllm-baseline.md)와 [패키지 기록](runs/baseline/requirements-vllm.lock)을 참고하세요.

```bash
source configs/env.sh
bash src/setup_env.sh
python3.12 -m venv .venv-quest
bash src/setup_vllm_baseline.sh
.venv-quest/bin/python src/fetch_model_ranges.py --run-dir runs/baseline
```

데이터와 저장소 스냅샷은 [BIRD-SQL](reports/06-background-bird.md#설정과-재현)과 [REPOCOD](reports/07-background-repocod.md#설정과-재현)의 고정 버전을 사용합니다. 해당 환경을 준비한 뒤 예를 들어 BIRD-SQL을 실행합니다.

```bash
bash src/run_background_benchmarks.sh bird prepare
bash src/run_background_benchmarks.sh bird smoke
bash src/run_background_benchmarks.sh bird full
bash src/run_background_benchmarks.sh bird score
.venv/bin/python src/summarize_background_benchmarks.py bird
```
