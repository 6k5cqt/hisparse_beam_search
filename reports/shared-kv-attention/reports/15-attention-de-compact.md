# D/E 페이지 선택·주소 처리 임시 메모리 최적화

이전 D/E 구현을 보존하고 attention_de_compact.py에 수정본을 구현했다. Quest 점수를 64페이지씩 계산해 query head별 전체 페이지·차원 텐서가 동시에 만들어지는 것을 줄였다. 기존 estimate 함수와 stable argsort를 사용한다. prefix low/high 통계는 별도 구간으로 유지해 beam별 통계 결합 복사를 줄였다. HiSparse의 논리→물리 주소표를 attention 커널에 직접 전달하며 query별 토큰 주소를 만들었다가 주소표로 되돌리는 경로를 제거했다. 생성 페이지 선택 마스크는 페이지 단위로 만든다.

Qwen3-4B BF16, RTX PRO 4000 Blackwell, seed 42, Quest 16토큰 페이지·과거 63페이지와 tail, beam 5. 이전 파일럿과 동일한 Countdown·BIRD 0·1번 입력을 사용했다. 각 구성 워밍업 1회와 측정 3회, 기존 EOS와 최대 생성 길이를 사용했다. 전체 실험 64회 중 측정은 48회다. setup.json에 모델 revision과 버전·설정을, final-manifest.json에 입력·소스 해시를 기록했다.

| 과제 | 구성 | decode 중앙값 초 | 현재 C 대비 speedup 중앙값 | 이전 동일 구성 대비 speedup | 이전 후보·점수 완전 일치 | C와 1위 토큰/EOS 일치 |
|---|---|---:|---:|---:|---:|---:|
| countdown | C | 1.424 | 1.000× | 0.999× | 6/6 | 6/6 |
| countdown | D | 0.915 | 1.556× | 1.278× | 6/6 | 6/6 |
| countdown | E | 0.891 | 1.600× | 1.250× | 6/6 | 6/6 |
| bird | C | 5.605 | 1.000× | 1.000× | 6/6 | 6/6 |
| bird | D | 2.660 | 2.082× | 1.261× | 6/6 | 6/6 |
| bird | E | 2.677 | 2.060× | 1.208× | 6/6 | 6/6 |

이전 실행 대비 속도는 서로 다른 시각의 측정이다. 고정 query 재생에서 수정 전 D/E와 수정본을 같은 실행에 포함해 직접 비교했다. 현재 C와 D/E의 하위 beam 후보는 다를 수 있다. 정답 검증기·SQL voting으로 선택한 답의 정확도는 평가하지 않았다.

실제 각 과제 0번 문항 첫 세 decode 스텝의 첫 레이어에서 동일 query와 KV를 재생했다. 선택·전송 주소 처리·attention을 포함한 호출을 워밍업 3회 후 10회 측정했다. 추가 피크는 호출 직전 allocator 할당량 대비 증가량이다. 캐시가 가열된 조건이다.

| 과제 | 단계 | C | 이전 D | 수정 D | 이전 E | 수정 E |
|---|---:|---:|---:|---:|---:|---:|
| bird | 0 | 120.10 MiB / 1.614 ms | 129.40 MiB / 1.234 ms | 16.19 MiB / 1.032 ms | 129.40 MiB / 1.162 ms | 16.19 MiB / 1.038 ms |
| bird | 1 | 120.44 MiB / 1.336 ms | 129.40 MiB / 1.208 ms | 15.28 MiB / 1.022 ms | 129.40 MiB / 1.133 ms | 15.28 MiB / 1.028 ms |
| bird | 2 | 120.34 MiB / 1.346 ms | 129.94 MiB / 1.205 ms | 15.79 MiB / 1.021 ms | 129.94 MiB / 1.125 ms | 15.79 MiB / 1.024 ms |
| countdown | 0 | 120.11 MiB / 1.562 ms | 130.16 MiB / 1.248 ms | 15.30 MiB / 1.032 ms | 130.16 MiB / 1.159 ms | 15.30 MiB / 1.032 ms |
| countdown | 1 | 120.23 MiB / 1.362 ms | 130.16 MiB / 1.257 ms | 15.30 MiB / 1.015 ms | 130.16 MiB / 1.172 ms | 15.30 MiB / 1.010 ms |
| countdown | 2 | 120.34 MiB / 1.373 ms | 130.16 MiB / 1.259 ms | 15.30 MiB / 1.018 ms | 130.16 MiB / 1.177 ms | 15.30 MiB / 1.013 ms |

| 구간 | 이전 추가 피크 중앙값 MiB | 수정 추가 피크 중앙값 MiB | 이전 지연 중앙값 ms | 수정 지연 중앙값 ms |
|---|---:|---:|---:|---:|
| selection | 119.805 | 15.293 | 0.864 | 0.517 |
| address | 5.257 | 1.395 | 0.224 | 0.162 |

selection은 prefix 점수 계산과 stable 정렬을 포함한다. address는 HiSparse residency 요청과 논리→물리 주소 해석을 포함한다. 이전 D/E의 주소표 재구성은 전체 attention 호출 비교에 포함된다. 각 구간의 피크를 합산해 전체 피크로 해석할 수 없다.

합성 18조건은 beam 1·5·8, private 길이 1·33·129, 공유 생성 길이 0·32를 조합했다. 페이지 점수의 정확한 일치와 attention 출력 atol=1e-3, rtol=1e-2를 검증했다. 실제 query 6건에서도 prefix 점수·정렬이 정확히 같고 attention 출력이 허용 오차를 통과해야 집계가 성공한다. 요청 전체 피크는 prefill을 포함한다. GPU DRAM 하드웨어 카운터는 수집하지 않았다. 각 과제 2문항인 파일럿이므로 전체 데이터셋 품질과 성능으로 일반화하지 않는다.

```sh
source configs/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_HOME=/usr/local/cuda PYTHONPATH="$AISYS_ROOT/src"
.venv-quest/bin/python src/check_attention_de_compact.py
.venv-quest/bin/python src/run_attention_de_compact.py
.venv-quest/bin/python src/run_attention_de_compact_replay.py
.venv-quest/bin/python src/summarize_attention_de_compact.py
```

[선행 D/E 보고서](14-attention-de.md) · [A/B/C 대규모 평가](13-large-countdown-bird.md) · [집계](../results/attention-de-compact/summary.json) · 원본·버전·소스（`runs/attention-de-compact`）
