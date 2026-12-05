# 현재 연구 기준: Beam 4

현재 주 비교는 beam 4이며 Background와 지연 확장은 beam 1·2·4·8이다. Countdown 1,024문항·BIRD dev 1,534문항의 A–E 전체 평가가 완료됐다.

- [현재 프로젝트 개요와 실험 순서](reports/shared-kv-attention/PROJECT_OVERVIEW.md)
- [전체 Background·Method·Evaluation 보고서](reports/shared-kv-attention/README.md)
- [Background 1·2·4·8 상세](reports/shared-kv-attention/reports/18-background-beam-1248.md)
- [Beam 4 전체 A–E 상세](reports/shared-kv-attention/reports/19-beam4-abcde.md)
- [현재 고정 실험 설정](configs/beam4-abcde.json)
- [이전 beam 5 통합 보고서](reports/shared-kv-attention/reports/17-shared-kv-attention-research-beam5.md)

모델·데이터와 원본 실행 폴더는 보고서에 명시한 컨테이너 작업 루트에 준비한다. 재현 실행은 `source configs/env.sh` 후 `bash src/run_beam4.sh`다. 이미 측정한 A 기준 결과를 재사용하는 절차와 고정 입력·revision은 현재 보고서를 따른다.
