"""Validate paired LongBench v2 results and summarize beam-width effects."""
import argparse
import json
from math import comb
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt

RUN = Path("runs/beam-longbench")
REPORT = Path("reports/04-beam-longbench.md")
INDEX = Path("reports/README.md")
GIB = 2**30
MIB = 2**20


def check(case, doc, width, plan):
    assert case["document"] == doc
    assert case["config"]["beam_width"] == width
    trace = case["trace"]
    assert len(trace) <= plan["max_output_tokens"]
    assert case["correct"] == (case["prediction"] == doc["answer"])
    assert case["prediction"] in {None, *"ABCD"}
    assert case["cpu_kv_bytes"] == plan["input_tokens"] * 147456
    assert case["gpu_hot_reserved_bytes"] == 36 * (width * 8 * 252 + 1) * 16 * 512
    for i, row in enumerate(trace, 1):
        assert row["step"] == i
        assert row["gpu_suffix_bytes"] == i * width * 147456
        assert row["gpu_kv_bytes"] == row["gpu_hot_occupied_bytes"] + row["gpu_suffix_bytes"]
        assert 0 <= row["gpu_hot_duplicate_bytes"] <= row["gpu_hot_occupied_bytes"]
        assert row["gpu_hot_occupied_bytes"] <= case["gpu_hot_reserved_bytes"]
        assert 0 <= row["duplicate_host_to_gpu_bytes"] <= row["host_to_gpu_bytes"]
        assert width != 1 or row["gpu_hot_duplicate_bytes"] == row["duplicate_host_to_gpu_bytes"] == 0
        if i == 1:
            assert row["gpu_hot_duplicate_bytes"] == row["duplicate_host_to_gpu_bytes"]
    assert len(case["winner"]["token_ids"]) <= plan["max_output_tokens"]


def summarize(cases, width, matched_steps):
    def peak(case, key):
        return max((row[key] for row in case["trace"]), default=0)

    def average(case, key):
        return mean(row[key] for row in case["trace"]) if case["trace"] else 0

    duplicate_at_peak = []
    for case in cases:
        row = max(case["trace"], key=lambda row: row["gpu_kv_bytes"], default=None)
        duplicate_at_peak.append(0 if row is None else row["gpu_hot_duplicate_bytes"] / GIB)
    common_rows = [case["trace"][step - 1] if step else {}
                   for case, step in zip(cases, matched_steps, strict=True)]
    result = {
        "median_matched_step": median(matched_steps),
        "median_matched_gpu_kv_gib": median(row.get("gpu_kv_bytes", 0) / GIB for row in common_rows),
        "median_matched_duplicate_hot_gib": median(
            row.get("gpu_hot_duplicate_bytes", 0) / GIB for row in common_rows
        ),
        "n": len(cases),
        "correct": sum(case["correct"] for case in cases),
        "unparsed": sum(case["prediction"] is None for case in cases),
        "eos": sum(case["winner"]["ended_with_eos"] for case in cases),
        "median_answer_tokens": median(len(case["winner"]["token_ids"]) for case in cases),
        "median_decode_beam_tokens": median(len(case["trace"]) * width for case in cases),
        "median_hot_reserved_gib": median(case["gpu_hot_reserved_bytes"] / GIB for case in cases),
        "median_cpu_kv_gib": median(case["cpu_kv_bytes"] / GIB for case in cases),
        "median_quest_index_mib": median(case["gpu_quest_index_bytes"] / MIB for case in cases),
        "median_extra_cuda_allocated_gib": median(
            (case["cuda_peak_allocated_bytes"] - case["cuda_idle_allocated_bytes"]) / GIB for case in cases
        ),
        "median_hot_peak_gib": median(peak(case, "gpu_hot_occupied_bytes") / GIB for case in cases),
        "median_suffix_peak_gib": median(peak(case, "gpu_suffix_bytes") / GIB for case in cases),
        "median_gpu_kv_peak_gib": median(peak(case, "gpu_kv_bytes") / GIB for case in cases),
        "median_duplicate_peak_gib": median(peak(case, "gpu_hot_duplicate_bytes") / GIB for case in cases),
        "median_duplicate_at_kv_peak_gib": median(duplicate_at_peak),
        "median_h2d_mib_per_step": median(average(case, "host_to_gpu_bytes") / MIB for case in cases),
        "median_duplicate_h2d_mib_per_step": median(
            average(case, "duplicate_host_to_gpu_bytes") / MIB for case in cases
        ),
    }
    result["accuracy"] = result["correct"] / result["n"]
    return result


def paired(reference, candidates):
    changes = [int(b["correct"]) - int(a["correct"]) for a, b in zip(reference, candidates, strict=True)]
    wins, losses = changes.count(1), changes.count(-1)
    discordant = wins + losses
    p = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(wins, losses) + 1)) / (2**discordant))
    return {"wins": wins, "losses": losses, "delta_accuracy": mean(changes), "exact_mcnemar_p": p}


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in (headers, ["---"] * len(headers), *rows))


def plot(summaries):
    fig, (quality, mem) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    widths = [int(width) for width in summaries]
    rows = list(summaries.values())
    quality.bar(widths, [100 * r["accuracy"] for r in rows], color="#236b8e")
    for pos, row in zip(widths, rows, strict=True):
        quality.text(pos, 100 * row["accuracy"] + 2, f"{row['correct']}/{row['n']}", ha="center")
    quality.set(xlabel="Beam width", ylabel="Accuracy (%)", ylim=(0, 105))
    for key, label, color in [
        ("median_hot_reserved_gib", "Hot reserved", "#236b8e"),
        ("median_gpu_kv_peak_gib", "Peak GPU KV", "#ba4829"),
        ("median_duplicate_at_kv_peak_gib", "Duplicates at KV peak", "#674e8d"),
    ]:
        mem.plot(widths, [r[key] for r in rows], marker="o", label=label, color=color)
    mem.set(xlabel="Beam width", ylabel="GiB", ylim=(0, None))
    mem.legend()
    for axis in (quality, mem):
        axis.set_xticks(widths)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.2)
    fig.savefig(RUN / "quality-memory.png", dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    cases_path = RUN / "cases"
    tasks = json.loads((RUN / "documents.json").read_text())
    setup = json.loads((cases_path / "setup.json").read_text())
    plan = setup["plan"]
    widths = plan["widths"]
    groups = {width: [] for width in widths}
    for index, doc in enumerate(tasks):
        paths = {width: cases_path / f"{index:02d}-w{width}.json" for width in widths}
        if not all(p.exists() for p in paths.values()):
            continue
        for width, path in paths.items():
            case = json.loads(path.read_text())
            check(case, doc, width, plan)
            groups[width].append(case)
    completed = len(groups[1])
    if completed < len(tasks) and not args.partial:
        raise RuntimeError(f"Only {completed}/{len(tasks)} paired cases are complete")
    if not completed:
        print("No paired cases are complete")
        return
    matched_steps = [min(len(case["trace"]) for case in row)
                     for row in zip(*groups.values(), strict=True)]
    summaries = {str(width): summarize(rows, width, matched_steps) for width, rows in groups.items()}
    comparisons = {str(width): paired(groups[1], groups[width]) for width in widths if width != 1}
    complete = completed == len(tasks)
    path = RUN / ("summary.json" if complete else "summary-partial.json")
    path.write_text(json.dumps({"completed_paired_documents": completed, "widths": summaries,
                                "comparisons_vs_beam_1": comparisons}, indent=2) + "\n")
    print(f"Validated {completed}/{len(tasks)} paired documents")
    if not complete:
        return

    plot(summaries)
    quality = table(["Beam", "정답", "정답률", "답 추출 실패", "EOS 종료", "최종 출력 토큰 중앙값",
                     "Decode에 입력한 beam 토큰 중앙값"], [
        [width, f"{r['correct']}/{r['n']}", f"{r['accuracy']:.1%}", r["unparsed"], r["eos"],
         r["median_answer_tokens"], r["median_decode_beam_tokens"]] for width, r in summaries.items()
    ])
    memory = table(["Beam", "Hot 예약 GiB", "GPU KV 피크 GiB", "피크 시 중복 hot GiB",
                    "Suffix KV 피크 MiB", "H2D MiB/스텝"], [
        [width, f"{r['median_hot_reserved_gib']:.3f}", f"{r['median_gpu_kv_peak_gib']:.3f}",
         f"{r['median_duplicate_at_kv_peak_gib']:.3f}", f"{1024*r['median_suffix_peak_gib']:.2f}",
         f"{r['median_h2d_mib_per_step']:.2f}"] for width, r in summaries.items()
    ])
    matched = table(["Beam", "공통 시점 GPU KV GiB", "공통 시점 중복 hot GiB"], [
        [width, f"{r['median_matched_gpu_kv_gib']:.3f}", f"{r['median_matched_duplicate_hot_gib']:.3f}"]
        for width, r in summaries.items()
    ])
    comparisons_text = " ".join(
        f"Beam {w}에서 {r['wins']}건을 새로 맞히고 {r['losses']}건을 새로 틀렸다"
        f"(차이 {100*r['delta_accuracy']:+.1f}%p, exact McNemar p={r['exact_mcnemar_p']:.3f})."
        for w, r in comparisons.items()
    )
    quality_line = ", ".join(f"beam {w} {r['correct']}/{r['n']}" for w, r in summaries.items())
    interpretation = ""
    if all(result["delta_accuracy"] <= 0 for result in comparisons.values()):
        interpretation = (
            "이 조건에서 beam을 넓혀 정답률이 높아지는 결과는 얻지 못했다. "
            "중복 상주량은 넓은 beam을 운영할 때의 메모리 부담을 보여준다. "
            "이 표본에서는 품질 유지를 위해 넓은 beam이 필요하다는 근거가 확보되지 않았다."
        )
    text = f"""# LongBench v2의 beam 폭별 품질과 KV 메모리

[보고서 색인](README.md) · [컨텍스트 길이별 메모리](03-context-kv-memory.md) · [vLLM 베이스라인](02-vllm-baseline.md)

컨텍스트 길이 실험에서 고정한 LongBench v2 단일 문서 QA 24건을 지난번과 같은 Qwen3-4B BF16·Quest·HiSparse worker에서 16,384 입력 토큰으로 평가했다. 각 문서에서 beam 1·5·8의 최종 답과 메모리를 짝지어 비교했다.

## 품질

{quality}

Beam 1과 같은 문서를 기준으로 비교했다. {comparisons_text} 이 표본은 32K 이상 문서로 구성한 단일 문서 QA 24건이므로 결과의 범위는 이 조건으로 한정된다.

## KV 메모리

{memory}

{interpretation}

메모리 수치는 문서별 피크 또는 고정 예약량의 중앙값이다. 피크 시 중복 hot은 각 문서에서 전체 GPU KV 점유가 최대였던 스텝에 같은 층과 KV head에서 같은 prefix 원본 행이 여러 hot 슬롯에 들어간 중복분이다. 이는 중복 상주량이며 shared buffer 적용 후의 절감 실측은 별도 비교가 필요하다. H2D는 첫 스텝을 포함한 문서별 평균의 중앙값이다.

문서별로 세 폭이 모두 도달한 마지막 decode 스텝에서도 비교했다. 공통 시점의 스텝 중앙값은 {median(matched_steps):g}였다.

{matched}

![Beam 폭에 따른 정답률과 GPU KV 메모리](../runs/beam-longbench/quality-memory.png)

## 설정

- Dataset revision은 `{plan['dataset_revision']}`이다. 기존 문서 ID와 정답을 유지했다. 간단한 설명과 지정된 답 형식을 요청하는 prompt에 맞춰 같은 문서의 앞부분을 잘랐다. Qwen 채팅 템플릿에서 thinking을 껐고, 동일 문서의 입력 토큰은 beam 폭 전체에서 동일했다. [LongBench v2 데이터](https://huggingface.co/datasets/zai-org/LongBench-v2)
- 누적 토큰 log-prob가 가장 높은 beam을 채점했다. 모든 폭에서 EOS를 허용하고 최대 {plan['max_output_tokens']}개 토큰을 생성했다. 출력에서 마지막으로 발견된 공식 답 문구에서 A–D를 추출하고 추출 실패는 오답으로 집계했다. 프롬프트와 디코딩을 이 비교에 맞춰 고정했으며 정확도는 공식 전체 데이터 점수와 구분한다. [LongBench v2 공식 평가 코드](https://github.com/THUDM/LongBench/blob/{plan['reference_longbench_commit']}/pred.py)
- {setup['gpu']} 1장, vLLM {setup['vllm']}, CUDA {setup['cuda']}. 모델 revision은 `{setup['model']['revision']}`, vLLM upstream commit은 `{setup['upstream_vllm_commit']}`이다. Quest는 16토큰 페이지와 query head당 K=64를 사용했다. GPU 인덱스, CPU KV, suffix, allocator 피크와 논리 KV는 원본과 집계에 같이 기록했다.

## 재현과 원본

```bash
source configs/env.sh
bash src/run_beam_longbench.sh --prepare
bash src/run_beam_longbench.sh --smoke
bash src/run_beam_longbench.sh
.venv/bin/python src/summarize_beam_longbench.py
```

- [실행 설정](../configs/beam-longbench.json) · [문서와 입력 해시](../runs/beam-longbench/documents.json) · [입력 토큰](../runs/beam-longbench/prompts.npy)
- [문서별 출력 및 KV 계측](../runs/beam-longbench/cases/) · [실행 환경](../runs/beam-longbench/cases/setup.json) · [집계](../runs/beam-longbench/summary.json) · [실행 로그](../runs/beam-longbench/run.log)
"""
    REPORT.write_text(text)
    index = INDEX.read_text().splitlines()
    line = (f"| [04. LongBench v2 beam 폭별 품질과 KV 메모리]({REPORT.name}) | 16K 입력, "
            f"단일 문서 QA {completed}건, beam 1·5·8 | 정답 {quality_line}. "
            f"GPU hot 예약 {summaries['1']['median_hot_reserved_gib']:.2f}→"
            f"{summaries['8']['median_hot_reserved_gib']:.2f} GiB | "
            "[집계](../runs/beam-longbench/summary.json) · [실행 폴더](../runs/beam-longbench/) |")
    i = next((i for i, row in enumerate(index) if row.startswith("| [04.")), None)
    if i is None:
        i = next(i for i, row in enumerate(index) if row.startswith("| [03."))
        index.insert(i + 1, line)
    else:
        index[i] = line
    INDEX.write_text("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
