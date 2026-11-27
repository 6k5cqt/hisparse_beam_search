"""Validate and report Countdown beam-width tradeoffs."""
import argparse
import json
from math import comb
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

from countdown_verifier import verify

RUN = Path("runs/beam-countdown")
REPORT = Path("reports/05-countdown-verifier-beam.md")
INDEX = Path("reports/README.md")
GIB = 2**30


def validate(case, task, width, plan):
    assert case["task"] == task
    config = case["config"]
    assert config["n_best"] == config["beam_width"] == width
    assert config["prefix_tokens"] == plan["input_tokens"]
    candidates = case["candidates"]
    assert 0 < len(candidates) <= width
    assert all(a["score"] >= b["score"] for a, b in zip(candidates, candidates[1:]))
    assert case["raw_correct"] == candidates[0]["valid"]
    assert case["verified_correct"] == any(c["valid"] for c in candidates)
    index = next((i for i, cand in enumerate(candidates) if cand["valid"]), 0)
    assert case["chosen_candidate_index"] == index
    assert case["gpu_hot_reserved_bytes"] == 36 * (width * 8 * 252 + 1) * 16 * 512
    assert case["cpu_kv_bytes"] == plan["input_tokens"] * 147456
    assert len(case["trace"]) <= plan["max_output_tokens"]
    for step, row in enumerate(case["trace"], 1):
        assert row["step"] == step
        assert row["gpu_suffix_bytes"] == step * width * 147456
        assert row["gpu_kv_bytes"] == row["gpu_suffix_bytes"] + row["gpu_hot_occupied_bytes"]
        assert 0 <= row["gpu_hot_duplicate_bytes"] <= row["gpu_hot_occupied_bytes"]
        assert width > 1 or row["gpu_hot_duplicate_bytes"] == 0
        if step == 1:
            assert row["gpu_hot_duplicate_bytes"] == row["duplicate_host_to_gpu_bytes"]


def rescore(case):
    task = case["task"]
    correct = [verify(c["response"], task["numbers"], task["target"]) for c in case["candidates"]]
    return {**case, "raw_correct": correct[0], "verified_correct": any(correct)}


def summarize(rows):
    peaks = [max(case["trace"], key=lambda r: r["gpu_kv_bytes"], default={}) for case in rows]
    return {
        "n": len(rows),
        "raw_correct": sum(case["raw_correct"] for case in rows),
        "verified_correct": sum(case["verified_correct"] for case in rows),
        "median_reserved_gib": median(case["gpu_hot_reserved_bytes"] for case in rows) / GIB,
        "median_peak_kv_gib": median(r.get("gpu_kv_bytes", 0) for r in peaks) / GIB,
        "median_duplicate_at_peak_gib": median(r.get("gpu_hot_duplicate_bytes", 0) for r in peaks) / GIB,
        "median_decode_steps": median(len(case["trace"]) for case in rows),
    }


def paired(earlier, later):
    diffs = [int(b["verified_correct"]) - int(a["verified_correct"])
             for a, b in zip(earlier, later, strict=True)]
    plus, minus = diffs.count(1), diffs.count(-1)
    n = plus + minus
    p = min(1., 2 * sum(comb(n, k) for k in range(min(plus, minus) + 1)) / 2**n)
    return {"newly_correct": plus, "newly_incorrect": minus, "exact_mcnemar_p": p}


def compare(rows, widths, sizes):
    result = {}
    for group in ("all", *map(str, sizes)):
        filtered = {w: [c for c in rows[w] if group == "all" or len(c["task"]["numbers"]) == int(group)]
                    for w in widths}
        if not filtered[widths[0]]:
            continue
        pairs = [(widths[0], widths[1]), (widths[1], widths[2]), (widths[0], widths[2])]
        result[group] = {
            "widths": {str(w): summarize(filtered[w]) for w in widths},
            "pairs": {f"{a}-{b}": paired(filtered[a], filtered[b]) for a, b in pairs},
        }
    return result


def table(headers, body):
    return "\n".join("| " + " | ".join(map(str, row)) + " | "
                     for row in (headers, ["---"] * len(headers), *body))


def quality_table(result):
    return table(["과제", "Beam", "문제 수", "점수 1위 정답", "검증 후 정답", "검증 후 정답률"], [
        ["전체" if group == "all" else f"피연산자 {group}개", w, s["n"], s["raw_correct"],
         s["verified_correct"], f"{s['verified_correct']/s['n']:.1%}"]
        for group, metrics in result.items() for w, s in metrics["widths"].items()
    ])


def plot(result):
    rows = result["all"]["widths"]
    widths = list(map(int, rows))
    items = list(rows.values())
    fig, (quality, mem) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for key, label, color in [
        ("raw_correct", "Top log-prob", "#747b85"),
        ("verified_correct", "Exact verifier", "#236b8e"),
    ]:
        quality.plot(widths, [v[key] / v["n"] * 100 for v in items], marker="o", label=label, color=color)
    for key, label, color in [
        ("median_reserved_gib", "Hot reserved", "#236b8e"),
        ("median_peak_kv_gib", "Peak GPU KV", "#ba4829"),
        ("median_duplicate_at_peak_gib", "Duplicates at KV peak", "#674e8d"),
    ]:
        mem.plot(widths, [v[key] for v in items], marker="o", label=label, color=color)
    quality.set(ylabel="Solved (%)", ylim=(0, 100))
    mem.set(ylabel="GiB", ylim=(0, None))
    for axis in (quality, mem):
        axis.set(xlabel="Beam width", xticks=widths)
        axis.grid(alpha=.2)
        axis.legend()
    fig.savefig(RUN / "quality-memory.png", dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    choose = json.loads((RUN / "tasks.json").read_text())
    support = json.loads((RUN / "support.json").read_text())
    keys = [tuple(sorted(task["numbers"])) for task in [*choose, *support]]
    assert len(keys) == len(set(keys))
    plan = json.loads(Path("configs/beam-countdown.json").read_text())
    widths, sizes = plan["widths"], plan["operand_counts"]
    summary = {}
    complete = True
    for stage in ("development", "holdout"):
        cases = {w: [] for w in widths}
        for i, task in enumerate(choose):
            if task["split"] != stage:
                continue
            paths = [RUN / stage / f"{i:02d}-w{w}.json" for w in widths]
            if not all(path.exists() for path in paths):
                complete = False
                continue
            for path, width in zip(paths, widths, strict=True):
                case = json.loads(path.read_text())
                validate(case, task, width, plan)
                cases[width].append(rescore(case))
        summary[stage] = compare(cases, widths, sizes)
        print(f"{stage}: {len(cases[widths[0]])}/{sum(t['split'] == stage for t in choose)} paired puzzles")
    if not complete and not args.partial:
        raise RuntimeError("Some paired results are missing")
    target = RUN / ("summary.json" if complete else "summary-partial.json")
    target.write_text(json.dumps(summary, indent=2) + "\n")
    if not complete:
        return

    holdout = summary["holdout"]
    plot(holdout)
    rows = holdout["all"]["widths"]
    n = rows["1"]["n"]
    memory = table(["Beam", "Hot 예약 GiB", "GPU KV 피크 GiB", "피크 시 중복 hot GiB",
                    "Decode 스텝 중앙값"], [
        [w, f"{s['median_reserved_gib']:.3f}", f"{s['median_peak_kv_gib']:.3f}",
         f"{s['median_duplicate_at_peak_gib']:.3f}", f"{s['median_decode_steps']:g}"]
        for w, s in rows.items()
    ])
    pairs = table(["Beam 변화", "새 정답", "새 오답", "Exact McNemar p"], [
        [w, s["newly_correct"], s["newly_incorrect"], f"{s['exact_mcnemar_p']:.4f}"]
        for w, s in holdout["all"]["pairs"].items()
    ])
    setup = json.loads((RUN / "holdout/setup.json").read_text())
    scores = [r["verified_correct"] for r in rows.values()]
    finding = "검증 후 전체 정답 수가 beam 1→5→8에서 연속으로 증가했다."
    if not scores[0] < scores[1] < scores[2]:
        finding = "검증 후 전체 정답 수에서 beam 1→5→8의 연속 증가를 확인하지 못했다."
    example = ""
    for narrow, wide in zip(cases[5], cases[8], strict=True):
        if narrow["verified_correct"] or not wide["verified_correct"]:
            continue
        task = wide["task"]
        correct = next(c["response"] for c in wide["candidates"]
                       if verify(c["response"], task["numbers"], task["target"]))
        examples = ", ".join(map(str, task["numbers"]))
        example = (
            f"예를 들어 소스 행 {task['source_row']}의 피연산자는 {examples}, 목표는 {task['target']}이었다. "
            f"Beam 5의 1위 후보는 `{narrow['candidates'][0]['response']}`였고 검증을 통과한 후보는 없었다. "
            f"Beam 8에서는 `{correct}`를 생성해 선택했다."
        )
        break
    text = f"""# Countdown의 beam 폭, 검증 후 정답률과 KV 메모리

[보고서 색인](README.md) · [LongBench v2 beam 결과](04-beam-longbench.md) · [vLLM 베이스라인](02-vllm-baseline.md)

검증 가능한 긴 입력에서 beam을 넓힐 가치가 생기는지 확인했다. 같은 Qwen3-4B BF16·Quest·HiSparse worker로 8,192토큰 입력에서 beam 1·5·8을 개별 실행했다. 모든 폭에 같은 산술 검증기를 적용했다.

## 고정 검증 세트

{finding} 원점수 1위와 검증 후 선택을 함께 표시했다. 5→8의 차이는 2건이므로 이 구간의 추가 이득은 불확실하다.

{quality_table(holdout)}

**전체 문항의 짝지은 차이**

{pairs}

{example}

## GPU KV

{memory}

문항별 최대 GPU KV 점유량과 같은 시점의 중복 상주량을 구한 뒤 중앙값을 보고했다. 중복은 층과 KV head별로 여러 beam의 hot 슬롯에 들어간 같은 prefix KV 원본 행을 한 벌로 셌을 때 줄어드는 바이트다. 이 값은 해당 순간의 중복분이며, 공유 버퍼를 적용한 실제 예약 절감량은 별도 A/B에서 재야 한다.

![Beam 폭에 따른 검증 후 정답률과 GPU KV](../runs/beam-countdown/quality-memory.png)

## 실행과 해석 범위

- TinyZero의 공개 Countdown 데이터에서 seed {plan['seed']}로 개발용 12건, 검증용 {n}건과 프롬프트 예시를 뽑았다. 피연산자 멀티셋이 겹치지 않게 분리했다. 원본 데이터 revision은 `{plan['dataset_revision']}`이다. 공식 벤치마크 점수와 구분되는 프로젝트 내부 고정 분할이다. [TinyZero Countdown 데이터](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4)
- 프롬프트에는 같은 규칙의 풀이 예시와 평가 문항의 피연산자·목표값을 넣었다. 평가 문항의 풀이 식은 사용하지 않았다. 검증기는 문자열을 제한된 산술 AST로 읽어 각 피연산자를 지정된 횟수만큼 썼는지, 유리수 연산 결과가 목표값과 같은지 검사했다. 개발 출력에서 확인한 Markdown과 단순 LaTeX 표시를 정규화하는 동일 규칙으로 두 분할의 원본 후보를 다시 채점했다.
- 후보는 누적 토큰 log-prob순으로 정렬했다. 검증을 통과한 후보 중 모델 점수가 가장 높은 식을 제출하고, 통과 후보가 없으면 점수 1위 식을 제출했다. 목표값은 입력에 주어지므로 실제 추론에 적용할 수 있는 선택 규칙이다. Beam 폭마다 후보를 독립적으로 다시 생성했다. EOS를 허용했고 출력은 최대 {plan['max_output_tokens']}토큰이었다.
- 검증기로 정답 식을 판별할 수 있는 조건의 결과다. 기존 [LongBench v2 원래 QA 결과](04-beam-longbench.md)에는 같은 검증 규칙을 적용할 수 없으며 해당 결과의 해석 범위는 그대로 유지된다.
- {setup['gpu']} 1장, CUDA {setup['cuda']}, vLLM {setup['vllm']}. vLLM upstream `{setup['upstream_vllm_commit']}`, Qwen3-4B `{setup['model']['revision']}`. 16토큰 페이지, query head당 K=64, beam·layer·KV head당 hot buffer 252페이지.

## 개발 세트

{quality_table(summary['development'])}

## 재현과 원본

```bash
source configs/env.sh
.venv-quest/bin/hf download Jiayi-Pan/Countdown-Tasks-3to4 data/train-00000-of-00001.parquet \\
  --repo-type dataset --revision {plan['dataset_revision']}
bash src/run_beam_countdown.sh prepare
bash src/run_beam_countdown.sh smoke
bash src/run_beam_countdown.sh development
bash src/run_beam_countdown.sh holdout
.venv/bin/python src/summarize_beam_countdown.py
```

- [실행 설정](../configs/beam-countdown.json) · [고정 문항](../runs/beam-countdown/tasks.json) · [예시](../runs/beam-countdown/support.json) · [입력 토큰](../runs/beam-countdown/prompts.npy)
- [검증 세트 원본과 실행 환경](../runs/beam-countdown/holdout/) · [검증 로그](../runs/beam-countdown/holdout.log) · [집계](../runs/beam-countdown/summary.json)
"""
    REPORT.write_text(text)
    index = INDEX.read_text().splitlines()
    scores_text = "→".join(f"{score}/{n}" for score in scores)
    listing = (f"| [05. Countdown 검증기와 beam 폭]({REPORT.name}) | 8K 입력, 고정 검증 {n}건, beam 1·5·8 | "
               f"검증 후 정답 {scores_text}. "
               f"GPU hot 예약 {rows['1']['median_reserved_gib']:.2f}→{rows['8']['median_reserved_gib']:.2f} GiB | "
               "[집계](../runs/beam-countdown/summary.json) · [실행 폴더](../runs/beam-countdown/) |")
    i = next((i for i, row in enumerate(index) if row.startswith("| [05.")), None)
    if i is None:
        i = next(i for i, row in enumerate(index) if row.startswith("| [04."))
        index.insert(i + 1, listing)
    else:
        index[i] = listing
    INDEX.write_text("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
