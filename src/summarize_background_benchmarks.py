"""Validate paired Background run traces and render reproducible results."""
import argparse
import json
from math import comb
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

REPORTS = {"bird": ("06-background-bird.md", "BIRD-SQL"),
           "repocod": ("07-background-repocod.md", "REPOCOD")}
INDEX = Path("reports/README.md")
GIB, MIB = 2**30, 2**20


def metrics(path, task, width):
    case = json.loads(path.read_text())
    with np.load(path.parent / case["layer_trace"], allow_pickle=False) as z:
        hist = z["selection_multiplicity"]
        transfer = z["layer_transfer_bytes"]
    rows = case["trace"]
    steps = len(rows)
    assert case["task"] == task and case["config"]["beam_width"] == width
    assert hist.shape == (steps, 36, 2, width + 1) and transfer.shape == (steps, 36, 4)
    assert np.all(hist >= 0) and np.all(transfer >= 0)
    length = task["input_tokens"]
    assert np.all(hist[:, :, 0].sum(-1) == length // 16 * 8)
    assert case["cpu_kv_bytes"] == length * 147456
    assert case["gpu_hot_reserved_bytes"] == 36 * (width * 8 * min(252, length // 16) + 1) * 8192
    rank = np.arange(width + 1)
    if steps:
        actual, distinct, occupied, duplicate = transfer.sum(axis=1).T
        np.testing.assert_array_equal(actual, [r["host_to_gpu_bytes"] for r in rows])
        np.testing.assert_array_equal(actual - distinct, [r["duplicate_host_to_gpu_bytes"] for r in rows])
        np.testing.assert_array_equal(occupied, [r["gpu_hot_occupied_bytes"] for r in rows])
        np.testing.assert_array_equal(duplicate, [r["gpu_hot_duplicate_bytes"] for r in rows])
        assert np.all(actual >= distinct) and np.all(occupied >= duplicate)
        assert width > 1 or np.all((actual == distinct) & (duplicate == 0))
        assert int(actual[0]) == int((hist[0, :, 0] * rank).sum()) * 8192
        assert not hist[:16, :, 1, 1:].any()
        for i, row in enumerate(rows, 1):
            assert row["step"] == i and row["gpu_suffix_bytes"] == i * width * 147456
    totals = hist.sum(axis=(0, 1))
    result = {
        "quality": int(case["evaluation"]["correct"]) if "evaluation" in case else None,
        "top1": int(case["evaluation"]["top1_correct"]) if "evaluation" in case
        and "top1_correct" in case["evaluation"] else None,
        "any_correct": int(case["evaluation"]["any_correct"]) if "evaluation" in case
        and "any_correct" in case["evaluation"] else None,
        "selected_executable": (
            int(case["candidates"][case["evaluation"]["selected_candidate"]].get("executable",
                case["evaluation"].get("syntax_found", False))) if "evaluation" in case else None
        ),
        "stepwise": [(r["gpu_kv_bytes"] / GIB, r["gpu_hot_duplicate_bytes"] / GIB) for r in rows],
        "decode_cap": int(steps == case["config"]["decode_steps"]),
        "selected_eos": (
            int(case["candidates"][case["evaluation"]["selected_candidate"]]["ended_with_eos"])
            if "evaluation" in case else None
        ),
        "decode_steps": steps,
        "decode_beam_tokens": steps * width,
        "reserved": case["gpu_hot_reserved_bytes"] / GIB,
        "peak_kv": 0,
        "duplicate_at_peak": 0,
        "h2d_mib_per_step": 0,
        "duplicate_h2d_mib_per_step": 0,
        "duplicate_h2d_steady_mib_per_step": 0,
        "h2d_redundancy_pct": 0,
        "overlap_pct": {"prefix": {}, "all": {}},
    }
    for label, counts in [("prefix", totals[0]), ("all", totals.sum(0))]:
        denom = int(rank @ counts)
        for threshold in range(2, width + 1):
            savings = int((np.maximum(rank - 1, 0) * (rank >= threshold)) @ counts)
            assert 0 <= savings <= denom
            result["overlap_pct"][label][str(threshold)] = savings * 100 / denom if denom else 0
    if steps:
        peak = max(rows, key=lambda r: r["gpu_kv_bytes"])
        result.update(peak_kv=peak["gpu_kv_bytes"] / GIB,
                      duplicate_at_peak=peak["gpu_hot_duplicate_bytes"] / GIB,
                      h2d_mib_per_step=float(actual.mean() / MIB),
                      duplicate_h2d_mib_per_step=float((actual - distinct).mean() / MIB),
                      h2d_redundancy_pct=float((actual - distinct).sum() * 100 / max(1, actual.sum())))
        if steps > 1:
            result["duplicate_h2d_steady_mib_per_step"] = float((actual - distinct)[1:].mean() / MIB)
    return result


def summarize(rows, width):
    data = {"docs": len(rows)}
    for key in ("quality", "top1", "any_correct", "selected_executable", "selected_eos", "decode_cap"):
        observed = [r[key] for r in rows if r[key] is not None]
        data[key + "_n"] = len(observed)
        data[key] = sum(observed) if observed else None
    for key in ("decode_steps", "decode_beam_tokens", "reserved", "peak_kv", "duplicate_at_peak",
                "h2d_mib_per_step", "duplicate_h2d_mib_per_step", "duplicate_h2d_steady_mib_per_step",
                "h2d_redundancy_pct"):
        data[key] = median(r[key] for r in rows)
    data["matched_step"] = median(r["matched_step"] for r in rows)
    data["matched_kv"] = median(r["matched_kv"] for r in rows)
    data["matched_duplicates"] = median(r["matched_duplicates"] for r in rows)
    data["overlap_pct"] = {scope: {str(i): median(r["overlap_pct"][scope][str(i)] for r in rows)
                                   for i in range(2, width + 1)} for scope in ("prefix", "all")}
    return data


def pair(first, second):
    delta = [b["quality"] - a["quality"] for a, b in zip(first, second, strict=True)
             if a["quality"] is not None and b["quality"] is not None]
    wins, losses = delta.count(1), delta.count(-1)
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / (2**n))
    return {"n": len(delta), "wins": wins, "losses": losses, "p_two_sided": p}


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in (headers, ["---"] * len(headers), *rows))


def quality_entry(data, key):
    return "—" if data[key] is None else f"{data[key]}/{data[key + '_n']}"


def figures(root, rows):
    colors = ["#236B8E", "#BA4829", "#674E8D"]
    widths = [int(w) for w in rows]
    dot = list(rows.values())
    fig, (q, kv) = plt.subplots(1, 2, figsize=(9.5, 4), layout="constrained")
    q.bar(widths, [r["quality"] * 100 / r["quality_n"] for r in dot], color=colors)
    q.set(ylabel="Correct outputs (%)", ylim=(0, 100))
    for key, legend, color in zip(("reserved", "peak_kv", "duplicate_at_peak"),
                                  ("Hot reserved", "Peak GPU KV", "Duplicates at peak"), colors, strict=True):
        kv.plot(widths, [r[key] for r in dot], marker="o", label=legend, color=color)
    kv.set(ylabel="GiB", ylim=(0, None))
    kv.legend()
    for axis in (q, kv):
        axis.set(xlabel="Beam width", xticks=widths)
        axis.grid(axis="y", alpha=.2)
    fig.savefig(root / "quality-memory.png", dpi=170)
    plt.close(fig)

    fig, (selection, traffic) = plt.subplots(1, 2, figsize=(9.5, 4), layout="constrained")
    for w, r, color in zip(widths, dot, colors, strict=True):
        values = r["overlap_pct"]["all"]
        if values:
            selection.plot([int(t) for t in values], list(values.values()), label=f"Beam {w}", marker="o", color=color)
    selection.set(xlabel="Minimum beams selecting the same KV (k)", ylabel="Rk (%)", ylim=(0, 100))
    selection.legend()
    traffic.bar(widths, [r["duplicate_h2d_mib_per_step"] for r in dot], color=colors)
    traffic.set(xlabel="Beam width", xticks=widths, ylabel="Duplicate H2D (MiB per step)")
    for axis in (selection, traffic):
        axis.grid(axis="y", alpha=.2)
    fig.savefig(root / "selection-misses.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=REPORTS)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    report_name, name = REPORTS[args.benchmark]
    root = Path(f"runs/background-{args.benchmark}")
    cases = root / "cases"
    setup = json.loads((cases / "setup.json").read_text())
    tasks = json.loads((root / "tasks.json").read_text())
    widths = setup["plan"]["widths"]
    assert len(tasks) == setup["executed_documents"] == len({t["id"] for t in tasks})
    groups = {w: [] for w in widths}
    for i, task in enumerate(tasks):
        paths = {w: cases / f"{i:02d}-w{w}.json" for w in widths}
        if not all(p.exists() for p in paths.values()):
            continue
        for width, path in paths.items():
            groups[width].append(metrics(path, task, width))
    n = len(groups[1])
    if not n:
        print("No locally complete beam triplets")
        return
    for entries in zip(*groups.values(), strict=True):
        step = min(row["decode_steps"] for row in entries)
        for row in entries:
            kv, duplicates = row["stepwise"][step - 1] if step else (0, 0)
            row.update(matched_step=step, matched_kv=kv, matched_duplicates=duplicates)
    summary = {str(w): summarize(rows, w) for w, rows in groups.items()}
    pairs = {f"{a}→{b}": pair(groups[a], groups[b]) for a, b in [(1, 5), (1, 8), (5, 8)]}
    complete = n == len(tasks) and all(s["quality_n"] == n for s in summary.values())
    if not complete and not args.partial:
        raise RuntimeError(f"Only {n}/{len(tasks)} completed beam triplets (grading may be pending)")
    target = root / ("summary.json" if complete else "summary-partial.json")
    target.write_text(json.dumps({"documents": n, "widths": summary, "paired": pairs}, indent=2) + "\n")
    print(f"Validated {n}/{len(tasks)} triplets, graded = {complete}")
    if not complete:
        return

    figures(root, summary)
    if args.benchmark == "bird":
        quality = table(["Beam", "최종 정답", "모델 1위 정답", "후보 정답 포함",
                         "선택 SQL 실행 성공", "Beam decode 토큰 중앙값"], [
            [w, *(quality_entry(r, key) for key in ("quality", "top1", "any_correct", "selected_executable")),
             f"{r['decode_beam_tokens']:g}"] for w, r in summary.items()
        ])
    else:
        quality = table(["Beam", "최종 정답", "구문 통과 후보 제출", "Beam decode 토큰 중앙값"], [
            [w, quality_entry(r, "quality"), quality_entry(r, "selected_executable"),
             f"{r['decode_beam_tokens']:g}"] for w, r in summary.items()
        ])
    stops = " · ".join(f"beam {w} {r['decode_cap']}/{r['docs']}건" for w, r in summary.items())
    memory = table(["Beam", "Hot 예약 GiB", "GPU KV 피크 GiB", "피크 시 중복 상주 GiB"], [
        [w, f"{r['reserved']:.3f}", f"{r['peak_kv']:.3f}", f"{r['duplicate_at_peak']:.3f}"]
        for w, r in summary.items()
    ])
    pair_text = " ".join(f"{w}에서 새 정답 {r['wins']}건, 새 오답 {r['losses']}건이었다."
                         for w, r in pairs.items())
    selection = table(["Beam", "R2", "모든 beam이 공유하는 Rk", "H2D MiB/스텝",
                       "중복 H2D MiB/스텝", "첫 스텝 이후 중복 H2D MiB/스텝"], [
        [w, f"{r['overlap_pct']['all'].get('2', 0):.2f}%" if int(w) > 1 else "—",
         f"{r['overlap_pct']['all'].get(w, 0):.2f}%" if int(w) > 1 else "—",
         f"{r['h2d_mib_per_step']:.2f}", f"{r['duplicate_h2d_mib_per_step']:.2f}",
         f"{r['duplicate_h2d_steady_mib_per_step']:.2f}"]
        for w, r in summary.items()
    ])
    lengths = [t["input_tokens"] for t in tasks]
    length_label = f"{min(lengths):,}"
    if min(lengths) != max(lengths):
        length_label += f"–{max(lengths):,}"
    matched = table(["Beam", "공통 시점 GPU KV GiB", "공통 시점 중복 상주 GiB"], [
        [w, f"{r['matched_kv']:.3f}", f"{r['matched_duplicates']:.3f}"]
        for w, r in summary.items()
    ])
    if args.benchmark == "bird":
        setup_detail = (
            "공개 BIRD dev 2024-06-27에서 난이도별 6건을 seed 42로 뽑았다. "
            "전체 SQLite 스키마, 컬럼 설명, 샘플 행, 문제의 evidence를 입력으로 사용했다. "
            "읽기 전용 SQLite에서 성공한 SQL을 반환 행 집합별로 묶어 투표했다. "
            "완전히 같은 후보 문자열은 한 표만 부여하고 동점은 원래 후보 순서로 해결했다. "
            "공식 정답 SQL은 최종 실행 결과 비교에만 사용했다. 쿼리당 3초와 100,000행을 상한으로 뒀다. "
            "후보 정답 포함은 선택 가능한 후보에 정답이 있었는지 보여주는 진단 지표다. "
            "[공식 BIRD](https://bird-bench.github.io/)"
        )
        prerequisites = "공식 BIRD dev 묶음을 작업 루트 `.cache/bird/dev_20240627`에 풀고 내부 `dev_databases.zip`도 해제한다. 실행 설정에 묶음 SHA-256과 미러 revision을 남겼다."
    else:
        setup_detail = (
            "REPOCOD test와 Unified 1.1을 연결해 more-itertools와 SymPy에서 각각 6건을 골랐다. "
            "파일·저장소 수준 문항에서 공식 FAIL_TO_PASS가 1–16개이며 기준 함수는 해당 테스트를 통과하고 "
            "빈 본문은 첫 테스트에서 실패하는 조건을 요구했다. 목표 함수 본문을 가린 소스와 관련 모듈을 입력으로 제공했다. "
            "모델 점수 순으로 구문 검사를 통과한 첫 후보의 본문을 삽입하고, 선택에 사용하지 않은 공식 테스트를 격리 실행했다. "
            "파일/저장소 선택과 샘플 구성에 따른 결과이며 공식 전체 점수와 구분한다. "
            "[REPOCOD 논문](https://aclanthology.org/2025.acl-long.1204/) · "
            "[공식 데이터](https://huggingface.co/datasets/lt-asset/REPOCOD_Unified)"
        )
        prerequisites = "설정에 기록한 데이터셋 두 revision과 저장소 두 commit을 작업 루트 안에 준비한다. `.venv/repocod-deps`에는 [채점 잠금 파일](../runs/background-repocod/test-dependencies.lock)의 패키지를 설치한다."
    md = f"""# {name} Background 실험

[보고서 색인](README.md) · [HiSparse 기준](02-vllm-baseline.md) · [LongBench v2 선행 실험](04-beam-longbench.md) · [검증기 통제 실험](05-countdown-verifier-beam.md)

동일 문항 {n}건을 beam **1·5·8**로 각각 디코딩하고 품질·KV 메모리와 top-K 공유를 같은 실행에서 측정했다. 입력은 {length_label}토큰이고, 최대 출력은 {setup['plan']['max_output_tokens']}토큰이며 EOS를 허용했다.

## 실험 1. 품질과 KV 메모리

{quality}

같은 문항을 짝지어 비교했다. {pair_text} 문항별 피크와 예약량의 중앙값을 표시했다. 디코딩이 출력 한도에 도달한 횟수는 {stops}이었다. 선택된 후보가 먼저 EOS를 낸 뒤에도 나머지 후보 탐색이 이어질 수 있다.

{memory}

각 문항에서 세 폭이 모두 도달한 마지막 decode 시점에도 비교했다. 이 시점의 중앙값은 {summary['1']['matched_step']:g}스텝이었다.

{matched}

![최종 품질과 GPU KV](../{root}/quality-memory.png)

## 실험 2. Top-K 공유와 동시 miss

{selection}

각 layer·KV head에서 담당 query head의 과거 페이지 선택을 먼저 합친다. 선택 중복 Rk의 분자는 k개 이상의 활성 beam이 선택한 각 고유 KV에서 첫 요청을 제외한 요청 수이며 분모는 전체 과거 KV 페이지 요청 수다. 입력 prefix는 원본 위치로, 완성된 생성 페이지는 해당 페이지까지의 토큰 조상으로 식별했다. 현재 tail은 선택률에서 제외했다. 문항별 모든 스텝·layer를 합산한 비율의 중앙값을 표에 표시했다. 원본 집계에 prefix만의 R2–Rk도 남겼다.

동시 miss 중복 H2D는 한 decode 스텝의 각 층에서 HiSparse compact gather가 복사한 바이트 중 같은 CPU 원본 KV 행을 두 번 이상 옮긴 부분이다. GPU에 동시에 상주하는 중복 KV와 함께 기록했다.

![페이지 선택과 실제 중복 전송](../{root}/selection-misses.png)

## 설정과 재현

- {setup_detail}
- {setup['gpu']} 1장, CUDA {setup['cuda']}, vLLM {setup['vllm']}, Qwen3-4B BF16. runtime은 Quest 16토큰 페이지, query head당 K=64, beam·층·KV head당 과거 최대 252 hot 페이지다. 하드웨어와 upstream·모델 revision은 실행 설정에 기록했다.

{prerequisites}

```bash
source configs/env.sh
bash src/run_background_benchmarks.sh {args.benchmark} prepare
bash src/run_background_benchmarks.sh {args.benchmark} smoke
bash src/run_background_benchmarks.sh {args.benchmark} full
bash src/run_background_benchmarks.sh {args.benchmark} score
.venv/bin/python src/summarize_background_benchmarks.py {args.benchmark}
```

- [설정](../configs/background-benchmarks.json) · [문항·입력 해시](../{root}/tasks.json) · [입력 토큰](../{root}/prompts.npz)
- [문항별 출력 및 layer별 원본 NPZ](../{root}/cases/) · [집계](../{root}/summary.json) · [실행 로그](../{root}/run.log)
"""
    (Path("reports") / report_name).write_text(md)
    lines = INDEX.read_text().splitlines()
    number = report_name[:2]
    hit = "→".join(quality_entry(r, "quality") for r in summary.values())
    listing = (f"| [{number}. {name} Background]({report_name}) | {n}건, beam 1·5·8 | "
               f"최종 정답 {hit}. Beam 5에서 R2 {summary['5']['overlap_pct']['all']['2']:.1f}%, "
               f"중복 hot {summary['5']['duplicate_at_peak']:.2f} GiB | "
               f"[집계](../{root}/summary.json) · [실행 폴더](../{root}/) |")
    existing = next((i for i, line in enumerate(lines) if line.startswith(f"| [{number}.")), None)
    if existing is not None:
        lines[existing] = listing
    else:
        previous = max(i for i, line in enumerate(lines) if line.startswith("| [0"))
        lines.insert(previous + 1, listing)
    INDEX.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
