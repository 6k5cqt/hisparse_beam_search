"""Validate A/B parity and summarize measured prefix residency and transfers."""
import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

RUN = Path("runs/shared-prefix-ab")
REPORT = Path("reports/08-shared-prefix-ab.md")
INDEX = Path("reports/README.md")
NAMES = {"bird": "BIRD-SQL", "repocod": "REPOCOD"}
GIB, MIB = 2**30, 2**20


def decode_signature(case):
    return [(candidate["token_ids"], candidate["ended_with_eos"]) for candidate in case["candidates"]]


def selected_signature(case):
    candidate = case["candidates"][case["evaluation"]["selected_candidate"]]
    return candidate["token_ids"], candidate["ended_with_eos"]


def data(case, variant, task):
    assert case["task"] == task
    cfg = case["config"]
    assert cfg["beam_width"] == cfg["n_best"] == 5
    assert cfg["shared_prefix"] == (variant == "b")
    assert cfg["audit_selection"]
    trace = case["trace"]
    pages = task["input_tokens"] // 16
    copies, pool_pages = (1, pages) if variant == "b" else (5, min(252, pages))
    expected_hot = 36 * (copies * 8 * pool_pages + 1) * 8192
    assert case["gpu_hot_reserved_bytes"] == expected_hot
    assert case["cpu_kv_bytes"] == task["input_tokens"] * 147456
    assert case["gpu_quest_index_bytes"] == case["cpu_kv_bytes"] // 16
    cumulative_h2d = 0
    for i, row in enumerate(trace, 1):
        assert row["step"] == i
        assert row["gpu_suffix_bytes"] == i * 5 * 147456
        assert row["gpu_kv_bytes"] == row["gpu_hot_occupied_bytes"] + row["gpu_suffix_bytes"]
        assert row["gpu_hot_occupied_bytes"] <= expected_hot
        assert 0 <= row["duplicate_host_to_gpu_bytes"] <= row["host_to_gpu_bytes"]
        assert 0 <= row["gpu_hot_duplicate_bytes"] <= row["gpu_hot_occupied_bytes"]
        assert len(row["selected_pages_sha256"]) == 64
        assert len(row["active_tokens"]) == len(row["active_parents"]) == 5
        if variant == "b":
            assert row["duplicate_host_to_gpu_bytes"] == row["gpu_hot_duplicate_bytes"] == 0
            cumulative_h2d += row["host_to_gpu_bytes"]
            assert cumulative_h2d == row["gpu_hot_occupied_bytes"]
    transfers = [row["host_to_gpu_bytes"] for row in trace]
    if trace and variant == "b":
        assert sum(transfers) == trace[-1]["gpu_hot_occupied_bytes"] <= case["cpu_kv_bytes"]
    suffix = max((row["gpu_suffix_bytes"] for row in trace), default=0)
    return {
        "hot_reserved": expected_hot,
        "kv_allocated": expected_hot + suffix,
        "kv_occupied": max((row["gpu_kv_bytes"] for row in trace), default=0),
        "kv_duplicate_hot": max((row["gpu_hot_duplicate_bytes"] for row in trace), default=0),
        "quest_index": case["gpu_quest_index_bytes"],
        "resolver": case["gpu_resolver_metadata_bytes"],
        "cpu_kv": case["cpu_kv_bytes"],
        "h2d_bytes": sum(transfers),
        "cold_h2d_bytes": transfers[0] if transfers else 0,
        "steady_h2d_bytes": sum(transfers[1:]),
        "steady_h2d_bytes_per_step": sum(transfers[1:]) / max(1, len(transfers) - 1),
        "duplicate_h2d_bytes": sum(row["duplicate_host_to_gpu_bytes"] for row in trace),
        "decode_steps": len(trace),
    }


def summary(pairs):
    keys = pairs[0]["a"]
    memory = {field: {variant: median(pair[variant][field] for pair in pairs) for variant in ("a", "b")}
              for field in keys}
    for r in memory.values():
        r["reduction_pct"] = (100 * (1 - r["b"] / r["a"])) if r["a"] else None
    totals = {variant: sum(row[variant]["h2d_bytes"] for row in pairs) for variant in ("a", "b")}
    score_errors = [p["max_candidate_score_error"] for p in pairs
                    if p["max_candidate_score_error"] is not None]
    return {
        "documents": len(pairs),
        "same_winner": sum(p["same_winner"] for p in pairs),
        "same_candidates": sum(p["same_candidates"] for p in pairs),
        "same_selected": sum(p["same_selected"] for p in pairs),
        "same_trace": sum(p["first_decode_difference"] is None for p in pairs),
        "baseline_matches_background": sum(p.get("baseline_matches_background", False) for p in pairs),
        "background_comparisons": sum("baseline_matches_background" in p for p in pairs),
        "same_correctness": sum(p["correct_a"] == p["correct_b"] for p in pairs),
        "correct_a": sum(p["correct_a"] for p in pairs),
        "correct_b": sum(p["correct_b"] for p in pairs),
        "max_candidate_score_error": max(score_errors, default=None),
        "median_per_document": memory,
        "total_h2d_bytes": {**totals, "reduction_pct": 100 * (1 - totals["b"] / totals["a"])},
    }


def table(head, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in (head, ["---"] * len(head), *rows))


def graph(cases):
    names = [NAMES[key] for key in cases]
    axis_x = range(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    for variant, offset, title, color in [("a", -.18, "A · private", "#274760"),
                                          ("b", .18, "B · shared", "#b6482b")]:
        pos = [x + offset for x in axis_x]
        for axis, field, label in [
            (axes[0], "kv_occupied", "Peak occupied GPU KV (GiB)"),
            (axes[1], "h2d_bytes", "H2D transfer per document (GiB)")
        ]:
            bars = axis.bar(pos, [s["median_per_document"][field][variant] / GIB
                                  for s in cases.values()], width=.36, label=title, color=color)
            axis.bar_label(bars, fmt="%.2f", padding=3)
            axis.set(xticks=list(axis_x), xticklabels=names, ylabel=label)
            axis.margins(y=.2)
            axis.grid(axis="y", alpha=.2)
    axes[0].legend()
    fig.savefig(RUN / "shared-prefix-ab.png", dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    setup = json.loads((RUN / "cases/setup.json").read_text())
    groups = {}
    complete = True
    for name in setup["plan"]["benchmarks"]:
        tasks = json.loads(Path(f"runs/background-{name}/tasks.json").read_text())
        pairs = []
        for i, task in enumerate(tasks):
            root = RUN / "cases" / name
            pp = [root / f"{i:02d}-{tag}.json" for tag in ("a", "b", "a-vs-b")]
            if not all(p.exists() for p in pp):
                complete = False
                continue
            a, b, audit = (json.loads(p.read_text()) for p in pp)
            metrics = {"id": task["id"], **audit}
            metrics.update(a=data(a, "a", task), b=data(b, "b", task))
            x, y = decode_signature(a), decode_signature(b)
            assert audit["same_winner"] == (x[0] == y[0])
            assert audit["same_candidates"] == (x == y)
            fields = ("selected_pages_sha256", "active_tokens", "active_parents")
            same_trace = len(a["trace"]) == len(b["trace"]) and all(
                all(left[key] == right[key] for key in fields)
                for left, right in zip(a["trace"], b["trace"])
            )
            assert (audit["first_decode_difference"] is None) == same_trace
            assert a["cpu_kv_bytes"] == b["cpu_kv_bytes"]
            assert a["gpu_quest_index_bytes"] == b["gpu_quest_index_bytes"]
            if audit["first_decode_difference"] is None and a["trace"]:
                first_a, first_b = a["trace"][0], b["trace"][0]
                assert first_b["host_to_gpu_bytes"] == (
                    first_a["host_to_gpu_bytes"] - first_a["duplicate_host_to_gpu_bytes"]
                )
            old_path = Path(f"runs/background-{name}/cases/{i:02d}-w5.json")
            if old_path.exists():
                old = json.loads(old_path.read_text())
                metrics["baseline_matches_background"] = decode_signature(old) == x
            cases = (a, b)
            if not all("evaluation" in case for case in cases):
                complete = False
                continue
            metrics.update(same_selected=selected_signature(a) == selected_signature(b),
                           correct_a=a["evaluation"]["correct"], correct_b=b["evaluation"]["correct"])
            pairs.append(metrics)
        print(f"{name}: {len(pairs)}/{len(tasks)} graded A/B pairs")
        if pairs:
            groups[name] = pairs
    if not complete and not args.partial:
        raise RuntimeError("Some A/B pairs are still missing or ungraded")
    summaries = {key: summary(pairs) for key, pairs in groups.items()}
    path = RUN / ("summary.json" if complete else "summary-partial.json")
    path.write_text(json.dumps({"benchmarks": summaries, "pairs": groups}, indent=2) + "\n")
    if not complete:
        return

    for name in summaries:
        expected = list((RUN / "smoke" / name).glob("00-a-vs-*.json"))
        assert len(expected) == setup["plan"]["smoke_baseline_repeats"]
        values = [json.loads(p.read_text()) for p in expected]
        assert all(v["same_winner"] and v["same_candidates"] and v["max_candidate_score_error"] == 0
                   and v["same_prefill_logits"] and v["first_decode_difference"] is None for v in values)
    graph(summaries)

    parity = table(["벤치마크", "모델 1위 토큰·EOS", "전체 후보 순서·토큰·EOS",
                    "채점에 제출한 출력", "선택 페이지·활성 경로", "최종 정답 A → B"], [
        [NAMES[k], *(f"{s[field]}/{s['documents']}" for field in
                     ("same_winner", "same_candidates", "same_selected", "same_trace")),
         f"{s['correct_a']} → {s['correct_b']} / {s['documents']}"] for k, s in summaries.items()
    ])
    visibility = {
        "hot_reserved": ("Hot buffer 예약", GIB, "GiB"),
        "kv_allocated": ("GPU KV 할당 피크", GIB, "GiB"),
        "kv_occupied": ("GPU KV 유효 점유 피크", GIB, "GiB"),
        "h2d_bytes": ("CPU→GPU 전송 합계/문항", GIB, "GiB"),
        "cold_h2d_bytes": ("첫 스텝 CPU→GPU 전송", MIB, "MiB"),
        "steady_h2d_bytes_per_step": ("첫 스텝 이후 평균 CPU→GPU 전송", MIB, "MiB/스텝"),
    }
    efficiency = table(["벤치마크", "지표", "A", "B", "감소율"], [
        [NAMES[name], title, f"{row['a']/divisor:.3f} {unit}", f"{row['b']/divisor:.3f} {unit}",
         f"{row['reduction_pct']:.1f}%" if row["reduction_pct"] is not None else "—"]
        for name, s in summaries.items()
        for field, (title, divisor, unit) in visibility.items()
        for row in (s["median_per_document"][field],)
    ])
    weighted = table(["벤치마크", "A 전체 전송 (GiB)", "B 전체 전송 (GiB)", "감소율"], [
        [NAMES[name], f"{r['a']/GIB:.3f}", f"{r['b']/GIB:.3f}", f"{r['reduction_pct']:.1f}%"]
        for name, s in summaries.items() for r in (s["total_h2d_bytes"],)
    ])
    errors = ", ".join(f"{NAMES[name]} {s['max_candidate_score_error']}" for name, s in summaries.items())
    s = f"""# Shared prefix hot buffer A/B

[보고서 색인](README.md) · [vLLM 기준선](02-vllm-baseline.md) · [BIRD-SQL Background](06-background-bird.md) · [REPOCOD Background](07-background-repocod.md)

Qwen3-4B BF16, beam 5, Quest K=64를 고정하고 BIRD-SQL 18문항과 REPOCOD 12문항에서 이전 Background 실험의 정확히 같은 입력 토큰으로 A와 B를 다시 실행했다.

- **A**는 기존 beam·레이어·KV head별 252페이지 GPU hot buffer를 사용한다.
- **B**는 요청·레이어·KV head별로 입력 prefix 페이지당 한 슬롯의 공용 용량을 예약한다. 각 스텝의 beam별 Quest 선택을 KV head별로 합친 뒤 기존 HiSparseRuntime이 미스 행을 한 번씩 올린다. 최초 접근 시에만 복사하며 8K 입력이면 최대 512페이지까지 한 벌을 유지한다. 모든 beam이 고른 경우와 일부 beam만 고른 경우에 모두 재사용한다. 생성 suffix와 현재 tail은 기존처럼 beam별이다. 16토큰 정렬 입력과 최대 512 prefix 페이지를 지원한다.

## 출력과 KV 선택

{parity}

스모크는 벤치마크별 첫 문항을 최대 32스텝으로 실행했다. A 세 번과 B 한 번에서 prefill logits, 레이어별 decode attention 출력, decode logits의 바이트 해시까지 일치했다. 본실험은 기존 출력 상한과 EOS 조건으로 문항당 A/B를 한 번씩 실행하고 순서를 번갈아 적용했다. 모든 스텝에서 query head별 선택 페이지와 tail, 활성 토큰과 부모 인덱스를 비교했다. 최종 후보 누적 log-prob 최대 절대 오차는 {errors}였다.

## GPU KV와 CPU→GPU

{efficiency}

문항별 수치를 구한 뒤 중앙값을 비교했다. GPU KV 할당 피크는 hot 예약과 최대 suffix KV를 합한 값이고, 유효 점유 피크는 유효한 hot 행과 suffix KV가 동시에 점유한 합계의 최대값이다. 인덱스·resolver 메타데이터와 모델 가중치, 임시 연산 텐서는 이 KV 바이트에서 분리했다. A/B의 pinned CPU KV 원본 크기와 Quest 인덱스 크기는 같았다.

전체 입력의 전송량 합계도 별도로 비교했다.

{weighted}

CPU→GPU 수치는 HiSparse compact gather가 요청한 유효 K/V 행만 센다. B의 전체 prefix 용량에서는 row eviction이 없었고 각 prefix 행을 최대 한 번 가져왔다. 관측된 전송 절감에는 동일 스텝의 중복 복사 제거와 이후 스텝에서의 재복사 감소가 함께 들어 있다. 이번 비교는 약 8K 입력에서의 메모리·전송 결과다. 지연과 더 긴 입력에 필요한 공용 용량은 이 실험에서 측정하지 않았다.

![GPU KV 피크와 전송량](../runs/shared-prefix-ab/shared-prefix-ab.png)

## 설정 및 재현

- {setup['gpu']} 1장, vLLM {setup['vllm']}, CUDA {setup['cuda']}. 모델 revision은 `{setup['model']['revision']}`, vLLM upstream은 `{setup['vllm_commit']}`이다.
- [BIRD-SQL](06-background-bird.md)과 [REPOCOD](07-background-repocod.md)의 `prepare` 단계에서 만든 문항·입력 토큰을 사용한다. 출력 상한은 BIRD 192토큰, REPOCOD 256토큰이다. 후보 선택과 채점은 해당 Background 보고서와 같은 SQLite 실행 투표 및 공식 테스트를 적용했다.

```bash
source configs/env.sh
bash src/run_shared_prefix_ab.sh smoke
bash src/run_shared_prefix_ab.sh full
bash src/run_shared_prefix_ab.sh score
.venv/bin/python src/summarize_shared_prefix_ab.py
```

- [설정](../configs/shared-prefix-ab.json) · [실행 환경](../runs/shared-prefix-ab/cases/setup.json) · [패키지 버전](../runs/shared-prefix-ab/cases/packages.lock)
- [스모크 결과](../runs/shared-prefix-ab/smoke/) · [A/B 원본](../runs/shared-prefix-ab/cases/) · [문항별 집계](../runs/shared-prefix-ab/summary.json) · [실행 로그](../runs/shared-prefix-ab/run.log)
"""
    REPORT.write_text(s)
    parts = []
    for name, r in summaries.items():
        decrease = r["median_per_document"]["kv_occupied"]["reduction_pct"]
        h2d = r["total_h2d_bytes"]["reduction_pct"]
        parts.append(f"{NAMES[name]} 출력 {r['same_selected']}/{r['documents']} 일치, KV 피크 −{decrease:.1f}%, 총 H2D −{h2d:.1f}%")
    row = f"| [08. Shared prefix hot buffer A/B]({REPORT.name}) | BIRD-SQL 18건, REPOCOD 12건, beam 5 | {' · '.join(parts)} | [집계](../runs/shared-prefix-ab/summary.json) · [실행 폴더](../runs/shared-prefix-ab/) |"
    index = INDEX.read_text().splitlines()
    i = next((i for i, line in enumerate(index) if line.startswith("| [08.")), None)
    if i is None:
        previous = next(i for i, line in enumerate(index) if line.startswith("| [07."))
        index.insert(previous + 1, row)
    else:
        index[i] = row
    INDEX.write_text("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
