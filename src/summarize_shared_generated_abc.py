"""Audit A/B/C parity and quantify generated-prefix sharing."""
import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

from summarize_shared_prefix_ab import NAMES, decode_signature, selected_signature, table

RUN = Path("runs/shared-generated-abc")
REPORT = Path("reports/09-shared-generated-abc.md")
INDEX = Path("reports/README.md")
MIB, GIB = 2**20, 2**30
KV_TOKEN_BYTES = 147456
VARIANTS = ("a", "b", "c")


def validate(cases, a_c, b_c):
    a, b, c = cases
    assert a["task"] == b["task"] == c["task"]
    assert all(row["config"]["beam_width"] == 5 for row in cases)
    assert c["config"]["share_generated"] and c["config"]["shared_prefix"]
    assert a["cpu_kv_bytes"] == b["cpu_kv_bytes"] == c["cpu_kv_bytes"]
    assert a["gpu_quest_index_bytes"] == b["gpu_quest_index_bytes"] == c["gpu_quest_index_bytes"]
    assert b["gpu_hot_reserved_bytes"] == c["gpu_hot_reserved_bytes"]
    fields = ("active_tokens", "active_parents", "selected_pages_sha256")
    shared = True
    for case, audit in ((a, a_c), (b, b_c)):
        before = case["trace"]
        after = c["trace"]
        same = len(before) == len(after) and all(
            all(x[key] == y[key] for key in fields) for x, y in zip(before, after)
        )
        assert (audit["first_decode_difference"] is None) == same
        shared = shared and same
    candidates = [decode_signature(case) for case in cases]
    for signature, audit in zip(candidates, (a_c, b_c)):
        assert audit["same_winner"] == (candidates[2][0] == signature[0])
        assert audit["same_candidates"] == (candidates[2] == signature)
    paths = [()]
    previous_pages = 0
    for step, row in enumerate(c["trace"], 1):
        paths = [paths[parent] + (token,) for parent, token in
                 zip(row["active_parents"], row["active_tokens"], strict=True)]
        assert all(len(path) == step for path in paths)
        lcp = next((i for i, siblings in enumerate(zip(*paths)) if len(set(siblings)) > 1), step)
        pages = min(lcp, step - 1) // 16
        count = pages * 16
        assert row["step"] == step
        assert row["shared_generated_pages"] == pages
        assert row["promoted_generated_pages"] == pages - previous_pages >= 0
        assert row["gpu_shared_suffix_bytes"] == count * KV_TOKEN_BYTES
        assert row["gpu_suffix_bytes"] == (step * 5 - count * 4) * KV_TOKEN_BYTES
        assert row["gpu_kv_bytes"] == row["gpu_suffix_bytes"] + row["gpu_hot_occupied_bytes"]
        assert row["logical_kv_bytes"] == 5 * (c["cpu_kv_bytes"] + step * KV_TOKEN_BYTES)
        previous_pages = pages
    same_h2d = [r["host_to_gpu_bytes"] for r in b["trace"]] == [r["host_to_gpu_bytes"] for r in c["trace"]]
    if shared:
        assert same_h2d
        for left, right in zip(b["trace"], c["trace"], strict=True):
            assert left["gpu_hot_occupied_bytes"] == right["gpu_hot_occupied_bytes"]
            assert left["gpu_suffix_bytes"] - right["gpu_suffix_bytes"] == 4 * right["gpu_shared_suffix_bytes"]
    return {
        "same_winner": all(x[0] == candidates[0][0] for x in candidates[1:]),
        "same_candidates": all(x == candidates[0] for x in candidates[1:]),
        "same_trace": shared,
        "same_b_c_h2d_per_step": same_h2d,
        "shared_pages": previous_pages,
    }


def measure(case):
    trace = case["trace"]

    def peak(key):
        return max((row[key] for row in trace), default=0)

    return {
        "hot_reserved": case["gpu_hot_reserved_bytes"],
        "kv_alloc_peak": case["gpu_hot_reserved_bytes"] + peak("gpu_suffix_bytes"),
        "kv_occupied_peak": peak("gpu_kv_bytes"),
        "suffix_alloc_peak": peak("gpu_suffix_bytes"),
        "suffix_at_end": trace[-1]["gpu_suffix_bytes"] if trace else 0,
        "h2d_bytes": sum(row["host_to_gpu_bytes"] for row in trace),
        "decode_steps": len(trace),
        "allocated_cuda_peak": case["cuda_peak_allocated_bytes"] - case["cuda_idle_allocated_bytes"],
    }


def aggregate(case_rows):
    result = {}
    n = len(case_rows)
    for field in ("same_winner", "same_candidates", "same_trace", "same_selected", "same_b_c_h2d_per_step"):
        result[field] = sum(row[field] for row in case_rows)
    result["documents"] = n
    result["documents_with_shared_page"] = sum(row["shared_pages"] > 0 for row in case_rows)
    result["median_shared_pages"] = median(row["shared_pages"] for row in case_rows)
    result["max_shared_pages"] = max(row["shared_pages"] for row in case_rows)
    result["median_max_suffix_bytes_saved"] = median(row["shared_pages"] * 4 * 16 * KV_TOKEN_BYTES for row in case_rows)
    result["max_suffix_bytes_saved"] = result["max_shared_pages"] * 4 * 16 * KV_TOKEN_BYTES
    errors = [row["max_score_error"] for row in case_rows if row["max_score_error"] is not None]
    result["max_score_error"] = max(errors, default=None)
    result["medians"] = {tag: {key: median(p[tag][key] for p in case_rows) for key in case_rows[0][tag]}
                         for tag in VARIANTS}
    result["total_h2d_bytes"] = {tag: sum(p[tag]["h2d_bytes"] for p in case_rows) for tag in VARIANTS}
    result["correct"] = {tag: sum(p[f"correct_{tag}"] for p in case_rows) for tag in VARIANTS}
    result["median_paired_b_c_kv_alloc_saved"] = median(
        p["b"]["kv_alloc_peak"] - p["c"]["kv_alloc_peak"] for p in case_rows
    )
    result["median_paired_b_c_kv_occupied_saved"] = median(
        p["b"]["kv_occupied_peak"] - p["c"]["kv_occupied_peak"] for p in case_rows
    )
    return result


def graph(groups):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    names = [NAMES[key] for key in groups]
    for i, (tag, color) in enumerate(zip(VARIANTS, ("#274760", "#b6482b", "#674e8d"))):
        x = [j + (i - 1) * .23 for j in range(len(names))]
        for axis, metric, label, scale in [
            (axes[0], "suffix_alloc_peak", "Peak generated KV (MiB)", MIB),
            (axes[1], "h2d_bytes", "H2D transfer per document (GiB)", GIB),
        ]:
            values = [a["medians"][tag][metric] / scale for a in groups.values()]
            bars = axis.bar(x, values, width=.23, color=color, label=tag.upper())
            axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
            axis.set(xticks=range(len(names)), xticklabels=names, ylabel=label)
            axis.margins(y=.15)
            axis.grid(axis="y", alpha=.2)
    axes[0].legend()
    fig.savefig(RUN / "shared-generated-abc.png", dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    setup = json.loads((RUN / "cases/setup.json").read_text())
    plan = setup["plan"]
    reference = Path(plan["reference_run"])
    old_setup = json.loads((reference / "setup.json").read_text())
    for key in ("model", "vllm_commit", "vllm", "torch", "cuda", "gpu", "eos_token_ids"):
        assert setup[key] == old_setup[key], key
    records = {}
    complete = True
    for name in plan["benchmarks"]:
        tasks = json.loads(Path(f"runs/background-{name}/tasks.json").read_text())
        observed = []
        for i, task in enumerate(tasks):
            folder = RUN / "cases" / name
            p = folder / f"{i:02d}-c.json"
            a_c = folder / f"{i:02d}-a-vs-c.json"
            b_c = folder / f"{i:02d}-b-vs-c.json"
            if not (p.exists() and a_c.exists() and b_c.exists()):
                complete = False
                continue
            cases = [json.loads((reference / name / f"{i:02d}-{v}.json").read_text()) for v in ("a", "b")]
            cases.append(json.loads(p.read_text()))
            assert cases[2]["task"] == task
            audit_a = json.loads(a_c.read_text())
            audit_b = json.loads(b_c.read_text())
            row = validate(cases, audit_a, audit_b)
            errors = [comparison["max_candidate_score_error"] for comparison in (audit_a, audit_b)]
            row["max_score_error"] = max(errors) if all(err is not None for err in errors) else None
            if not all("evaluation" in case for case in cases):
                complete = False
                continue
            selected = [selected_signature(case) for case in cases]
            row["same_selected"] = selected[0] == selected[1] == selected[2]
            row["id"] = task["id"]
            for v, case in zip(VARIANTS, cases, strict=True):
                row[v] = measure(case)
                row[f"correct_{v}"] = case["evaluation"]["correct"]
            observed.append(row)
        print(f"{name}: {len(observed)}/{len(tasks)} graded A/B/C triples")
        if observed:
            records[name] = observed
    if not complete and not args.partial:
        raise RuntimeError("Some A/B/C triples are still missing or ungraded")
    result = {name: aggregate(rows) for name, rows in records.items()}
    output = RUN / ("summary.json" if complete else "summary-partial.json")
    output.write_text(json.dumps({"benchmarks": result, "cases": records}, indent=2) + "\n")
    if not complete:
        return

    smoke_details = []
    smoke_parity = {}
    for name, cfg in plan["smoke_cases"].items():
        index = cfg["index"]
        folder = RUN / "smoke" / name
        c = json.loads((folder / f"{index:02d}-c.json").read_text())
        comparisons = {}
        for label in ("a-vs-b", "a-vs-c", "b-vs-c"):
            result_check = json.loads((folder / f"{index:02d}-{label}.json").read_text())
            assert result_check["same_prefill_logits"] and result_check["first_decode_difference"] is None
            assert result_check["same_candidates"] and result_check["max_candidate_score_error"] == 0
            comparisons[label] = result_check
        pages = max(row["shared_generated_pages"] for row in c["trace"])
        assert pages >= cfg["min_promoted_pages"]
        smoke_details.append(f"{NAMES[name]} {len(c['trace'])}스텝에서 {pages}페이지")
        smoke_parity[name] = {"index": index, "steps": len(c["trace"]), "shared_pages": pages,
                              "comparisons": comparisons}
    (RUN / "smoke-parity.json").write_text(json.dumps(smoke_parity, indent=2) + "\n")
    graph(result)
    parity = table(["벤치마크", "최종 후보·EOS", "채점 출력", "선택 페이지·활성 경로",
                    "정답 수 A / B / C", "B/C 스텝별 H2D 일치"], [
        [NAMES[key], *(f"{d[field]}/{d['documents']}" for field in
                       ("same_candidates", "same_selected", "same_trace")),
         " / ".join(str(d["correct"][tag]) for tag in VARIANTS) + f" (총 {d['documents']}건)",
         f"{d['same_b_c_h2d_per_step']}/{d['documents']}"]
        for key, d in result.items()
    ])
    mem = table(["벤치마크", "지표", "A", "B", "C"], [
        [NAMES[key], title, *(f"{d['medians'][v][metric]/scale:.3f} {unit}" for v in VARIANTS)]
        for key, d in result.items()
        for metric, title, scale, unit in [
            ("kv_alloc_peak", "GPU KV 할당 피크", GIB, "GiB"),
            ("kv_occupied_peak", "GPU KV 유효 점유 피크", GIB, "GiB"),
            ("suffix_alloc_peak", "생성 KV 할당 피크", MIB, "MiB"),
            ("allocated_cuda_peak", "전체 CUDA 텐서 할당 피크 증가", GIB, "GiB"),
        ]
    ])
    extras = table(["벤치마크", "공유가 생긴 문항", "문항당 공유 페이지 중앙값 / 최대",
                    "같은 스텝의 최대 절감 중앙값 / 최대", "문항별 할당 피크 감소 중앙값"], [
        [NAMES[key], f"{d['documents_with_shared_page']}/{d['documents']}",
         f"{d['median_shared_pages']:g} / {d['max_shared_pages']}",
         f"{d['median_max_suffix_bytes_saved']/MIB:g} / {d['max_suffix_bytes_saved']/MIB:g} MiB",
         f"{d['median_paired_b_c_kv_alloc_saved']/MIB:.2f} MiB"]
        for key, d in result.items()
    ])
    h2d = table(["벤치마크", "A 전체", "B 전체", "C 전체", "A→C 감소율"], [
        [NAMES[key], *(f"{d['total_h2d_bytes'][v]/GIB:.3f} GiB" for v in VARIANTS),
         f"{100*(1-d['total_h2d_bytes']['c']/d['total_h2d_bytes']['a']):.1f}%"]
        for key, d in result.items()
    ])
    report = f"""# 생성 KV 페이지 공유 A/B/C

[보고서 색인](README.md) · [입력 prefix A/B](08-shared-prefix-ab.md) · [BIRD-SQL](06-background-bird.md) · [REPOCOD](07-background-repocod.md)

Qwen3-4B BF16·Quest·HiSparse에서 beam 5를 고정했다. 약 8K 입력의 기존 BIRD-SQL 18문항과 REPOCOD 12문항에 대해 C를 실행하고, [실험 08](08-shared-prefix-ab.md)의 동일 입력 A/B 원본을 대조했다. 각 벤치마크에서 실제 페이지가 공유되는 한 문항은 A/B/C를 새로 실행해 수치 정확성도 확인했다.

- **A**는 beam별 입력 prefix GPU hot buffer와 생성 KV를 사용한다.
- **B**는 입력 prefix hot buffer를 요청·레이어·KV head별로 한 벌 보관한다.
- **C**는 B 위에 생성 KV 공유를 추가한다. 각 스텝의 가지치기 이후 모든 활성 beam에 공통으로 남은 경로를 확인한다. 공통 경로의 완성 페이지는 살아남은 부모에서 복사해 GPU에 한 벌만 유지한다. Quest가 이 페이지를 선택하면 공용 위치에서 읽는다. 현재 tail과 아직 공유할 수 없는 경로는 beam별 저장을 유지한다.

## 출력 검증

{parity}

비트 단위 스모크는 {', '.join(smoke_details)}를 실제로 공유했다. 세 경로의 prefill logits, 스텝별 attention 출력과 logits 해시, 선택 페이지와 후보 점수가 일치했다. 전체 실행에서도 후보 누적 log-prob 최대 절대 오차는 {max(d['max_score_error'] for d in result.values()):g}이었다. 활성 경로를 원본 토큰·부모 인덱스에서 다시 만들고, 그 공통 경로의 완성 페이지 수와 실제 저장 바이트가 일치하는지 별도로 검증했다.

## GPU KV 메모리

{mem}

문항별 최대치의 중앙값이다. GPU KV 할당 피크는 input hot buffer 예약과 생성 KV 최대치를 합산한다. 유효 점유 피크는 유효 prefix 행과 생성 KV가 같은 시점에 차지한 바이트의 최대값이다. 가중치, 인덱스·메타데이터, 페이지 승격 중의 임시 복사와 attention 작업 공간은 KV 지표에서 분리했다. 전체 CUDA 텐서 할당 피크 증가는 prefill부터 decode까지 PyTorch의 최대 할당량에서 실행 전 할당량을 뺀 값이다.

{extras}

beam 5에서는 생성 페이지 하나를 공유할 때 BF16 KV가 **9 MiB** 줄어든다. 승격이 늦게 발생하면 같은 시점의 절감량과 실행 전체의 피크 감소량이 달라진다. 구성별 피크 중앙값은 A/B/C의 메모리 분포를, 문항별 피크 감소 중앙값은 같은 입력에서 얻는 전형적인 절감량을 보여준다.

## CPU→GPU 전송량

{h2d}

B와 C는 입력 prefix에 같은 HiSparse residency 경로를 사용하며, 생성 KV는 양쪽 모두 GPU에 유지된다. 따라서 이 실험에서 C의 생성 페이지 공유는 GPU KV를 절약했고 B/C의 CPU→GPU 전송은 스텝별로 동일했다.

![생성 KV 피크와 CPU→GPU 전송](../runs/shared-generated-abc/shared-generated-abc.png)

## 설정과 재현

- {setup['gpu']} 1장, CUDA {setup['cuda']}, vLLM {setup['vllm']}, 모델 revision `{setup['model']['revision']}`, upstream commit `{setup['vllm_commit']}`. 출력 상한은 BIRD-SQL 192토큰, REPOCOD 256토큰이다.
- BIRD-SQL과 REPOCOD의 기존 준비 입력 및 A/B 원본이 필요하다. [실험 08 재현 절차](08-shared-prefix-ab.md#설정-및-재현)

```bash
source configs/env.sh
bash src/run_shared_prefix_ab.sh smoke --generated
bash src/run_shared_prefix_ab.sh full --generated
bash src/run_shared_prefix_ab.sh score --generated
.venv/bin/python src/summarize_shared_generated_abc.py
```

- [실험 설정](../configs/shared-generated-abc.json) · [모델·GPU 기록](../runs/shared-generated-abc/cases/setup.json) · [패키지 기록](../runs/shared-generated-abc/cases/packages.lock)
- [스모크 집계](../runs/shared-generated-abc/smoke-parity.json) · [문항별 비교](../runs/shared-generated-abc/summary.json)
- 재현 시 스모크 원본, 문항별 실행 기록, 실행 로그는 `runs/shared-generated-abc/` 아래에 생성된다.
"""
    REPORT.write_text(report)
    values = " · ".join(
        f"{NAMES[key]} 출력 {d['same_selected']}/{d['documents']} 일치, B→C 생성 KV 피크 "
        f"{d['medians']['b']['suffix_alloc_peak']/MIB:.1f}→{d['medians']['c']['suffix_alloc_peak']/MIB:.1f} MiB"
        for key, d in result.items()
    )
    row = (f"| [09. 생성 KV 페이지 공유 A/B/C]({REPORT.name}) | BIRD-SQL 18건, REPOCOD 12건, beam 5 | "
           f"{values}. B/C H2D 전 스텝 일치 | [집계](../runs/shared-generated-abc/summary.json) · "
           "[실행 폴더](../runs/shared-generated-abc/) |")
    index = INDEX.read_text().splitlines()
    i = next((i for i, line in enumerate(index) if line.startswith("| [09.")), None)
    if i is None:
        latest = next(i for i, line in enumerate(index) if line.startswith("| [08."))
        index.insert(latest + 1, row)
    else:
        index[i] = row
    INDEX.write_text("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
