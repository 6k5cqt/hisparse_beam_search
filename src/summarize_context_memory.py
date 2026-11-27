"""Validate the context sweep and write the report, summary, and figure."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt

RUN = Path("runs/context-memory")
CASES = RUN / "cases"
REPORT = Path("reports/03-context-kv-memory.md")
INDEX = Path("reports/README.md")
MIB = 2**20
K = 1024
COLORS = {1: "#236B8E", 5: "#BA4829", 8: "#674E8D"}


def per_document(case, length, width, steps, doc):
    assert case["document"] == doc
    assert (case["config"]["prefix_tokens"], case["config"]["beam_width"]) == (length, width)
    trace = case["trace"]
    assert [row["step"] for row in trace] == list(range(1, steps + 1))
    bytes_per_token = 36 * 8 * 128 * 2 * 2
    assert case["cpu_kv_bytes"] == bytes_per_token * length
    assert case["gpu_quest_index_bytes"] == case["cpu_kv_bytes"] // 16
    assert case["gpu_hot_reserved_bytes"] == 36 * (width * 8 * 252 + 1) * 16 * 512
    assert case["vllm_scheduler_events"] == {"preemptions": 0, "recomputations": 0}
    assert trace[0]["gpu_hot_occupied_bytes"] == trace[0]["host_to_gpu_bytes"]
    previous_hot = 0
    for row in trace:
        suffix = width * row["step"] * bytes_per_token
        hot = row["gpu_hot_occupied_bytes"]
        assert row["gpu_suffix_bytes"] == suffix
        assert row["logical_kv_bytes"] == case["cpu_kv_bytes"] * width + suffix
        assert row["gpu_kv_bytes"] == hot + suffix
        assert previous_hot <= hot <= case["gpu_hot_reserved_bytes"]
        previous_hot = hot
        assert 0 <= row["duplicate_host_to_gpu_bytes"] <= row["host_to_gpu_bytes"] <= hot
        assert width > 1 or row["duplicate_host_to_gpu_bytes"] == 0

    steady = trace[1:]
    metrics = {
        "logical_kv": trace[-1]["logical_kv_bytes"],
        "cpu_kv": case["cpu_kv_bytes"],
        "cpu_reserved": case["cpu_kv_reserved_bytes"],
        "gpu_kv": max(row["gpu_kv_bytes"] for row in trace),
        "gpu_hot_occupied": max(row["gpu_hot_occupied_bytes"] for row in trace),
        "gpu_hot_reserved": case["gpu_hot_reserved_bytes"],
        "gpu_suffix": trace[-1]["gpu_suffix_bytes"],
        "gpu_quest_index": case["gpu_quest_index_bytes"],
        "gpu_resolver_metadata": case["gpu_resolver_metadata_bytes"],
        "h2d_cold": trace[0]["host_to_gpu_bytes"],
        "h2d": mean(row["host_to_gpu_bytes"] for row in steady),
        "h2d_duplicate": mean(row["duplicate_host_to_gpu_bytes"] for row in steady),
        "h2d_all": mean(row["host_to_gpu_bytes"] for row in trace),
        "h2d_duplicate_all": mean(row["duplicate_host_to_gpu_bytes"] for row in trace),
    }
    return {key: value / MIB for key, value in metrics.items()}


def summarize(rows):
    return {key: {"median": median(row[key] for row in rows),
                  "min": min(row[key] for row in rows),
                  "max": max(row[key] for row in rows)} for key in rows[0]}


def values(entries, key):
    return [entry["mib"][key]["median"] for entry in entries]


def slopes(entries):
    keys = ("logical_kv", "cpu_kv", "gpu_kv", "gpu_hot_reserved", "gpu_quest_index",
            "gpu_resolver_metadata", "h2d", "h2d_duplicate")
    intervals = [(entries[0], entries[-1]), *zip(entries, entries[1:])]
    result = []
    for low, high in intervals:
        delta = (high["tokens"] - low["tokens"]) / K
        result.append({"from_tokens": low["tokens"], "to_tokens": high["tokens"],
                       "mib_per_1k": {key: (values([high], key)[0] - values([low], key)[0]) / delta
                                      for key in keys}})
    return result


def plot(grouped):
    fig, panels = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
    plots = [
        (panels[0, 0], "logical_kv", "cpu_kv", "Logical KV and pinned CPU KV", "Logical", "CPU KV", "MiB"),
        (panels[0, 1], "gpu_kv", "gpu_hot_reserved", "GPU KV and hot buffer reservation", "Peak occupied KV", "Hot reserved", "MiB"),
        (panels[1, 0], "gpu_quest_index", "gpu_resolver_metadata", "Persistent GPU index and resolver state", "Quest bounds", "Resolver", "MiB"),
        (panels[1, 1], "h2d", "h2d_duplicate", "CPU-to-GPU KV copies, steps 2–128", "All copied rows", "Duplicate rows", "MiB per step"),
    ]
    for axis, main, extra, title, first, second, ylabel in plots:
        for width, entries in grouped.items():
            if not entries:
                continue
            x = [entry["tokens"] // K for entry in entries]
            color = COLORS[width]
            axis.plot(x, values(entries, main), marker="o", color=color, label=f"{first}, beam {width}")
            axis.plot(x, values(entries, extra), marker=".", linestyle="--", color=color,
                      label=f"{second}, beam {width}")
        axis.set(title=title, xlabel="Input tokens (×1,024)", ylabel=ylabel, xticks=[4, 8, 16, 32])
        axis.grid(alpha=.2)
        axis.legend(loc="upper center", bbox_to_anchor=(.5, -.16), fontsize=7, ncols=2)
    fig.savefig(RUN / "context-kv-memory.png", dpi=170)


def metric_row(entry, keys):
    return [f"{entry['tokens'] // K}K", entry["width"], *(f"{x:,.2f}" for x in (
        entry["mib"][key]["median"] for key in keys
    ))]


def table(headings, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in (headings, ["---"] * len(headings), *rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    setup = json.loads((CASES / "setup.json").read_text())
    plan = setup["plan"]
    documents = json.loads((RUN / "documents.json").read_text())
    assert len(documents) == plan["documents"] == len({doc["id"] for doc in documents})
    assert all(doc["document_tokens"] >= 32768 for doc in documents)
    entries = []
    collected = 0
    for length, width in sorted(plan["conditions"]):
        rows = []
        for i, doc in enumerate(documents):
            path = CASES / f"{length:05d}-w{width}-{i:02d}.json"
            if path.exists():
                rows.append(per_document(json.loads(path.read_text()), length, width, plan["decode_steps"], doc))
        collected += len(rows)
        if len(rows) == plan["documents"]:
            entries.append({"tokens": length, "width": width, "cases": len(rows), "mib": summarize(rows)})
    expected = len(plan["conditions"]) * len(documents)
    complete = collected == expected
    if not (complete or args.partial):
        raise RuntimeError(f"Only {collected} of {expected} cases are complete")
    grouped = {width: [e for e in entries if e["width"] == width] for width in COLORS}
    rate = {str(width): slopes(group) for width, group in grouped.items() if len(group) > 1}
    summary = {"completed_cases": collected, "expected_cases": expected, "decode_steps": plan["decode_steps"],
               "conditions": entries, "slopes": rate}
    summary_path = RUN / ("summary.json" if complete else "summary-partial.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if not complete:
        print(f"Validated {collected}/{expected} cases and {len(entries)} complete conditions.")
        return

    plot(grouped)
    mem_keys = ("logical_kv", "cpu_kv", "gpu_kv", "gpu_hot_occupied", "gpu_hot_reserved",
                "gpu_quest_index", "gpu_resolver_metadata")
    mem_table = table(["입력", "Beam", "논리 KV", "CPU KV", "GPU KV 피크", "Hot 점유 피크",
                       "Hot 예약", "Quest 인덱스", "Resolver 메타데이터"],
                      [metric_row(e, mem_keys) for e in entries])
    h2d_keys = ("h2d_cold", "h2d_all", "h2d_duplicate_all", "h2d", "h2d_duplicate")
    h2d_table = table(["입력", "Beam", "첫 스텝 전송", "전체 전송/스텝", "전체 중복/스텝",
                       "2–128스텝 전송/스텝", "2–128스텝 중복/스텝"],
                      [metric_row(e, h2d_keys) for e in entries])
    rate_table = table(["Beam", "입력 구간", "논리 KV", "CPU KV", "GPU KV 피크", "Hot 예약",
                        "Quest 인덱스", "Resolver 메타데이터"], [
        [width, f"{row['from_tokens']//K}K–{row['to_tokens']//K}K",
         *(f"{row['mib_per_1k'][key]:+.2f}" for key in mem_keys if key != "gpu_hot_occupied")]
        for width, rows in rate.items() for row in (rows if len(rows) > 2 else rows[:1])
    ])

    low, high = grouped[5][0], grouped[5][-1]
    cpu_low, cpu_high = values([low, high], "cpu_kv")
    gpu_low, gpu_high = values([low, high], "gpu_kv")
    hot = values([high], "gpu_hot_reserved")[0]
    index_low, index_high = values([low, high], "gpu_quest_index")
    h2d_low, h2d_high = values([low, high], "h2d")
    dup_low, dup_high = values([low, high], "h2d_duplicate")
    synopsis = (f"Beam 5의 4K→32K에서 CPU KV {cpu_low/1024:.3f}→{cpu_high/1024:.3f} GiB, "
                f"GPU hot 예약 {hot/1024:.2f} GiB 고정, "
                f"2–128스텝 중복 H2D {dup_low:.2f}→{dup_high:.2f} MiB/스텝")
    text = f"""# Context 길이와 KV 메모리 증가

[보고서 색인](README.md) · [vLLM 베이스라인](02-vllm-baseline.md#vllm-통합-검증-완료) · [Quest 파일럿](01-quest-pilot.md)

Qwen3-4B BF16과 vLLM {setup['vllm']} 기반 HiSparse에서 context 길이가 KV 메모리와 CPU→GPU 전송량에 미치는 영향을 측정했다. 4K·8K·16K·32K에서 beam 1과 5를 비교했고, beam 8은 8K·16K에서 측정했다. 24개 문서 × 10개 조건 × 128스텝으로 총 {expected*plan['decode_steps']:,} decode 스텝을 기록했다.

## 결과

- Beam 5에서 입력이 4K→32K로 길어질 때 pinned CPU KV는 {cpu_low/1024:.3f}→{cpu_high/1024:.3f} GiB, Quest 인덱스는 {index_low:.0f}→{index_high:.0f} MiB로 증가했다. 1,024 입력 토큰당 각각 144 MiB, 9 MiB다. 논리 KV는 beam별 참조를 합산하므로 같은 구간에서 1,024 토큰당 720 MiB 증가했다.
- Beam 5의 GPU hot buffer는 {hot/1024:.2f} GiB를 예약했다. Hot 점유와 beam별 suffix를 합한 GPU KV 피크의 문서 중앙값은 4K에서 {gpu_low/1024:.2f} GiB, 32K에서 {gpu_high/1024:.2f} GiB였다.
- Beam 5의 2–128스텝 CPU→GPU 전송량은 4K에서 {h2d_low:.2f}, 32K에서 {h2d_high:.2f} MiB/스텝이었다. 같은 스텝에 여러 beam이 동일한 CPU KV 행을 가져오면서 추가로 발생한 전송은 각각 {dup_low:.2f}, {dup_high:.2f} MiB/스텝이었다. Beam 1의 중복 전송은 전체 스텝에서 0바이트였다.

![Context 길이별 KV 메모리와 CPU에서 GPU로의 전송](../runs/context-memory/context-kv-memory.png)

### 메모리

단위는 MiB이며 각 조건에서 24문서의 중앙값이다. 논리 KV는 마지막 스텝에서 활성 beam이 참조하는 prefix와 생성 KV의 합이다. CPU KV는 공유 prefix 원본 한 벌이다. GPU KV 피크는 실제 할당되어 유효한 물리 hot 슬롯과 beam별 GPU suffix의 합이다. 여러 beam의 hot 슬롯에 같은 CPU KV가 각각 들어가면 각 슬롯을 한 번씩 센다. Hot 예약에는 빈 슬롯과 sentinel이 포함된다. Quest 인덱스는 GPU에 상주하는 prefix 키의 페이지별 최솟값·최댓값이다. Resolver 표는 상주 인덱스, 매핑 테이블과 스왑 작업 버퍼의 합이다.

{mem_table}

조건별 중앙값 차이를 1,024 입력 토큰당 MiB로 환산했다.

{rate_table}

### CPU→GPU KV 전송

전송량 단위는 MiB다. 각 문서의 해당 스텝 구간 평균을 구한 뒤 24개 문서의 중앙값을 표시했다. 중복 전송 바이트는 각 층에서 HiSparse compact gather가 실제 복사한 전체 바이트에서 해당 스텝의 서로 다른 CPU 원본 행을 한 번씩 복사할 때의 바이트를 뺀 값이다. 원본 행에는 KV head와 토큰 위치가 포함된다.

{h2d_table}

## 설정과 해석 범위

- 기본 장비는 {setup['gpu']} 1장, CUDA {setup['cuda']}, PyTorch {setup['torch']}다. vLLM upstream은 `{setup['upstream_vllm_commit']}`, Qwen3-4B revision은 `{setup['model']['revision']}`이다. vLLM 내부의 기본 GPU KV 캐시 {setup['physical_stock_cache_released_bytes']/2**30:.2f} GiB를 해제하고 오프라인 worker에서 한 문서씩 실행했다. 모델 적재 메모리 7.56 GiB는 KV 표에서 분리했다.
- LongBench v2 Single-Document QA에서 Qwen 토크나이저 기준 문서 본문이 32,768토큰 이상인 24건을 seed 42로 고정했다. 문서의 앞부분을 잘라 문서 안내문·질문·선택지와 이어 붙였다. 각 문서·길이의 정확한 입력 토큰과 해시는 원본에 저장했다. [LongBench v2 데이터 카드](https://huggingface.co/datasets/zai-org/LongBench-v2)
- Quest 페이지는 16토큰, query head당 K=64다. Hot 슬롯은 beam·층·KV head당 과거 252페이지다. EOS를 무시하고 매번 128스텝을 수행했다. 문서마다 prefix KV를 한 번 prefill했다. vLLM 요청 스케줄러는 실행 중 일시 중지 상태였으며 scheduler preemption 및 이에 따른 재계산 이벤트는 0건이다.
- KV 값, persistent 인덱스, hot 예약과 옮긴 행의 양을 보고한다. 모델 가중치, PyTorch allocator 예약, 연산 임시 텐서는 KV 수치에서 분리된다. 실험용 GPU allocator 피크와 실행 환경은 원본 JSON에 별도로 저장했다.

## 재현과 원본

```bash
cd /workspace/Develop/aisys_team
source configs/env.sh
HF_HUB_DISABLE_XET=1 .venv-quest/bin/hf download zai-org/LongBench-v2 data.json \\
  --repo-type dataset --revision {plan['dataset_revision']}
bash src/run_context_memory.sh --prepare
bash src/run_context_memory.sh --smoke
bash src/run_context_memory.sh
.venv/bin/python src/summarize_context_memory.py
```

- [실행 설정](../configs/context-memory.json) · [실행 환경](../runs/context-memory/cases/setup.json) · [패키지 버전](../runs/context-memory/cases/packages.lock) · [GPU 정보](../runs/context-memory/cases/gpu.txt)
- [문서 ID와 프롬프트 해시](../runs/context-memory/documents.json) · [입력 토큰 원본](../runs/context-memory/prompts.npz)
- [조건별 집계와 문서 범위](../runs/context-memory/summary.json) · [조건별 스텝 원본](../runs/context-memory/cases/) · [실행 로그](../runs/context-memory/run.log)
"""
    REPORT.write_text(text)
    original = INDEX.read_text()
    listing = (f"| [03. Context 길이와 KV 메모리 증가]({REPORT.name}) | Qwen3-4B BF16, LongBench v2 "
               f"24건, 4K–32K 입력, beam 1·5·8, 128스텝 | {synopsis} | "
               "[집계](../runs/context-memory/summary.json) · [실행 폴더](../runs/context-memory/) · "
               "[설정](../configs/context-memory.json) |")
    lines = original.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("| [03. Context 길이와 KV 메모리 증가]"):
            lines[i] = listing
            break
    else:
        i = next(i for i, line in enumerate(lines) if line.startswith("| [02."))
        lines.insert(i + 1, listing)
    INDEX.write_text("\n".join(lines) + "\n")
    print(f"Validated {collected}/{expected} cases. Wrote {REPORT} and {summary_path}.")


if __name__ == "__main__":
    main()
