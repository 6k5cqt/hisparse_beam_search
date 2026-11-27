import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import matched_design


THRESHOLDS = (2, 3, 4)


def traffic(pages, ids, depth, settings, kv_heads, thresholds=THRESHOLDS):
    size = settings["page_size"]
    prefix_pages = settings["prefix_tokens"] // size
    chosen = pages[ids, :, :, :-1]
    branches, layers, heads, _ = chosen.shape
    assert depth <= size, "Suffix accounting requires at most one generated page"
    present = np.zeros((branches, layers, kv_heads, prefix_pages), dtype=bool)
    present[
        np.arange(branches)[:, None, None, None],
        np.arange(layers)[None, :, None, None],
        (np.arange(heads) // (heads // kv_heads))[None, None, :, None],
        chosen,
    ] = True
    multiplicity = present.sum(axis=0)
    prefix = int(multiplicity.sum()) * size
    total = prefix + branches * layers * kv_heads * depth
    saved = [int((np.maximum(multiplicity - 1, 0) * (multiplicity >= t)).sum()) * size
             for t in thresholds]
    masked = [int(((branches - multiplicity) * (multiplicity >= t)).sum()) * size
              for t in thresholds]
    return np.array([total, prefix, *saved, *masked], dtype=np.int64)


def groups(records, count, seed):
    depth_rows = defaultdict(list)
    for index, row in enumerate(records):
        depth_rows[row["depth"]].append((tuple(row["path"]), index))

    rng = random.Random(seed)
    for anchor, child_rows in sorted(depth_rows.items()):
        parent_depth = anchor - 1
        forks = defaultdict(list)
        for path, _ in child_rows:
            forks[path[:parent_depth]].append(path)
        for parent, initial in forks.items():
            if len(initial) < count:
                continue
            selected = initial[:count]
            for depth, rows in sorted(depth_rows.items()):
                if depth < anchor:
                    continue
                descendants, candidates = {}, {}
                for path, index in rows:
                    branch = path[:anchor]
                    ancestor = path[:parent_depth]
                    if branch in selected:
                        descendants.setdefault(branch, index)
                    if ancestor != parent:
                        candidates.setdefault(ancestor, index)
                siblings = list(descendants.values()) if len(descendants) == count else None
                controls = rng.sample(list(candidates.values()), count) if siblings and len(candidates) >= count else None
                yield depth - parent_depth, depth, siblings, controls


def rate(row, threshold, prefix_only=False):
    return float(row[2 + THRESHOLDS.index(threshold)] / row[int(prefix_only)])


def interval(values, settings):
    if not values:
        return {"n": 0, "median": None, "ci95": None}
    rng = np.random.default_rng(settings["seed"])
    values = np.asarray(values)
    samples = rng.choice(values, (settings["bootstrap_samples"], len(values)), replace=True)
    low, high = np.quantile(np.median(samples, axis=1), (0.025, 0.975))
    return {"n": len(values), "median": float(np.median(values)), "ci95": [float(low), float(high)]}


def curve_svg(rows, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(7.5, 4.1), layout="constrained")
    steps = [row["start"] for row in rows]
    for threshold, color in zip(THRESHOLDS, ("#1f61ad", "#b44a2c", "#26734d")):
        stats = [row["siblings"][str(threshold)] for row in rows]
        center = [np.nan if item["median"] is None else item["median"] for item in stats]
        bounds = np.asarray([item["ci95"] or [np.nan, np.nan] for item in stats])
        ax.plot(steps, center, "o-", markersize=3, color=color, label=f"R{threshold}")
        ax.fill_between(steps, bounds[:, 0], bounds[:, 1], alpha=0.12, color=color)
    ax.set(xlabel="Decode steps since fork", ylabel="Median logical KV read savings",
           xticks=steps, ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(output)
    plt.close(fig)


def analyze(root):
    per_prompt = {}
    for file in sorted(root.glob("prompt-*.json")):
        payload = json.loads(file.read_text())
        with np.load(file.with_suffix(".npz")) as archive:
            pages = archive["pages"]
        settings = payload["settings"]
        branches = settings["sibling_size"]
        by_step = defaultdict(lambda: {"possible": 0, "siblings": [], "matched": []})
        records = payload["records"]
        comparisons = (matched_design.groups(records, branches) if settings.get("design") == "matched"
                       else groups(records, branches, settings["seed"]))
        for step, depth, sibling, control in comparisons:
            cell = by_step[step]
            cell["possible"] += 1
            if sibling:
                a = traffic(pages, sibling, depth, settings, payload["kv_heads"])
                cell["siblings"].append(a)
                if control:
                    b = traffic(pages, control, depth, settings, payload["kv_heads"])
                    cell["matched"].append((a, b))
        per_prompt[file.stem] = by_step

    def aggregate(start, end):
        data = {"start": start, "end": end, "possible": 0, "sibling_groups": 0, "matched_groups": 0}
        siblings, pairs = [], []
        for prompt in per_prompt.values():
            observed = [prompt[step] for step in range(start, end + 1) if step in prompt]
            sibling = [row for cell in observed for row in cell["siblings"]]
            matched = [row for cell in observed for row in cell["matched"]]
            data["possible"] += sum(cell["possible"] for cell in observed)
            data["sibling_groups"] += len(sibling)
            data["matched_groups"] += len(matched)
            if sibling:
                siblings.append(np.sum(sibling, axis=0))
            if matched:
                pairs.append(np.sum(matched, axis=0))
        data["siblings"] = {str(t): interval([rate(row, t) for row in siblings], settings) for t in THRESHOLDS}
        data["siblings_prefix"] = {
            str(t): interval([rate(row, t, True) for row in siblings], settings) for t in THRESHOLDS
        }
        data["masked_per_baseline"] = {
            str(t): interval([float(row[5 + THRESHOLDS.index(t)] / row[0]) for row in siblings], settings)
            for t in THRESHOLDS
        }
        data["paired_delta"] = {
            str(t): interval([rate(a, t) - rate(b, t) for a, b in pairs], settings) for t in THRESHOLDS
        }
        data["paired_prefix_delta"] = {
            str(t): interval([rate(a, t, True) - rate(b, t, True) for a, b in pairs], settings)
            for t in THRESHOLDS
        }
        return data

    matched_design_run = settings.get("design") == "matched"
    last_step = settings["decode_steps"] - int(matched_design_run)
    by_step = [aggregate(step, step) for step in range(1, last_step + 1)]
    windows = [(1, 4)] if matched_design_run else [(1, 4), (5, 8), (9, 16)]
    by_window = [aggregate(start, end) for start, end in windows]
    primary = by_window[0]
    r2 = primary["siblings"]["2"]
    delta = primary["paired_delta"]["2"]
    result = {
        "prompt_count": len(per_prompt),
        "by_step": by_step,
        "by_window": by_window,
        "primary": {
            "savings_threshold_met": r2["median"] is not None and r2["median"] >= 0.25,
            "matched_difference_positive": delta["ci95"] is not None and delta["ci95"][0] > 0,
            "matched_prompt_count": delta["n"],
        },
    }
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with (root / "by_step.csv").open("w") as stream:
        columns = ["step", "possible", "sibling_groups", "matched_groups", "prompts", "matched_prompts", "R2", "R3", "R4"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in by_step:
            writer.writerow({
                "step": row["start"], "possible": row["possible"], "sibling_groups": row["sibling_groups"],
                "matched_groups": row["matched_groups"], "prompts": row["siblings"]["2"]["n"],
                "matched_prompts": row["paired_delta"]["2"]["n"],
                **{f"R{t}": row["siblings"][str(t)]["median"] for t in THRESHOLDS},
            })
    curve_svg(by_step, root / "overlap.svg")
    print(json.dumps({"prompt_count": len(per_prompt), "r2_first_4": r2, "paired_delta_first_4": delta,
                      **result["primary"]}, indent=2))


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
