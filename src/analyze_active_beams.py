import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analyze import interval, traffic


def common_generated_tokens(paths):
    for position, tokens in enumerate(zip(*paths)):
        if len(set(tokens)) > 1:
            return position
    return min(map(len, paths))


def main():
    root = Path("runs/pilot")
    output = Path("runs/active_beams")
    output.mkdir(exist_ok=True)
    by_prompt = {}
    thresholds = tuple(range(2, 9))
    for file in sorted(root.glob("prompt-*.json")):
        payload = json.loads(file.read_text())
        settings = payload["settings"]
        records = payload["records"]
        with np.load(file.with_suffix(".npz")) as trace:
            pages = trace["pages"]
        by_step = defaultdict(list)
        for index, record in enumerate(records):
            by_step[record["depth"]].append(index)

        prompt_steps = {}
        for depth, indices in sorted(by_step.items()):
            paths = [records[index]["path"] for index in indices]
            width = len(indices)
            assert 1 <= width <= settings["beam_width"]
            assert len({tuple(path) for path in paths}) == width
            assert np.all(pages[indices, :, :, -1] == settings["prefix_tokens"] // settings["page_size"])
            reads = traffic(pages, indices, depth, settings, payload["kv_heads"], thresholds)
            common = common_generated_tokens(paths)
            prompt_steps[depth] = (width, common, int(reads[0]), reads[2:2 + len(thresholds)])
        by_prompt[file.stem] = prompt_steps

    def summarize(start, end):
        rates = {threshold: [] for threshold in thresholds}
        common, widths = [], Counter()
        for steps in by_prompt.values():
            rows = [row for step, row in steps.items() if start <= step <= end]
            if not rows:
                continue
            total = sum(row[2] for row in rows)
            for index, threshold in enumerate(thresholds):
                rates[threshold].append(sum(int(row[3][index]) for row in rows) / total)
            for width, generated, _, _ in rows:
                widths[width] += 1
                common.append(generated)
        return {
            "start": start, "end": end, "active_width_counts": dict(widths),
            "extra_common_prefix_tokens": dict(sorted(Counter(common).items())),
            "all_beam_common_prefix_max_tokens": settings["prefix_tokens"] + max(common),
            "max_extra_full_pages": max(common) // settings["page_size"],
            **{f"r{t}": interval(rates[t], settings) for t in thresholds},
        }

    steps = [summarize(depth, depth) for depth in range(1, settings["decode_steps"] + 1)]
    windows = [summarize(start, end) for start, end in ((1, 4), (5, 8), (9, 16), (1, 16))]
    (output / "summary.json").write_text(json.dumps({
        "settings": settings, "by_step": steps, "by_window": windows,
    }, indent=2) + "\n")
    with (output / "by_step.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        columns = [f"{stat}_r{threshold}" for threshold in thresholds
                   for stat in ("median", "ci95_low", "ci95_high")]
        writer.writerow(["decode_step", "prompts", *columns,
                         "max_common_prefix_tokens", "max_extra_complete_pages"])
        for row in steps:
            stats = [row[f"r{threshold}"] for threshold in thresholds]
            values = [value for item in stats for value in (item["median"], *item["ci95"])]
            writer.writerow([row["start"], stats[0]["n"], *values,
                             row["all_beam_common_prefix_max_tokens"], row["max_extra_full_pages"]])
    for row in windows:
        medians = [row[f"r{t}"]["median"] for t in thresholds]
        assert all(a >= b for a, b in zip(medians, medians[1:]))
        print(f"{row['start']}–{row['end']}: " + " | ".join(f"{value:.2%}" for value in medians))


if __name__ == "__main__":
    main()
