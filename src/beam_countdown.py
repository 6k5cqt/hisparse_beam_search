"""Evaluate verifier-selected beams on long-context Countdown puzzles."""
import argparse
from fractions import Fraction
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from vllm import LLM, __version__ as vllm_version

from context_memory import BASE, write_json
from countdown_verifier import verify

RUN = Path("runs/beam-countdown")
PLAN = Path("configs/beam-countdown.json")


def example_solution(numbers, target):
    """Find a solution for a support example only."""
    def search(items):
        if len(items) == 1:
            return items[0][1] if items[0][0] == target else None
        for i, (a, sa) in enumerate(items):
            for j, (b, sb) in enumerate(items):
                if i == j:
                    continue
                rest = [item for k, item in enumerate(items) if k not in (i, j)]
                merged = [(a + b, f"({sa}+{sb})"), (a - b, f"({sa}-{sb})"),
                          (a * b, f"({sa}*{sb})")]
                if b:
                    merged.append((a / b, f"({sa}/{sb})"))
                for item in merged:
                    result = search([*rest, item])
                    if result:
                        return result
        return None

    return search([(Fraction(n), str(n)) for n in numbers])


def prepare(plan, tokenizer):
    path = hf_hub_download(plan["dataset"], "data/train-00000-of-00001.parquet",
                           repo_type="dataset", revision=plan["dataset_revision"], local_files_only=True)
    table = pq.read_table(path, columns=["nums", "target"])
    rng = np.random.default_rng(plan["seed"])
    seen = set()
    parts = {"development": [], "holdout": [], "support": []}
    sizes = {size: plan["development_per_size"] + plan["holdout_per_size"]
             for size in plan["operand_counts"]}
    marker = "__AISYS_EXAMPLES__"
    instructions = (
        "Solve Countdown numbers puzzles. Write one arithmetic expression using each "
        "given number exactly once and only +, -, *, / and parentheses. Your expression "
        "must equal the target. Output the expression only. The following solved examples "
        "use the same rules.\n"
    )

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    def problem(numbers, target):
        return f"Numbers: {', '.join(map(str, numbers))}; target: {target}\nExpression:"

    examples = []
    example_tokens = 0
    for idx in rng.permutation(len(table)):
        numbers = table["nums"][int(idx)].as_py()
        target = table["target"][int(idx)].as_py()
        size = len(numbers)
        key = tuple(sorted(numbers))
        if size not in sizes or key in seen:
            continue
        seen.add(key)
        record = {"source_row": int(idx), "numbers": numbers, "target": target}
        if sizes[size]:
            split = "holdout" if sizes[size] <= plan["holdout_per_size"] else "development"
            parts[split].append(record)
            sizes[size] -= 1
            continue
        solution = example_solution(numbers, target)
        if not solution:
            continue
        assert verify(solution, numbers, target)
        example = encode(f"{problem(numbers, target)} {solution[1:-1]}\n")
        examples.append(example)
        example_tokens += len(example)
        parts["support"].append({**record, "solution": solution})
        if example_tokens >= plan["input_tokens"] + 600 and not any(sizes.values()):
            break

    newline = encode("\n")
    assert len(newline) == 1
    all_tasks, prompts = [], []
    for split in ("development", "holdout"):
        assert len(parts[split]) == len(plan["operand_counts"]) * plan[f"{split}_per_size"]
        for row in parts[split]:
            message = instructions + marker + "\nSolve this new puzzle.\n" + problem(row["numbers"], row["target"])
            chat = tokenizer.apply_chat_template([{"role": "user", "content": message}],
                                                 tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
            left, right = map(encode, chat.split(marker))
            budget = plan["input_tokens"] - len(left) - len(right)
            archive = []
            for example in examples:
                if len(archive) + len(example) > budget:
                    break
                archive.extend(example)
            assert 0 <= budget - len(archive) < 60
            ids = np.array(left + archive + newline * (budget - len(archive)) + right, dtype="<i4")
            prompts.append(ids)
            all_tasks.append({"split": split, **row,
                              "prompt_sha256": hashlib.sha256(ids.tobytes()).hexdigest()})
    np.save(RUN / "prompts.npy", np.stack(prompts), allow_pickle=False)
    write_json(RUN / "tasks.json", all_tasks)
    write_json(RUN / "support.json", parts["support"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "smoke", "development", "holdout"])
    stage = parser.parse_args().stage
    plan = json.loads(PLAN.read_text())
    ckpt = (BASE / "model.path").read_text().strip()
    tokenizer = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
    RUN.mkdir(exist_ok=True)
    if stage == "prepare":
        prepare(plan, tokenizer)
        return

    baseline = json.loads(Path("configs/baseline.json").read_text())
    prompts = np.load(RUN / "prompts.npy", allow_pickle=False)
    tasks = json.loads((RUN / "tasks.json").read_text())
    selected = [(i, t) for i, t in enumerate(tasks) if t["split"] == stage]
    if stage == "smoke":
        selected = [(0, tasks[0])]
    output = RUN / stage
    output.mkdir(exist_ok=True)
    widths = plan["widths"]
    eos = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")})
    assert None not in eos and all(t in tokenizer.all_special_ids for t in eos)
    stock_bytes = 2 * 2**30
    max_len = plan["input_tokens"] + plan["max_output_tokens"]
    setup = {
        "baseline": baseline, "plan": plan, "stage": stage, "tasks": len(selected),
        "upstream_vllm_commit": (BASE / "vllm.commit").read_text().strip(),
        "model": json.loads((BASE / "model.json").read_text()), "eos_token_ids": eos,
        "vllm": vllm_version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "stock_cache_bytes": stock_bytes,
    }
    metadata = output / "setup.json"
    if metadata.exists():
        prior = json.loads(metadata.read_text())
        assert all(prior[k] == v for k, v in setup.items()), "Pre-existing cases used another configuration"
    (output / "packages.lock").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True,
    ))
    (output / "gpu.txt").write_text(subprocess.check_output(["nvidia-smi", "-q"], text=True))
    llm = LLM(model=ckpt, dtype=baseline["dtype"], seed=plan["seed"],
              max_model_len=max_len, tensor_parallel_size=1, max_num_seqs=max(widths),
              max_num_batched_tokens=4096, enforce_eager=True, enable_sleep_mode=True,
              worker_extension_cls="check_vllm_quest.QuestProbeWorker",
              block_size=baseline["quest_page_tokens"], kv_cache_memory_bytes=stock_bytes)
    [before] = llm.collective_rpc("aisys_free_memory")
    llm.sleep(level=0, mode="wait")
    llm.release_kv_cache_memory()
    try:
        [after] = llm.collective_rpc("aisys_free_memory")
        assert after > before
        write_json(metadata, {**setup, "physical_stock_cache_released_bytes": after - before})
        for i, task in selected:
            ids = prompts[i]
            assert len(ids) == plan["input_tokens"]
            assert hashlib.sha256(ids.tobytes()).hexdigest() == task["prompt_sha256"]
            for width in widths:
                target = output / f"{i:02d}-w{width}.json"
                if target.exists():
                    continue
                config = dict(baseline, prefix_tokens=len(ids), beam_width=width, n_best=width,
                              decode_steps=plan["max_output_tokens"], eos_token_ids=eos,
                              measure_memory=True, measure_residency=True)
                print(f"Start {target.stem}", flush=True)
                started = time.monotonic()
                [result] = llm.collective_rpc("aisys_run_quest", timeout=300,
                                             args=(ids.tolist(), config, True))
                candidates = result["candidates"]
                assert candidates and len(candidates) <= width
                for cand in candidates:
                    cand["response"] = tokenizer.decode(cand["token_ids"], skip_special_tokens=True)
                    cand["valid"] = verify(cand["response"], task["numbers"], task["target"])
                best = next((j for j, c in enumerate(candidates) if c["valid"]), 0)
                write_json(target, {"task": task, "config": config, "chosen_candidate_index": best,
                                    "raw_correct": candidates[0]["valid"],
                                    "verified_correct": candidates[best]["valid"],
                                    "wall_seconds": time.monotonic() - started, **result})
                print(f"Finished {target.stem} chosen={best} "
                      f"valid={sum(c['valid'] for c in candidates)}", flush=True)
    finally:
        llm.wake_up(tags=["kv_cache", "scheduling"])


if __name__ == "__main__":
    main()
