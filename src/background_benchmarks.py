"""Run paired quality, memory, and actual-KV selection tests with Quest."""
import argparse
import hashlib
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, __version__

from context_memory import BASE, write_json

CONFIG = Path("configs/background-benchmarks.json")
MARKER = "__AISYS_EXTRA_CONTEXT__"


def make_prompt(tokenizer, head, tail, extra, max_tokens, block):
    messages = [{"role": "user", "content": head + MARKER + tail}]
    chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    left, right = (tokenizer.encode(part, add_special_tokens=False) for part in chat.split(MARKER))
    room = max_tokens - len(left) - len(right)
    if room < 0:
        raise ValueError("Required context does not fit")
    tokens = []
    for text in extra:
        more = tokenizer.encode(text, add_special_tokens=False, verbose=False)
        if len(more) > room - len(tokens):
            continue
        tokens.extend(more)
        if room - len(tokens) < block:
            break
    newline = tokenizer.encode("\n", add_special_tokens=False)
    assert len(newline) == 1
    actual = len(left) + len(right) + len(tokens)
    pad = (-actual) % block
    return np.asarray(left + tokens + newline * pad + right, dtype="<i4")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("bird", "repocod"))
    parser.add_argument("stage", choices=("prepare", "smoke", "full", "score"))
    parser.add_argument("--available", action="store_true", help="Score only existing cases")
    args = parser.parse_args()
    if args.available and args.stage != "score":
        parser.error("--available is valid only during scoring")
    benchmark = importlib.import_module(f"background_{args.benchmark}")
    run = Path(f"runs/background-{args.benchmark}")
    plan = json.loads(CONFIG.read_text())[args.benchmark]
    ckpt = (BASE / "model.path").read_text().strip()
    tokenizer = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
    run.mkdir(exist_ok=True)
    if args.stage == "prepare":
        tasks, prompts = benchmark.prepare(plan, tokenizer, make_prompt)
        assert len(tasks) == len(prompts) == plan["documents"]
        for task, ids in zip(tasks, prompts, strict=True):
            task["prompt_sha256"] = hashlib.sha256(ids.tobytes()).hexdigest()
            task["input_tokens"] = len(ids)
        np.savez(run / "prompts.npz", **{str(i): ids for i, ids in enumerate(prompts)})
        write_json(run / "tasks.json", tasks)
        return

    tasks = json.loads((run / "tasks.json").read_text())
    output = run / ("smoke" if args.stage == "smoke" else "cases")
    output.mkdir(exist_ok=True)
    if args.stage == "score":
        for i, task in enumerate(tasks):
            for width in plan["widths"]:
                path = output / f"{i:02d}-w{width}.json"
                if args.available and not path.exists():
                    continue
                case = json.loads(path.read_text())
                if "evaluation" in case:
                    continue
                case["evaluation"] = benchmark.grade(task, case["candidates"])
                print(f"Scored {path.stem}: {case['evaluation']}", flush=True)
                write_json(path, case)
        return

    baseline = json.loads(Path("configs/baseline.json").read_text())
    if args.stage == "smoke":
        tasks = tasks[:1]
    widths = plan["widths"]
    steps = plan["max_output_tokens"]
    eos = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")})
    assert all(x in tokenizer.all_special_ids for x in eos)
    stock = 2 * 2**30
    setup = {
        "benchmark": args.benchmark, "stage": args.stage, "plan": plan, "baseline": baseline,
        "executed_documents": len(tasks), "eos_token_ids": eos, "stocks_requested_bytes": stock,
        "max_model_len": max(t["input_tokens"] for t in tasks) + steps, "max_num_batched_tokens": 4096,
        "vllm_commit": (BASE / "vllm.commit").read_text().strip(), "vllm": __version__,
        "model": json.loads((BASE / "model.json").read_text()), "torch": torch.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
    }
    metadata = output / "setup.json"
    if metadata.exists():
        prior = json.loads(metadata.read_text())
        assert all(prior[k] == v for k, v in setup.items()), "Existing cases used a different setup"
    (output / "packages.lock").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True,
    ))
    (output / "gpu.txt").write_text(subprocess.check_output(["nvidia-smi", "-q"], text=True))
    llm = LLM(model=ckpt, dtype=baseline["dtype"], seed=plan["seed"],
              max_model_len=setup["max_model_len"], tensor_parallel_size=1, max_num_seqs=max(widths),
              max_num_batched_tokens=4096, enforce_eager=True, enable_sleep_mode=True,
              worker_extension_cls="check_vllm_quest.QuestProbeWorker",
              block_size=baseline["quest_page_tokens"], kv_cache_memory_bytes=stock)
    [before] = llm.collective_rpc("aisys_free_memory")
    llm.sleep(level=0, mode="wait")
    llm.release_kv_cache_memory()
    try:
        [after] = llm.collective_rpc("aisys_free_memory")
        assert after > before
        write_json(metadata, {**setup, "stock_released_bytes": after - before})
        with np.load(run / "prompts.npz", allow_pickle=False) as prompts:
            for i, task in enumerate(tasks):
                ids = prompts[str(i)]
                assert hashlib.sha256(ids.tobytes()).hexdigest() == task["prompt_sha256"]
                for width in widths:
                    target = output / f"{i:02d}-w{width}.json"
                    if target.exists():
                        continue
                    config = dict(baseline, seed=plan["seed"], prefix_tokens=len(ids),
                                  beam_width=width, n_best=width, decode_steps=steps,
                                  eos_token_ids=eos, measure_memory=True, measure_residency=True,
                                  measure_selection_overlap=True)
                    print(f"Start {target.stem} {task['id']}", flush=True)
                    started = time.monotonic()
                    [result] = llm.collective_rpc("aisys_run_quest", timeout=600,
                                                 args=(ids.tolist(), config, True))
                    for item in result["candidates"]:
                        item["response"] = tokenizer.decode(item["token_ids"], skip_special_tokens=True)
                    hist = result.pop("selection_multiplicity_histograms")
                    transfers = result.pop("layer_transfer_counts_bytes")
                    trace_path = target.with_suffix(".npz")
                    np.savez_compressed(trace_path,
                                        selection_multiplicity=np.array(hist, dtype=np.int32).reshape(-1, 36, 2, width + 1),
                                        layer_transfer_bytes=np.array(transfers, dtype=np.int64).reshape(-1, 36, 4))
                    elapsed = time.monotonic() - started
                    case = {"task": task, "config": config, "wall_seconds": elapsed,
                            "layer_trace": trace_path.name, **result}
                    if args.stage == "smoke":
                        case["evaluation"] = benchmark.grade(task, case["candidates"])
                    write_json(target, case)
                    print(f"Finished {target.stem} in {elapsed:.1f}s", flush=True)
    finally:
        llm.wake_up(tags=["kv_cache", "scheduling"])


if __name__ == "__main__":
    run()
