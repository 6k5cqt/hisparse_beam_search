"""Compare private KV, shared input KV, and shared input plus generated KV."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, __version__

from context_memory import BASE, write_json

RUN = Path("runs/shared-prefix-ab")
CONF = Path("configs/shared-prefix-ab.json")
GENERATED_CONF = Path("configs/shared-generated-abc.json")
BACKGROUND = Path("configs/background-benchmarks.json")


def parity(a, b, numerical=False):
    def generated(case):
        return [(c["token_ids"], c["ended_with_eos"]) for c in case["candidates"]]

    fields = ["selected_pages_sha256", "active_tokens", "active_parents"]
    if numerical:
        fields += ["attention_sha256", "logits_sha256"]
    aa, bb = a["trace"], b["trace"]
    first_difference = None
    for i in range(max(len(aa), len(bb))):
        if i >= min(len(aa), len(bb)):
            first_difference = {"step": i + 1, "fields": ["decode_steps"]}
            break
        different = [key for key in fields if aa[i][key] != bb[i][key]]
        if different:
            first_difference = {"step": i + 1, "fields": different}
            break
    x, y = generated(a), generated(b)
    return {
        "same_winner": x[0] == y[0],
        "same_candidates": x == y,
        "max_candidate_score_error": max(abs(i["score"] - j["score"])
                                         for i, j in zip(a["candidates"], b["candidates"]))
                                     if len(x) == len(y) else None,
        "same_prefill_logits": a["prefill_logits_sha256"] == b["prefill_logits_sha256"] if numerical else None,
        "first_decode_difference": first_difference,
    }


def inputs(plan):
    rows = []
    for name in plan["benchmarks"]:
        baseline = Path(f"runs/background-{name}")
        tasks = json.loads((baseline / "tasks.json").read_text())
        with np.load(baseline / "prompts.npz", allow_pickle=False) as prompts:
            for i, task in enumerate(tasks):
                ids = prompts[str(i)]
                assert hashlib.sha256(ids.tobytes()).hexdigest() == task["prompt_sha256"]
                rows.append((name, i, task, ids))
    return rows


def score(plan, rows, run_root=RUN, variants=("a", "b")):
    graders = {name: importlib.import_module(f"background_{name}") for name in plan["benchmarks"]}
    for name, i, task, _ in rows:
        for variant in variants:
            path = run_root / "cases" / name / f"{i:02d}-{variant}.json"
            case = json.loads(path.read_text())
            if "evaluation" not in case:
                case["evaluation"] = graders[name].grade(task, case["candidates"])
                write_json(path, case)
            print(f"Scored {name} {path.stem}: {case['evaluation']['correct']}", flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "full", "score"))
    parser.add_argument("--generated", action="store_true",
                        help="Compare C with the original A/B; rerun A/B/C in smoke mode")
    args = parser.parse_args()
    stage = args.stage
    plan = json.loads((GENERATED_CONF if args.generated else CONF).read_text())
    run_root = Path("runs/shared-generated-abc") if args.generated else RUN
    benchmark = json.loads(BACKGROUND.read_text())
    rows = inputs(plan)
    if stage == "score":
        score(plan, rows, run_root, ("c",) if args.generated else ("a", "b"))
        return

    output = run_root / ("smoke" if stage == "smoke" else "cases")
    output.mkdir(parents=True, exist_ok=True)
    if stage == "smoke":
        rows = [row for row in rows if row[1] == (
            plan["smoke_cases"][row[0]]["index"] if args.generated else 0
        )]
    base = json.loads(Path("configs/baseline.json").read_text())
    model = (BASE / "model.path").read_text().strip()
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    eos = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")})
    assert all(t in tokenizer.all_special_ids for t in eos)
    width = plan["beam_width"]
    lengths = {name: benchmark[name]["max_output_tokens"] for name in plan["benchmarks"]}
    if stage == "smoke":
        lengths = {name: plan["smoke_cases"][name]["steps"] if args.generated else plan["smoke_steps"]
                   for name in plan["benchmarks"]}
    max_len = max(len(ids) + lengths[name] for name, i, task, ids in rows)
    stock = 2 * 2**30
    setup = {
        "stage": stage, "plan": plan, "benchmark": benchmark, "base": base,
        "model": json.loads((BASE / "model.json").read_text()), "eos_token_ids": eos,
        "model_max_len": max_len, "stock_requested_bytes": stock, "output_caps": lengths,
        "tasks": len(rows), "vllm_commit": (BASE / "vllm.commit").read_text().strip(),
        "vllm": __version__, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
    }
    metadata = output / "setup.json"
    if metadata.exists():
        old = json.loads(metadata.read_text())
        assert all(old[key] == value for key, value in setup.items()), "Run config differs from saved cases"
    (output / "packages.lock").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True,
    ))
    (output / "gpu.txt").write_text(subprocess.check_output(["nvidia-smi", "-q"], text=True))
    llm = LLM(model=model, dtype=base["dtype"], seed=base["seed"], max_model_len=max_len,
              tensor_parallel_size=1, max_num_seqs=width, max_num_batched_tokens=4096,
              enforce_eager=True, enable_sleep_mode=True, block_size=base["quest_page_tokens"],
              worker_extension_cls="check_vllm_quest.QuestProbeWorker", kv_cache_memory_bytes=stock)
    [before] = llm.collective_rpc("aisys_free_memory")
    llm.sleep(level=0, mode="wait")
    llm.release_kv_cache_memory()
    try:
        [after] = llm.collective_rpc("aisys_free_memory")
        assert after > before
        write_json(metadata, {**setup, "stock_released_bytes": after - before})
        for name, i, task, ids in rows:
            folder = output / name
            folder.mkdir(exist_ok=True)
            if args.generated:
                tags = ("a", "b", "c") if stage == "smoke" else ("c",)
            elif stage == "smoke":
                tags = ("a", "a2", "a3", "b")
            else:
                tags = ("a", "b") if i % 2 == 0 else ("b", "a")
            observed = {}
            for variant in tags:
                path = folder / f"{i:02d}-{variant}.json"
                config = dict(base, beam_width=width, n_best=width, decode_steps=lengths[name],
                              prefix_tokens=len(ids), eos_token_ids=eos,
                              measure_memory=True, measure_residency=True, audit_selection=True,
                              audit_values=stage == "smoke", shared_prefix=variant in {"b", "c"})
                if args.generated:
                    config["share_generated"] = variant == "c"
                if path.exists():
                    case = json.loads(path.read_text())
                    assert case["task"] == task and case["config"] == config
                    observed[variant] = case
                    continue
                start = time.monotonic()
                print(f"Start {name} {path.stem} {task['id']}", flush=True)
                [result] = llm.collective_rpc("aisys_run_quest", timeout=600, args=(ids.tolist(), config, True))
                for candidate in result["candidates"]:
                    candidate["response"] = tokenizer.decode(candidate["token_ids"], skip_special_tokens=True)
                elapsed = time.monotonic() - start
                case = {"task": task, "config": config, "wall_seconds": elapsed, **result}
                write_json(path, case)
                observed[variant] = case
                print(f"Finished {name} {path.stem} in {elapsed:.1f}s", flush=True)
            comparisons = [("a", tag) for tag in tags if tag != "a"]
            if args.generated:
                if stage == "full":
                    for variant in ("a", "b"):
                        baseline_path = Path(plan["reference_run"]) / name / f"{i:02d}-{variant}.json"
                        reference = json.loads(baseline_path.read_text())
                        cfg = dict(observed["c"]["config"], shared_prefix=variant == "b")
                        del cfg["share_generated"]
                        assert reference["task"] == task and reference["config"] == cfg
                        observed[variant] = reference
                    comparisons = [("a", "c"), ("b", "c")]
                else:
                    comparisons.append(("b", "c"))
                    promotions = sum(row["promoted_generated_pages"] for row in observed["c"]["trace"])
                    assert promotions >= plan["smoke_cases"][name]["min_promoted_pages"], promotions
            for reference, other in comparisons:
                same = parity(observed[reference], observed[other], numerical=stage == "smoke")
                write_json(folder / f"{i:02d}-{reference}-vs-{other}.json", same)
                if stage == "smoke":
                    assert same == {"same_winner": True, "same_candidates": True,
                                    "max_candidate_score_error": 0, "same_prefill_logits": True,
                                    "first_decode_difference": None}, (name, other, same)
    finally:
        llm.wake_up(tags=["kv_cache", "scheduling"])


if __name__ == "__main__":
    run()
