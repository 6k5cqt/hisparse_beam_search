"""Measure persistent KV and actual HiSparse transfers across context lengths."""
import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from vllm import LLM, __version__ as vllm_version

RUN = Path("runs/context-memory")
BASE = Path("runs/baseline")
PLAN = Path("configs/context-memory.json")


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def prepare(plan, model):
    dataset = hf_hub_download(plan["dataset"], "data.json", repo_type="dataset",
                              revision=plan["dataset_revision"], local_files_only=True)
    records = json.loads(Path(dataset).read_bytes())
    pool = sorted((r for r in records if r["domain"].lower() == plan["domain"].lower()),
                  key=lambda r: r["_id"])
    random.Random(plan["seed"]).shuffle(pool)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    lengths = sorted({length for length, _ in plan["conditions"]})
    prefix = encode("Read the document and answer the multiple-choice question.\n\nDocument:\n")
    prompts = {str(length): [] for length in lengths}
    selected = []
    for record in pool:
        context = encode(record["context"])
        if len(context) < max(lengths):
            continue
        options = "\n".join(f"{letter}. {record['choice_' + letter]}" for letter in "ABCD")
        suffix = encode(f"\n\nQuestion: {record['question']}\n{options}\nAnswer:")
        i = len(selected)
        selected.append({"id": record["_id"], "domain": record["domain"],
                         "sub_domain": record["sub_domain"], "document_tokens": len(context),
                         "answer": record["answer"], "prompt_sha256": {}})
        for length in lengths:
            keep = length - len(prefix) - len(suffix)
            assert keep > 0
            ids = np.asarray(prefix + context[:keep] + suffix, dtype="<i4")
            assert len(ids) == length
            prompts[str(length)].append(ids)
            selected[i]["prompt_sha256"][str(length)] = hashlib.sha256(ids.tobytes()).hexdigest()
        if len(selected) == plan["documents"]:
            break
    assert len(selected) == plan["documents"], (len(pool), len(selected))
    np.savez(RUN / "prompts.npz", **{length: np.stack(ids) for length, ids in prompts.items()})
    write_json(RUN / "documents.json", selected)
    del records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    model = (BASE / "model.path").read_text().strip()
    RUN.mkdir(exist_ok=True)
    if args.prepare:
        prepare(plan, model)
        return

    baseline = json.loads(Path("configs/baseline.json").read_text())
    conditions = plan["conditions"]
    steps = plan["decode_steps"]
    output = RUN / ("smoke" if args.smoke else "cases")
    output.mkdir(exist_ok=True)
    documents = json.loads((RUN / "documents.json").read_text())
    if args.smoke:
        conditions = [conditions[0]]
        documents = documents[:1]
        steps = 8
    max_len = max(length for length, _ in conditions) + steps
    max_width = max(width for _, width in conditions)
    stock_bytes = 5 * 2**30
    setup = {
        "baseline": baseline, "plan": plan, "executed_conditions": conditions,
        "executed_documents": len(documents), "executed_steps": steps,
        "model": json.loads((BASE / "model.json").read_text()),
        "upstream_vllm_commit": (BASE / "vllm.commit").read_text().strip(),
        "vllm": vllm_version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "stock_cache_requested_bytes": stock_bytes,
        "max_model_len": max_len, "max_num_seqs": max_width,
    }
    metadata = output / "setup.json"
    if metadata.exists():
        previous = json.loads(metadata.read_text())
        old_core = {k: previous[k] for k in setup}
        if old_core != setup:
            raise RuntimeError(f"Setup differs from existing results in {output}")
    (output / "packages.lock").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True,
    ))
    (output / "gpu.txt").write_text(subprocess.check_output(["nvidia-smi", "-q"], text=True))
    llm = LLM(model=model, dtype=baseline["dtype"], seed=plan["seed"],
              max_model_len=max_len, tensor_parallel_size=1, max_num_seqs=max_width,
              max_num_batched_tokens=4096, enforce_eager=True, enable_sleep_mode=True,
              worker_extension_cls="check_vllm_quest.QuestProbeWorker",
              block_size=baseline["quest_page_tokens"], kv_cache_memory_bytes=stock_bytes)
    [before] = llm.collective_rpc("aisys_free_memory")
    llm.sleep(level=0, mode="wait")
    llm.release_kv_cache_memory()
    try:
        [after] = llm.collective_rpc("aisys_free_memory")
        assert after > before
        setup["physical_stock_cache_released_bytes"] = after - before
        write_json(metadata, setup)
        with np.load(RUN / "prompts.npz") as prompts:
            for length, width in conditions:
                config = dict(baseline, prefix_tokens=length, beam_width=width,
                              decode_steps=steps, measure_memory=True)
                for i, doc in enumerate(documents):
                    target = output / f"{length:05d}-w{width}-{i:02d}.json"
                    if target.exists():
                        continue
                    raw_ids = prompts[str(length)][i]
                    assert hashlib.sha256(raw_ids.tobytes()).hexdigest() == doc["prompt_sha256"][str(length)]
                    started = time.monotonic()
                    print(f"Start {target.stem} {doc['id']}", flush=True)
                    [result] = llm.collective_rpc("aisys_run_quest", timeout=600,
                                                  args=(raw_ids.tolist(), config, True))
                    elapsed = time.monotonic() - started
                    write_json(target, {"document": doc, "config": config,
                                        "wall_seconds": elapsed, **result})
                    print(f"Finished {target.stem} in {elapsed:.1f}s", flush=True)
    finally:
        llm.wake_up(tags=["kv_cache", "scheduling"])


if __name__ == "__main__":
    main()
