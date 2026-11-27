"""Run paired beam-width comparisons on the existing LongBench v2 cohort."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from vllm import LLM, __version__ as vllm_version

from context_memory import BASE, write_json

RUN = Path("runs/beam-longbench")
PLAN = Path("configs/beam-longbench.json")
PREVIOUS = Path("runs/context-memory")
PLACEHOLDER = "__AISYS_DOCUMENT__"


def prepare(plan, tokenizer):
    path = hf_hub_download(plan["dataset"], "data.json", repo_type="dataset",
                           revision=plan["dataset_revision"], local_files_only=True)
    records = {doc["_id"]: doc for doc in json.loads(Path(path).read_bytes())}
    cohort = json.loads((PREVIOUS / "documents.json").read_text())
    prompts, tasks = [], []
    for row in cohort:
        doc = records[row["id"]]
        assert row["answer"] == doc["answer"]
        choices = "\n".join(f"({letter}) {doc['choice_' + letter].strip()}" for letter in "ABCD")
        message = (
            "Read the document and answer the multiple-choice question using the document.\n\n"
            f"Document:\n{PLACEHOLDER}\n\nQuestion: {doc['question'].strip()}\n{choices}\n\n"
            "Give a brief explanation in at most three sentences. "
            "End with a separate line in the format 'The correct answer is (X).', "
            "where X is A, B, C, or D."
        )
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": message}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        before, after = rendered.split(PLACEHOLDER)
        head, tail = [tokenizer.encode(ch, add_special_tokens=False) for ch in (before, after)]
        keep = plan["input_tokens"] - len(head) - len(tail)
        content = tokenizer.encode(doc["context"], add_special_tokens=False, verbose=False)
        assert 0 < keep <= len(content)
        ids = np.array(head + content[:keep] + tail, dtype="<i4")
        assert len(ids) == plan["input_tokens"]
        prompts.append(ids)
        tasks.append({"id": row["id"], "answer": row["answer"], "difficulty": doc["difficulty"],
                      "sub_domain": doc["sub_domain"], "kept_document_tokens": keep,
                      "prompt_sha256": hashlib.sha256(ids.tobytes()).hexdigest()})
    assert len(tasks) == plan["documents"] == len({task["id"] for task in tasks})
    np.save(RUN / "prompts.npy", np.stack(prompts), allow_pickle=False)
    write_json(RUN / "documents.json", tasks)


def prediction(text):
    answers = re.findall(r"The correct answer is\s*(?:\(([A-D])\)|([A-D])\b)",
                         text.replace("*", ""), flags=re.IGNORECASE)
    if answers:
        return (answers[-1][0] or answers[-1][1]).upper()
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    model = (BASE / "model.path").read_text().strip()
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    RUN.mkdir(exist_ok=True)
    if args.prepare:
        prepare(plan, tokenizer)
        return

    baseline = json.loads(Path("configs/baseline.json").read_text())
    assert plan["seed"] == baseline["seed"]
    assert plan["input_tokens"] % baseline["quest_page_tokens"] == 0
    tasks = json.loads((RUN / "documents.json").read_text())
    prompts = np.load(RUN / "prompts.npy", allow_pickle=False)
    output = RUN / ("smoke" if args.smoke else "cases")
    output.mkdir(exist_ok=True)
    if args.smoke:
        tasks = tasks[:1]
    widths = plan["widths"]
    steps = plan["max_output_tokens"]
    eos = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")})
    assert None not in eos and all(token in tokenizer.all_special_ids for token in eos)
    stock_bytes = 3 * 2**30
    max_len = plan["input_tokens"] + steps
    setup = {
        "baseline": baseline, "plan": plan, "executed_documents": len(tasks),
        "model": json.loads((BASE / "model.json").read_text()), "eos_token_ids": eos,
        "upstream_vllm_commit": (BASE / "vllm.commit").read_text().strip(),
        "vllm": vllm_version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "stock_cache_requested_bytes": stock_bytes,
        "max_model_len": max_len, "max_num_seqs": max(widths), "max_num_batched_tokens": 4096,
    }
    metadata = output / "setup.json"
    if metadata.exists():
        old = json.loads(metadata.read_text())
        assert all(old[key] == value for key, value in setup.items()), "Existing cases use a different setup"
    (output / "packages.lock").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True,
    ))
    (output / "gpu.txt").write_text(subprocess.check_output(["nvidia-smi", "-q"], text=True))
    llm = LLM(model=model, dtype=baseline["dtype"], seed=plan["seed"],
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
        setup["physical_stock_cache_released_bytes"] = after - before
        write_json(metadata, setup)
        for i, doc in enumerate(tasks):
            ids = prompts[i]
            assert hashlib.sha256(ids.tobytes()).hexdigest() == doc["prompt_sha256"]
            for width in widths:
                target = output / f"{i:02d}-w{width}.json"
                if target.exists():
                    continue
                config = dict(baseline, prefix_tokens=len(ids), beam_width=width, decode_steps=steps,
                              measure_memory=True, measure_residency=True, eos_token_ids=eos)
                print(f"Start {target.stem} {doc['id']}", flush=True)
                started = time.monotonic()
                [result] = llm.collective_rpc("aisys_run_quest", timeout=600,
                                             args=(ids.tolist(), config, True))
                elapsed = time.monotonic() - started
                winner = result["winner"]
                response = tokenizer.decode(winner["token_ids"], skip_special_tokens=True)
                pred = prediction(response)
                correct = pred == doc["answer"]
                write_json(target, {"document": doc, "config": config, "prediction": pred,
                                    "response": response, "correct": correct,
                                    "wall_seconds": elapsed, **result})
                print(f"Finished {target.stem} in {elapsed:.1f}s, answer {pred}, "
                      f"correct={correct}, tokens={len(winner['token_ids'])}", flush=True)
    finally:
        llm.wake_up(tags=["kv_cache", "scheduling"])


if __name__ == "__main__":
    main()
