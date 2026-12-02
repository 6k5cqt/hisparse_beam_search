"""Paired step beam search with cumulative likelihood or cached self evaluation.

Quality pilot only: candidates run serially using one Quest/HiSparse hot buffer.
The generator prefix is prefilled once per document. Evaluator suffixes are
temporary branches; immutable generator KV snapshots are restored after scoring.
No ground truth enters the worker or search.
"""
import argparse
import gc
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, __version__ as vllm_version
from vllm.forward_context import set_forward_context

from beam_longbench import prediction
from check_vllm_quest import BeamAttention, tensor_digest, worker_free_memory
from context_memory import BASE, write_json

RUN = Path("runs/self-eval-longbench")
PLAN = Path("configs/self-eval-longbench.json")


def rank(node, method):
    if method == "self_eval":
        return sum(node["log_rewards"]) / len(node["log_rewards"])
    return node["logprob"]


class SearchWorker:
    def aisys_free_memory(self):
        return worker_free_memory(self)

    @torch.inference_mode()
    def aisys_search(self, ids, config, plan, evaluator_ids, yes_id, no_id, doc_seed, smoke):
        model = self.get_model()
        attention = BeamAttention(model.model.layers, len(ids),
                                  dict(config, measure_memory=False), True)
        attention.ops.page_ids = None
        attention.install()
        eos = set(config["eos_token_ids"])
        tokenizer = AutoTokenizer.from_pretrained(
            (BASE / "model.path").read_text().strip(), local_files_only=True)
        generated = evaluated = 0
        eval_seconds = 0.0
        audit = {}
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        try:
            with set_forward_context(None, self.vllm_config, num_tokens=len(ids)):
                hidden = model(torch.tensor(ids, device="cuda"),
                               torch.arange(len(ids), device="cuda"))
                root_logits = model.compute_logits(hidden[-1:]).float()[0]
            del hidden
            attention.prefilling = False
            attention.parents = torch.zeros(1, dtype=torch.long, device="cuda")
            root = dict(tokens=(), logprob=0.0, rewards=[], log_rewards=[], done=False,
                        state=[None] * len(attention.modules), logits=root_logits)

            def forward_token(token, offset, phase):
                nonlocal generated, evaluated
                attention.ops.steps.clear()
                attention.transfer_metrics.clear()
                with set_forward_context(None, self.vllm_config, num_tokens=1):
                    h = model(torch.tensor([token], device="cuda"),
                              torch.tensor([len(ids) + offset], device="cuda"))
                    logits = model.compute_logits(h).float()[0]
                if phase == "generation":
                    generated += 1
                else:
                    evaluated += 1
                return logits

            def draw(logits, rng, greedy):
                if greedy:
                    return int(logits.argmax())
                scaled = logits / plan["temperature"]
                probs = scaled.softmax(-1)
                ordered, indices = probs.sort(descending=True)
                remove = ordered.cumsum(-1) - ordered > plan["top_p"]
                ordered = ordered.masked_fill(remove, 0)
                return int(indices[torch.multinomial(ordered, 1, generator=rng)])

            def expand(parent, depth, child, force_greedy=False):
                attention.suffixes = list(parent["state"])
                tokens = list(parent["tokens"])
                logits = parent["logits"]
                score = parent["logprob"]
                seed_bytes = json.dumps([doc_seed, depth, child, tokens]).encode()
                seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8], "little") % (2**63 - 1)
                rng = torch.Generator(device="cuda").manual_seed(seed)
                chunk = []
                done = False
                reason = "token_cap"
                for _ in range(min(plan["max_step_tokens"], plan["max_output_tokens"] - len(tokens))):
                    token = draw(logits, rng, force_greedy or child == 0)
                    score += float(logits.log_softmax(-1)[token])
                    if token in eos:
                        done, reason = True, "eos"
                        break
                    tokens.append(token)
                    chunk.append(token)
                    logits = forward_token(token, len(tokens) - 1, "generation")
                    text = tokenizer.decode(chunk, skip_special_tokens=True)
                    if not force_greedy and len(chunk) >= plan["min_step_tokens"]:
                        if "\n" in text or re.search(r'[.!?][\\"\x27)\]]*\s*$', text):
                            reason = "sentence_or_newline"
                            break
                if len(tokens) >= plan["max_output_tokens"]:
                    done, reason = True, "length"
                return dict(tokens=tuple(tokens), logprob=score,
                            rewards=list(parent["rewards"]), log_rewards=list(parent["log_rewards"]), done=done,
                            state=list(attention.suffixes), logits=logits,
                            boundary=reason, parent_tokens=parent["tokens"],
                            step_tokens=len(chunk))

            def evaluate(node):
                nonlocal eval_seconds
                attention.suffixes = list(node["state"])
                before = [None if x is None else tuple(t.shape for t in x)
                          for x in node["state"]]
                t0 = time.monotonic()
                logits = node["logits"]
                for j, token in enumerate(evaluator_ids):
                    logits = forward_token(token, len(node["tokens"]) + j, "evaluation")
                pair = logits[[yes_id, no_id]]
                p = float(pair.softmax(-1)[0])
                log_p_yes = float(-torch.nn.functional.softplus(pair[1] - pair[0]))
                full = logits.softmax(-1)
                yes_mass, no_mass = float(full[yes_id]), float(full[no_id])
                attention.suffixes = list(node["state"])
                assert before == [None if x is None else tuple(t.shape for t in x)
                                  for x in attention.suffixes]
                if smoke and not audit:
                    # Evaluation cannot change the generator continuation, including
                    # when hot-prefix residency changed while scoring.
                    original = tensor_digest(node["logits"])
                    if node["tokens"]:
                        saved = node["state"]
                        attention.suffixes = [
                            tuple(t[..., :-1, :] for t in layer) for layer in saved
                        ]
                        replayed = forward_token(node["tokens"][-1], len(node["tokens"]) - 1, "evaluation")
                        error = float((replayed - node["logits"]).abs().max())
                        assert error <= 1e-4, error
                        attention.suffixes = list(saved)
                    else:
                        error = 0.0
                    audit.update(generator_replay_max_logit_error=error,
                                 original_logits_sha256=original,
                                 evaluation_tokens_excluded_from_generation=True)
                torch.cuda.synchronize()
                eval_seconds += time.monotonic() - t0
                node["rewards"].append(p)
                node["log_rewards"].append(log_p_yes)
                node["yes_no_mass"] = [yes_mass, no_mass]

            outputs = {}
            if smoke:
                node = root
                while not node["done"]:
                    node = expand(node, 0, 0, force_greedy=True)
                outputs["greedy_replay"] = dict(
                    token_ids=node["tokens"], response=tokenizer.decode(node["tokens"], skip_special_tokens=True),
                    ended_with_eos=node["boundary"] == "eos")
            for method in plan["methods"]:
                method_start = time.monotonic()
                count_before = (generated, evaluated, eval_seconds)
                live, history = [root], []
                depth = 0
                while not all(n["done"] for n in live):
                    pool = []
                    for parent in live:
                        if parent["done"]:
                            pool.append(parent)
                            continue
                        branches = plan["initial_candidates"] if depth == 0 else plan["branches_per_parent"]
                        for child in range(branches):
                            node = expand(parent, depth, child)
                            if method == "self_eval" and (node["step_tokens"] or not node["rewards"]):
                                evaluate(node)
                            pool.append(node)
                    unique = {}
                    for node in pool:
                        key = (node["tokens"], node["done"])
                        if key not in unique or rank(node, method) > rank(unique[key], method):
                            unique[key] = node
                    pool = sorted(unique.values(), key=lambda n: (-rank(n, method), n["tokens"]))
                    live = pool[:plan["beam_width"]]
                    history.append(dict(depth=depth, candidates=[
                        dict(token_ids=n["tokens"], response=tokenizer.decode(n["tokens"], skip_special_tokens=True),
                             logprob=n["logprob"], p_yes=n["rewards"], log_p_yes=n["log_rewards"], score=rank(n, method),
                             done=n["done"], boundary=n.get("boundary"), step_tokens=n.get("step_tokens"),
                             yes_no_mass=n.get("yes_no_mass"), selected=j < len(live))
                        for j, n in enumerate(pool)]))
                    depth += 1
                    print(f"Round {method} {depth}: live={len(live)}, finished={sum(n['done'] for n in live)}", flush=True)
                    assert depth <= plan["max_output_tokens"] + 1
                winner = live[0]
                torch.cuda.synchronize()
                outputs[method] = dict(
                    token_ids=winner["tokens"], response=tokenizer.decode(winner["tokens"], skip_special_tokens=True),
                    log_p_yes=winner["log_rewards"], score=rank(winner, method), ended_with_eos=winner["boundary"] == "eos",
                    generation_forward_tokens=generated-count_before[0],
                    evaluation_forward_tokens=evaluated-count_before[1],
                    evaluation_seconds=eval_seconds-count_before[2],
                    wall_seconds=time.monotonic()-method_start, rounds=depth, history=history)
                print(f"Search {method}: rounds={depth}, generated={generated-count_before[0]}, "
                      f"evaluated={evaluated-count_before[1]}, seconds={time.monotonic()-method_start:.1f}", flush=True)
                del live, pool, unique
                attention.suffixes = list(root["state"])
                gc.collect()
            return dict(methods=outputs, audit=audit, wall_seconds=time.monotonic()-started,
                        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        physical_execution="serial candidates; one shared residency buffer",
                        gpu_hot_reserved_bytes=sum(layer.hot_bytes for layer in attention.history))
        finally:
            attention.restore()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    model = (BASE / "model.path").read_text().strip()
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    # Scores must retain distinctions even when displayed P(Yes) rounds to 1.
    margins = torch.tensor([20.0, 21.0])
    stable = -torch.nn.functional.softplus(-margins)
    assert stable[0] < stable[1] < 0
    assert margins.sigmoid().tolist() == [1.0, 1.0]
    token_ids = {}
    for word in ("Yes", "No"):
        encoded = tokenizer.encode(word, add_special_tokens=False)
        assert len(encoded) == 1, (word, encoded)
        token_ids[word] = encoded[0]
    evaluator = ("<|im_end|>\n<|im_start|>user\n" + plan["evaluation_prompt"] +
                 "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    evaluator_ids = tokenizer.encode(evaluator, add_special_tokens=False)
    tasks = json.loads(Path("runs/beam-longbench/documents.json").read_text())
    prompts = np.load("runs/beam-longbench/prompts.npy", allow_pickle=False)
    output = RUN / ("smoke" if args.smoke else "cases")
    output.mkdir(parents=True, exist_ok=True)
    count = 1 if args.smoke else args.limit or len(tasks)
    baseline = json.loads(Path("configs/baseline.json").read_text())
    eos = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")})
    setup = dict(plan=plan, model=json.loads((BASE / "model.json").read_text()),
                 upstream_vllm_commit=(BASE / "vllm.commit").read_text().strip(),
                 vllm=vllm_version, torch=torch.__version__, cuda=torch.version.cuda,
                 gpu=torch.cuda.get_device_name(), evaluator_prompt=evaluator,
                 evaluator_token_ids=evaluator_ids, label_token_ids=token_ids,
                 original_prompts="runs/beam-longbench/prompts.npy",
                 code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 max_model_len=plan["input_tokens"]+plan["max_output_tokens"]+len(evaluator_ids)+16)
    metadata = output / "setup.json"
    if metadata.exists():
        assert json.loads(metadata.read_text()) == setup, "Existing results have a different setup"
    write_json(metadata, setup)
    (output / "source.py").write_bytes(Path(__file__).read_bytes())
    (output / "plan.json").write_bytes(PLAN.read_bytes())
    (output / "packages.lock").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    (output / "gpu.txt").write_text(subprocess.check_output(["nvidia-smi", "-q"], text=True))
    llm = LLM(model=model, dtype=baseline["dtype"], seed=plan["seed"],
              max_model_len=setup["max_model_len"], tensor_parallel_size=1, max_num_seqs=1,
              max_num_batched_tokens=4096, enforce_eager=True, enable_sleep_mode=True,
              worker_extension_cls="self_eval_longbench.SearchWorker",
              block_size=baseline["quest_page_tokens"], kv_cache_memory_bytes=3*2**30)
    llm.sleep(level=0, mode="wait")
    llm.release_kv_cache_memory()
    try:
        for i, task in enumerate(tasks[:count]):
            target = output / f"{i:02d}.json"
            if target.exists():
                continue
            ids = prompts[i]
            assert len(ids) == plan["input_tokens"]
            assert hashlib.sha256(ids.tobytes()).hexdigest() == task["prompt_sha256"]
            config = dict(baseline, beam_width=1, measure_memory=True, measure_residency=False,
                          eos_token_ids=eos)
            print(f"Start document {i:02d} {task['id']}", flush=True)
            [result] = llm.collective_rpc("aisys_search", timeout=3600,
                args=(ids.tolist(), config, plan, evaluator_ids, token_ids["Yes"],
                      token_ids["No"], plan["seed"]+i, args.smoke))
            for method, row in result["methods"].items():
                row["prediction"] = prediction(row["response"])
                row["correct"] = row["prediction"] == task["answer"]
                print(f"Document {i:02d} {method}: prediction={row['prediction']}, "
                      f"correct={row['correct']}", flush=True)
            if args.smoke:
                old = json.loads(Path("runs/beam-longbench/cases/00-w1.json").read_text())
                replay = result["methods"]["greedy_replay"]
                assert replay["token_ids"] == old["winner"]["token_ids"], "Greedy baseline changed"
                result["audit"]["greedy_matches_existing_baseline"] = True
                a = result["methods"]["step_logprob"]["history"][0]["candidates"]
                b = result["methods"]["self_eval"]["history"][0]["candidates"]
                assert {tuple(x["token_ids"]) for x in a} == {tuple(x["token_ids"]) for x in b}
                result["audit"]["initial_candidate_sets_match"] = True
            write_json(target, dict(document=task, setup_sha256=hashlib.sha256(
                (output / "setup.json").read_bytes()).hexdigest(), **result))
    finally:
        llm.wake_up(tags=["kv_cache", "scheduling"])


if __name__ == "__main__":
    main()
