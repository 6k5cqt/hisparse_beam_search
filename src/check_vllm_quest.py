"""Run eager persistent-beam Quest + HiSparse inside a vLLM model worker."""
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from vllm import LLM, __version__ as vllm_version
from vllm.forward_context import set_forward_context

from baseline_inputs import long_prompt
from beam_candidates import expand_beams
from quest_offload import OffloadedLayer, QuestOffload
from quest_scores import page_bounds

RUN = Path("runs/baseline")


class ResidentLayer:
    def __init__(self, layer, block):
        self.keys, self.values = layer.keys, layer.values
        self.prefix = self.keys.shape[-2]
        self.low, self.high = page_bounds(self.keys, block)

    def fetch(self, selected, block, kv_heads):
        offsets = torch.arange(block, device=selected.device)
        tokens = (selected[..., None] * block + offsets).flatten(-2)
        historical = tokens.clamp(max=self.prefix - 1)
        heads = kv_heads[None, :, None]
        return tokens, self.keys[0, heads, historical], self.values[0, heads, historical], None, None


class BeamAttention:
    def __init__(self, qwen_layers, prefix, config, sparse_offload):
        self.prefix = prefix
        self.width = config["beam_width"]
        self.page = config["quest_page_tokens"]
        self.budget = config["quest_page_budget_per_query_head"]
        self.offload = sparse_offload
        self.shared_prefix = config.get("shared_prefix", False)
        self.share_generated = config.get("share_generated", False)
        if self.share_generated and not self.shared_prefix:
            raise ValueError("Generated-page sharing requires a shared input prefix")
        self.shared_generated_tokens = 0
        self.audit_values = config.get("audit_values", False)
        self.audit_selection = config.get("audit_selection", False)
        if self.shared_prefix and (not sparse_offload or prefix % self.page or prefix // self.page > 512):
            raise ValueError("Shared prefix requires an offloaded, aligned prefix of at most 512 pages")
        self.attention_outputs = []
        self.prefilling = True
        self.measure_memory = config.get("measure_memory", False)
        self.measure_residency = config.get("measure_residency", False)
        self.transfer_metrics = []
        self.history = []
        self.suffixes = [None] * len(qwen_layers)
        self.shared_suffixes = [None] * len(qwen_layers)
        self.ops = QuestOffload(self.history, self.page, self.budget,
                                record_pages=not self.measure_memory or self.audit_selection)
        self.modules = [layer.self_attn.attn for layer in qwen_layers]
        self.forwards = [module.forward for module in self.modules]

    def install(self):
        for index, module in enumerate(self.modules):
            module.forward = self.forward_for(index, module)

    def restore(self):
        for module, original in zip(self.modules, self.forwards):
            module.forward = original

    def prepare_generated_sharing(self, paths, parents):
        # The currently decoded page remains private even if its tokens match.
        # Promotion uses already computed KV from a surviving parent's path.
        first_split = next((i for i, step in enumerate(zip(*paths)) if len(set(step)) > 1),
                           len(paths[0]))
        shareable = min(first_split, len(paths[0]) - 1) // self.page * self.page
        assert shareable >= self.shared_generated_tokens
        self.promote_tokens = shareable - self.shared_generated_tokens
        self.shared_generated_tokens = shareable
        self.anchor = parents[0]

    def promote(self, index, previous):
        count = self.promote_tokens
        assert previous is not None and count <= previous[0].shape[-2]
        chosen = tuple(t[self.anchor:self.anchor + 1, :, :count, :] for t in previous)
        shared = self.shared_suffixes[index]
        if shared is None:
            shared = tuple(t.clone(memory_format=torch.contiguous_format) for t in chosen)
        else:
            shared = tuple(torch.cat((left, right), dim=-2) for left, right in zip(shared, chosen))
        self.shared_suffixes[index] = shared
        return tuple(t[..., count:, :] for t in previous)

    def forward_for(self, index, module):
        def forward(q, k, v):
            q = q.reshape(1, q.shape[0], module.num_heads, module.head_size).transpose(1, 2)
            k = k.reshape(1, k.shape[0], module.num_kv_heads, module.head_size).transpose(1, 2)
            v = v.reshape(1, v.shape[0], module.num_kv_heads, module.head_size).transpose(1, 2)
            q_per_kv = module.num_heads // module.num_kv_heads
            if self.prefilling:
                assert q.shape[2] == self.prefix and index == len(self.history)
                result = F.scaled_dot_product_attention(q, k, v, scale=module.impl.scale,
                                                       is_causal=True, enable_gqa=True)
                layer = SimpleNamespace(keys=k, values=v)
                if self.offload:
                    saved = OffloadedLayer(layer, self.page, self.width, 1,
                                           (self.budget - 1) * q_per_kv, standalone=False,
                                           shared_prefix=self.shared_prefix)
                    if self.measure_memory:
                        saved.transfer_metrics = self.transfer_metrics
                        saved.measure_residency = self.measure_residency
                else:
                    saved = ResidentLayer(layer, self.page)
                self.history.append(saved)
                return result.transpose(1, 2).reshape(q.shape[2], -1)
            q, k, v = (tensor.transpose(0, 2) for tensor in (q, k, v))
            previous = self.suffixes[index]
            if self.share_generated and self.promote_tokens:
                previous = self.promote(index, previous)
            if previous is not None:
                old_k, old_v = (tensor.index_select(0, self.parents) for tensor in previous)
                k, v = torch.cat((old_k, k), dim=-2), torch.cat((old_v, v), dim=-2)
            self.suffixes[index] = k, v
            result, _ = self.ops.attend(index, q, k, v, q_per_kv, module.impl.scale,
                                        shared_suffix=self.shared_suffixes[index])
            if self.audit_values:
                self.attention_outputs.append(result)
            return result.reshape(q.shape[0], -1)

        return forward


def worker_free_memory(worker):
    torch.cuda.synchronize()
    return int(torch.cuda.mem_get_info()[0])


def tensor_digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def run_worker(worker, ids, config, offload):
    if config.get("measure_memory"):
        gc.collect()
    model = worker.get_model()
    width = config["beam_width"]
    steps = config["decode_steps"]
    eos = set(config.get("eos_token_ids", ()))
    finished = []
    n_best = config.get("n_best", 1)
    assert 1 <= n_best <= width and (n_best == 1 or eos)
    attention = BeamAttention(model.model.layers, len(ids), config, offload)
    idle_free = worker_free_memory(worker)
    idle_allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    attention.install()
    trace = []
    saved_pages = []
    selection_trace = []
    layer_transfer_trace = []
    record_overlap = config.get("measure_selection_overlap", False)
    assert not record_overlap or (attention.measure_memory and offload)
    try:
        positions = torch.arange(len(ids), device="cuda")
        with set_forward_context(None, worker.vllm_config, num_tokens=len(ids)):
            hidden = model(torch.tensor(ids, device="cuda"), positions)
            logits = model.compute_logits(hidden[-1:]).float()
        del hidden
        assert len(attention.history) == len(attention.modules)
        prefill_digest = tensor_digest(logits) if attention.audit_values else None
        active = expand_beams([()], [0.0], logits, width, eos, finished)
        ranked = None
        attention.prefilling = False
        for step in range(1, steps + 1):
            if finished:
                completed = sorted(finished, key=lambda beam: beam[0], reverse=True)
                if not active or (len(completed) >= n_best and completed[n_best - 1][0] >= active[0][0]):
                    ranked = completed[:n_best]
                    break
            scores, paths, parents, tokens = zip(*active)
            attention.parents = torch.tensor(parents, device="cuda")
            if attention.share_generated:
                attention.prepare_generated_sharing(paths, parents)
            if record_overlap:
                attention.ops.prepare_overlap(paths, len(ids) // attention.page, attention.page)
            attention.ops.steps.clear()
            attention.transfer_metrics.clear()
            attention.attention_outputs.clear()
            if attention.ops.page_ids is not None:
                attention.ops.page_ids.clear()
            positions = torch.full((width,), len(ids) + step - 1, device="cuda")
            with set_forward_context(None, worker.vllm_config, num_tokens=width):
                hidden = model(torch.tensor(tokens, device="cuda"), positions)
                logits = model.compute_logits(hidden).float()
            assert torch.isfinite(logits).all()
            if attention.measure_memory:
                layer_transfers = torch.stack(attention.transfer_metrics)
                transferred, distinct, occupied, duplicate_resident = layer_transfers.sum(0).tolist()
                if record_overlap:
                    selection_trace.append(torch.stack(attention.ops.overlap).cpu().tolist())
                    layer_transfer_trace.append(layer_transfers.cpu().tolist())
                suffix = sum(t.numel() * t.element_size()
                             for layer in attention.suffixes for t in layer)
                shared_suffix = sum(
                    t.numel() * t.element_size() for layer in attention.shared_suffixes
                    if layer is not None for t in layer
                ) if attention.share_generated else 0
                row = {
                    "step": step,
                    "host_to_gpu_bytes": transferred,
                    "duplicate_host_to_gpu_bytes": transferred - distinct,
                    "gpu_hot_occupied_bytes": occupied,
                    "gpu_suffix_bytes": suffix + shared_suffix,
                }
                if attention.share_generated:
                    row["gpu_shared_suffix_bytes"] = shared_suffix
                    row["shared_generated_pages"] = attention.shared_generated_tokens // attention.page
                    row["promoted_generated_pages"] = attention.promote_tokens // attention.page
                if attention.measure_residency:
                    row["gpu_hot_duplicate_bytes"] = duplicate_resident
                    assert 0 <= duplicate_resident <= occupied
                    assert width > 1 or duplicate_resident == 0
                assert 0 <= distinct <= transferred <= occupied
                assert width > 1 or distinct == transferred
                if step == 1:
                    assert transferred == occupied
            else:
                page_ids = torch.stack(attention.ops.page_ids).cpu().numpy().astype("<u2")
                row = {"step": step, "scores": scores, "paths": paths,
                       "selected_pages_sha256": hashlib.sha256(page_ids.tobytes()).hexdigest()}
                if offload:
                    saved_pages.append(page_ids)
            if offload and not attention.measure_memory:
                copies, selected = (torch.stack(group).sum().item() for group in zip(*attention.ops.steps))
                assert copies <= selected * attention.page
                if step == 1:
                    assert copies == selected * attention.page
                row["host_to_gpu_bytes"] = int(copies * attention.history[0].row_bytes)
                row["selected_head_pages"] = int(selected)
            if attention.audit_selection:
                row["selected_pages_sha256"] = tensor_digest(torch.stack(attention.ops.page_ids))
                row["active_tokens"] = tokens
                row["active_parents"] = parents
            if attention.audit_values:
                row["attention_sha256"] = tensor_digest(torch.stack(attention.attention_outputs))
                row["logits_sha256"] = tensor_digest(logits)
            trace.append(row)
            if step < steps:
                active = expand_beams(paths, scores, logits, width, eos, finished)
        if eos and ranked is None:
            ranked = sorted([*finished, *((a[0], a[1]) for a in active)],
                            key=lambda beam: beam[0], reverse=True)[:n_best]
        report = {"trace": trace, "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "cuda_idle_free_bytes": idle_free,
                  "cuda_idle_allocated_bytes": idle_allocated}
        if prefill_digest is not None:
            report["prefill_logits_sha256"] = prefill_digest
        if record_overlap:
            report["selection_multiplicity_histograms"] = selection_trace
            report["layer_transfer_counts_bytes"] = layer_transfer_trace
        if ranked is not None:
            candidates = []
            for score, tokens in ranked:
                ended = tokens[-1] in eos
                candidates.append({"score": score, "token_ids": tokens[:-1] if ended else tokens,
                                   "ended_with_eos": ended})
            report["winner"] = candidates[0]
            if config.get("n_best") is not None:
                report["candidates"] = candidates
        if attention.measure_memory:
            report["gpu_quest_index_bytes"] = sum(
                t.numel() * t.element_size() for layer in attention.history for t in (layer.low, layer.high)
            )
            report["gpu_hot_reserved_bytes"] = sum(layer.hot_bytes for layer in attention.history)
            report["cpu_kv_bytes"] = sum(layer.host_bytes - layer.row_bytes * attention.page
                                         for layer in attention.history)
            report["cpu_kv_reserved_bytes"] = sum(layer.host_bytes for layer in attention.history)
            report["gpu_resolver_metadata_bytes"] = sum(
                t.numel() * t.element_size()
                for layer in attention.history
                for runtime in (layer.transfer.runtime,)
                for obj in (runtime, runtime.index_group, runtime.index_group.shared_topk)
                for t in vars(obj).values()
                if isinstance(t, torch.Tensor) and t.is_cuda and t is not runtime.hot_backing
            ) + sum(layer.groups * layer.cache_copies * layer.pages * torch.int32.itemsize
                    for layer in attention.history)
            report["vllm_scheduler_events"] = {"preemptions": 0, "recomputations": 0}
            for row in trace:
                row["logical_kv_bytes"] = (width * report["cpu_kv_bytes"] + row["gpu_suffix_bytes"]
                                           + (width - 1) * row.get("gpu_shared_suffix_bytes", 0))
                row["gpu_kv_bytes"] = row["gpu_hot_occupied_bytes"] + row["gpu_suffix_bytes"]
        elif offload:
            pages_path = RUN / "vllm-quest-page-ids.npz"
            np.savez_compressed(pages_path, ids=np.stack(saved_pages))
            report["page_trace"] = {
                "file": pages_path.name,
                "axis_order": ["step", "layer", "beam", "query_head", "page_rank"],
                "shape": [len(saved_pages), *saved_pages[0].shape],
                "last_rank_is_tail": True,
            }
            report["gpu_hot_bytes"] = sum(layer.hot_bytes for layer in attention.history)
            report["pinned_prefix_bytes"] = sum(layer.host_bytes for layer in attention.history)
            report["hot_pages_per_beam_per_kv_head"] = attention.history[0].hot_pages
        return report
    finally:
        attention.restore()


class QuestProbeWorker:
    def aisys_free_memory(self):
        return worker_free_memory(self)

    def aisys_run_quest(self, ids, config, offload):
        return run_worker(self, ids, config, offload)


def main():
    config = json.loads(Path("configs/baseline.json").read_text())
    model = (RUN / "model.path").read_text().strip()
    llm = LLM(model=model, dtype=config["dtype"], seed=config["seed"],
              max_model_len=config["prefix_tokens"] + 256, tensor_parallel_size=1,
              max_num_seqs=config["beam_width"], enforce_eager=True,
              enable_sleep_mode=True, worker_extension_cls="check_vllm_quest.QuestProbeWorker",
              block_size=config["quest_page_tokens"], kv_cache_memory_bytes=2**31)
    ids, document = long_prompt(llm.get_tokenizer(), config["prefix_tokens"])
    [before] = llm.collective_rpc("aisys_free_memory")
    llm.sleep(level=0, mode="wait")
    llm.release_kv_cache_memory()
    try:
        [after] = llm.collective_rpc("aisys_free_memory")
        assert after > before, (before, after)
        [offload] = llm.collective_rpc("aisys_run_quest", timeout=180, args=(ids, config, True))
        [resident] = llm.collective_rpc("aisys_run_quest", timeout=180, args=(ids, config, False))
    finally:
        llm.wake_up(tags=["kv_cache", "scheduling"])
    comparisons = list(zip(offload["trace"], resident["trace"], strict=True))
    identical = sum(a["paths"] == b["paths"] for a, b in comparisons)
    same_pages = sum(left["selected_pages_sha256"] == right["selected_pages_sha256"]
                     for left, right in comparisons)
    score_error = max(abs(a - b) for left, right in comparisons
                      for a, b in zip(left["scores"], right["scores"], strict=True))
    assert identical == same_pages == config["decode_steps"], (identical, same_pages)
    assert score_error <= 1e-4, score_error
    result = {
        "config": config, "document": document, "vllm": vllm_version,
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "model": json.loads((RUN / "model.json").read_text()),
        "data": json.loads(Path("runs/setup/longbench.json").read_text()),
        "runner": "vLLM Qwen worker with a persistent offline beam driver",
        "physical_stock_cache_released_bytes": after - before,
        "identical_beam_steps": identical, "identical_page_selection_steps": same_pages,
        "max_cumulative_logprob_error": score_error,
        "offload": offload, "resident": resident,
    }
    (RUN / "vllm-quest-integration.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Complete", identical, same_pages, score_error, offload["gpu_hot_bytes"], after - before, flush=True)


if __name__ == "__main__":
    main()
