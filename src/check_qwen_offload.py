"""Functional reference for a persistent beam group using vLLM HiSparse kernels."""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AttentionInterface, AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, DynamicLayer
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from baseline_inputs import long_prompt
from pilot import BranchLayer, QuestAttention, expand_beams
from quest_offload import QuestOffload

RUN = Path("runs/baseline")
SETTINGS = json.loads(Path("configs/baseline.json").read_text())


class SuffixLayer(DynamicLayer):
    def __init__(self, prefix, previous=None, parents=None):
        super().__init__()
        self.prefix = prefix
        if previous is not None:
            self.keys = previous.keys.index_select(0, parents)
            self.values = previous.values.index_select(0, parents)
            self.is_initialized = True

    def get_seq_length(self):
        return self.prefix + super().get_seq_length()

    def get_mask_sizes(self, cache_position):
        return self.get_seq_length() + cache_position.shape[0], 0


def decode(model, ids, offload, kv_head_pages=False):
    first = model(torch.tensor([ids], device="cuda"), use_cache=True, logits_to_keep=1)
    beams = SETTINGS["beam_width"]
    block = SETTINGS["quest_page_tokens"]
    active = expand_beams([()], [0.0], first.logits[:, -1].float(), beams, set(), [])
    root = first.past_key_values
    if offload:
        query_per_kv = model.config.num_attention_heads // model.config.num_key_value_heads
        backend = QuestOffload.from_cache(root, beams, block, SETTINGS["quest_page_budget_per_query_head"],
                               kv_head_pages, query_per_kv)
        root = None
    else:
        backend = QuestAttention(root, {"page_size": block,
                                        "page_budget": SETTINGS["quest_page_budget_per_query_head"],
                                        "dense_layers": 0})
    del first
    AttentionInterface.register("aisys_hisparse_reference", backend)
    model.config._attn_implementation = "aisys_hisparse_reference"
    previous = None
    trace = []
    started = time.perf_counter()
    for depth in range(1, SETTINGS["decode_steps"] + 1):
        scores, paths, parents, latest = zip(*active)
        rows = torch.tensor(parents, device="cuda")
        if offload:
            prior = [None] * len(backend.layers) if previous is None else previous.layers
            layers = [SuffixLayer(len(ids), layer, rows) for layer in prior]
            backend.steps.clear()
        else:
            layers = [BranchLayer(layer, None if previous is None else previous.layers[index], rows)
                      for index, layer in enumerate(root.layers)]
            backend.pages.clear()
        result = model(torch.tensor(latest, device="cuda").unsqueeze(1), past_key_values=Cache(layers=layers),
                       use_cache=True, logits_to_keep=1)
        previous = result.past_key_values
        assert torch.isfinite(result.logits).all()
        row = {"step": depth, "paths": paths, "scores": scores}
        if offload:
            counts = torch.stack([copies for copies, _ in backend.steps]).cpu()
            union = torch.stack([pages for _, pages in backend.steps]).cpu()
            assert (counts <= union * block).all()
            if depth == 1:
                assert torch.equal(counts, union * block)
            row.update(selected_prefix_pages=int(union.sum()),
                       host_to_gpu_bytes=int(counts.sum()) * backend.layers[0].row_bytes)
            print(depth, row["host_to_gpu_bytes"], flush=True)
        trace.append(row)
        if depth < SETTINGS["decode_steps"]:
            active = expand_beams(paths, scores, result.logits[:, -1].float(), beams, set(), [])

    metrics = {"seconds_for_decode": time.perf_counter() - started}
    if offload:
        metrics.update(
            gpu_hot_bytes=sum(layer.hot_bytes for layer in backend.layers),
            cpu_prefix_bytes=sum(layer.host_bytes for layer in backend.layers),
            implementation=backend.layers[0].implementation,
            storage_granularity="KV head" if kv_head_pages else "all KV heads",
            hot_pages_per_request_group=backend.layers[0].hot_pages,
        )
    model.config._attn_implementation = "sdpa"
    AttentionInterface.register("aisys_hisparse_reference", sdpa_attention_forward)
    return trace, metrics


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-fixture", type=Path)
    parser.add_argument("--kv-head-pages", action="store_true")
    args = parser.parse_args()
    path = args.random_fixture or (RUN / "model.path").read_text().strip()
    torch.manual_seed(SETTINGS["seed"])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ids, doc = long_prompt(tokenizer, SETTINGS["prefix_tokens"])
    if args.random_fixture:
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        config.num_hidden_layers = 2
        config.layer_types = config.layer_types[:2]
        model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa").to("cuda", torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True, device_map="cuda",
        )
    model.eval()
    trace, metrics = decode(model, ids, offload=True, kv_head_pages=args.kv_head_pages)
    cuda_peak_bytes = torch.cuda.max_memory_allocated()
    torch.cuda.empty_cache()
    expected, _ = decode(model, ids, offload=False)
    scores = torch.tensor([row["scores"] for row in trace], dtype=torch.float64)
    scores_expected = torch.tensor([row["scores"] for row in expected], dtype=torch.float64)
    same_paths = [row["paths"] == other["paths"] for row, other in zip(trace, expected)]
    max_score_error = (scores - scores_expected).abs().max().item()
    assert all(same_paths) and max_score_error <= 1e-4, (same_paths, max_score_error)
    print("Quest GPU-only beam parity", sum(same_paths), max_score_error, flush=True)
    output = {
        "config": SETTINGS,
        "model": "two random Qwen-shaped layers" if args.random_fixture else json.loads((RUN / "model.json").read_text()),
        "dataset": json.loads(Path("runs/setup/longbench.json").read_text()), "document": doc,
        "engine": "Transformers reference",
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "cuda_peak_bytes": cuda_peak_bytes, **metrics,
        "identical_beam_steps": sum(same_paths),
        "max_cumulative_logprob_error": max_score_error, "trace": trace,
    }
    filename = "qwen-offload-random.json" if args.random_fixture else "qwen-offload-reference.json"
    if args.kv_head_pages:
        filename = filename.replace(".json", "-kv-head.json")
    (RUN / filename).write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
