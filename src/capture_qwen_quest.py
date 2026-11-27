"""Capture real Qwen GQA queries across all layers for the first five beams."""
import json
from pathlib import Path

import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from baseline_inputs import long_prompt
from pilot import BranchLayer
from quest_scores import estimate, page_bounds

RUN = Path("runs/baseline")
SETTINGS = json.loads(Path("configs/baseline.json").read_text())


@torch.inference_mode()
def main():
    model_path = (RUN / "model.path").read_text().strip()
    torch.manual_seed(SETTINGS["seed"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, device_map="cuda",
    ).eval()
    prefix, doc = long_prompt(tokenizer, SETTINGS["prefix_tokens"])
    width = SETTINGS["beam_width"]
    page = SETTINGS["quest_page_tokens"]
    count = SETTINGS["quest_page_budget_per_query_head"] - 1
    first = model(torch.tensor([prefix], device="cuda"), use_cache=True, logits_to_keep=1)
    candidates = first.logits[0, -1].float().argsort(descending=True, stable=True)[:width]
    root = first.past_key_values
    selections = []

    def inspect(layer, query, key, value, attention_mask, **kwargs):
        root_layer = root.layers[layer.layer_idx]
        heads = torch.arange(query.shape[1], device="cuda") // layer.num_key_value_groups
        bounds = page_bounds(root_layer.keys, page)
        selected = estimate(query, *bounds, heads).argsort(descending=True, stable=True)[..., :count]
        unions = [int(row.unique().numel()) for row in selected]
        per_kv = [[int(group.unique().numel()) for group in row.unflatten(0, (-1, layer.num_key_value_groups))]
                  for row in selected]
        selections.append({"layer": layer.layer_idx, "pages_all_heads": unions, "pages_per_kv_head": per_kv})
        if layer.layer_idx == 0:
            torch.save({"key": root_layer.keys.cpu(), "value": root_layer.values.cpu(),
                        "query": query.cpu(), "selected": selected.cpu()}, RUN / "qwen-first-layer-kv.pt")
        return sdpa_attention_forward(layer, query, key, value, attention_mask, **kwargs)

    AttentionInterface.register("aisys_qwen_capture", inspect)
    model.config._attn_implementation = "aisys_qwen_capture"
    model(candidates.unsqueeze(1), past_key_values=Cache(layers=[BranchLayer(layer) for layer in root.layers]),
          use_cache=True, logits_to_keep=1)
    assert len(selections) == model.config.num_hidden_layers
    union = [value for layer in selections for value in layer["pages_all_heads"]]
    grouped = [value for layer in selections for row in layer["pages_per_kv_head"] for value in row]
    record = {
        "config": SETTINGS, "model": json.loads((RUN / "model.json").read_text()),
        "data": json.loads(Path("runs/setup/longbench.json").read_text()), "document": doc,
        "first_beam_tokens": candidates.cpu().tolist(), "layers": selections,
        "all_head_union_min": min(union), "all_head_union_max": max(union),
        "all_head_union_exceeds_128": sum(value > 128 for value in union),
        "per_kv_head_union_min": min(grouped), "per_kv_head_union_max": max(grouped),
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
    }
    (RUN / "qwen-page-union.json").write_text(json.dumps(record, indent=2) + "\n")
    print("layer-beam cases", len(union), "all-head union", min(union), max(union),
          "over 128", record["all_head_union_exceeds_128"], "per KV head", min(grouped), max(grouped))


if __name__ == "__main__":
    main()
