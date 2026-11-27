import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, MistralConfig, MistralForCausalLM

from analyze import analyze
from pilot import beam_search, inputs


@torch.inference_mode()
def main():
    cfg = MistralConfig(
        vocab_size=256, hidden_size=256, intermediate_size=384, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, eos_token_id=2,
        pad_token_id=2, max_position_embeddings=1024, attn_implementation="sdpa",
    )
    torch.manual_seed(42)
    model = MistralForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    settings = {
        **json.loads(Path("configs/pilot.json").read_text()),
        "samples": 1, "prefix_tokens": 64, "page_budget": 3,
    }
    import numpy as np
    tokens = [11] * settings["prefix_tokens"]
    records, pages, _ = beam_search(model, tokens, settings, sparse=True)
    output = Path("runs/check-pipeline")
    output.mkdir(exist_ok=True)
    (output / "prompt-00.json").write_text(json.dumps({
        "settings": settings, "records": records, "kv_heads": cfg.num_key_value_heads,
    }))
    np.savez_compressed(output / "prompt-00.npz", pages=pages)
    analyze(output)
    model_cfg = json.loads(Path("runs/setup/model.json").read_text())
    checkpoint = Path(".cache/checkpoints") / model_cfg["revision"]
    if (checkpoint / "tokenizer.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        settings = json.loads(Path("configs/pilot.json").read_text())
        prompts = [(row, doc, len(ids)) for row, doc, ids in inputs(tokenizer, settings)]
        assert len(prompts) == settings["samples"] and len({doc for _, doc, _ in prompts}) == len(prompts)
        print(f"Built {len(prompts)} distinct {settings['prefix_tokens']}-token prompts.")


if __name__ == "__main__":
    main()
