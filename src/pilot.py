import argparse
import json
import random
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, DynamicLayer
from transformers.integrations.sdpa_attention import sdpa_attention_forward

import matched_design
from beam_candidates import expand_beams
from quest_scores import estimate, page_bounds


SETUP = Path("runs/setup")


def snapshot(name):
    return Path((SETUP / f"{name}.path").read_text().strip())


class BranchLayer(DynamicLayer):
    """Keep the root prefix once and concatenate it for the current layer only."""

    def __init__(self, root, parents=None, rows=None):
        super().__init__()
        self.prefix_keys, self.prefix_values = root.keys, root.values
        if parents is not None:
            self.keys = parents.keys.index_select(0, rows)
            self.values = parents.values.index_select(0, rows)
            self.is_initialized = True

    def update(self, key_states, value_states, cache_kwargs=None):
        keys, values = super().update(key_states, value_states, cache_kwargs)
        batch = keys.shape[0]
        return (
            torch.cat((self.prefix_keys.expand(batch, -1, -1, -1), keys), dim=-2),
            torch.cat((self.prefix_values.expand(batch, -1, -1, -1), values), dim=-2),
        )

    def get_seq_length(self):
        return self.prefix_keys.shape[-2] + super().get_seq_length()

    def get_mask_sizes(self, cache_position):
        return self.get_seq_length() + cache_position.shape[0], 0


class QuestAttention:
    def __init__(self, root, settings):
        self.prefix = root.layers[0].keys.shape[-2]
        self.size = settings["page_size"]
        self.budget = settings["page_budget"]
        self.dense_layers = settings["dense_layers"]
        self.bounds = [page_bounds(layer.keys, self.size) for layer in root.layers]
        self.pages = []

    def __call__(self, layer, query, key, value, attention_mask, **kwargs):
        if layer.layer_idx < self.dense_layers:
            return sdpa_attention_forward(layer, query, key, value, attention_mask, **kwargs)
        tail_page = (key.shape[-2] - 1) // self.size
        batch, heads, _, _ = query.shape
        kv_head = torch.arange(heads, device=query.device) // layer.num_key_value_groups
        low, high = self.bounds[layer.layer_idx]
        if tail_page > self.prefix // self.size:
            suffix_low, suffix_high = page_bounds(key[..., self.prefix:tail_page * self.size, :], self.size)
            low = torch.cat((low.expand(batch, -1, -1, -1), suffix_low), dim=-2)
            high = torch.cat((high.expand(batch, -1, -1, -1), suffix_high), dim=-2)

        scores = estimate(query, low, high, kv_head)
        # Stable page-index tie break for quantized equal scores.
        top = scores.argsort(dim=-1, descending=True, stable=True)[..., :self.budget - 1]
        tail = torch.full((*top.shape[:-1], 1), tail_page, device=query.device, dtype=top.dtype)
        self.pages.append(torch.cat((top, tail), dim=-1))
        offsets = torch.arange(self.size, device=query.device)
        tokens = (top[..., None] * self.size + offsets).flatten(-2)
        tail_tokens = torch.arange(tail_page * self.size, key.shape[-2], device=query.device)
        tokens = torch.cat((tokens, tail_tokens.expand(batch, heads, -1)), dim=-1)
        batch_idx = torch.arange(batch, device=query.device)[:, None, None]
        selected_k = key[batch_idx, kv_head[None, :, None], tokens]
        selected_v = value[batch_idx, kv_head[None, :, None], tokens]
        output = F.scaled_dot_product_attention(query, selected_k, selected_v, scale=kwargs.get("scaling"))
        return output.transpose(1, 2).contiguous(), None


def prompt_tokens(tokenizer, document, question, target):
    def render(context):
        content = f"Background document:\n{context}\n\nSolve this math problem step by step.\n{question.strip()}"
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True
        )

    document_ids = tokenizer.encode(document, add_special_tokens=False)
    lower = max(0, target - 512)
    upper = min(len(document_ids), target + 128)
    while lower <= upper:
        middle = (lower + upper) // 2
        tokens = render(tokenizer.decode(document_ids[:middle], clean_up_tokenization_spaces=False))
        if len(tokens) == target:
            return tokens
        if len(tokens) < target:
            lower = middle + 1
        else:
            upper = middle - 1
    return None


def inputs(tokenizer, settings):
    table = pq.read_table(sorted(snapshot("gsm8k").glob("main/train-*.parquet")))
    with ZipFile(snapshot("longbench") / "data.zip") as archive:
        subsets = {}
        for name in ("narrativeqa", "gov_report"):
            member = next(path for path in archive.namelist() if path.endswith(f"/{name}.jsonl"))
            subsets[name] = [json.loads(line) for line in archive.read(member).splitlines()]
    rng = random.Random(settings["seed"])
    questions = rng.sample(range(len(table)), settings["samples"])
    documents = [
        (subset, index, docs[index])
        for subset, docs in subsets.items()
        for index in rng.sample(range(len(docs)), len(docs))
    ]
    used_context = set()
    for row in questions:
        question = table["question"][row].as_py()
        for subset, index, doc in documents:
            context = doc["context"]
            if context in used_context:
                continue
            tokens = prompt_tokens(tokenizer, context, question, settings["prefix_tokens"])
            if tokens is not None:
                used_context.add(context)
                yield row, f"{subset}:{doc.get('_id', index)}", tokens
                break
        else:
            raise RuntimeError(f"Could not construct a {settings['prefix_tokens']}-token prompt for row {row}")


def device_ids(ids):
    return torch.tensor(ids, dtype=torch.long, device="cuda")


def select_winner(active, finished):
    entries = [*finished, *((score, path) for score, path, _, _ in active)]
    return max(entries, key=lambda entry: entry[0] / len(entry[1]))


def beam_search(model, tokens, settings, sparse, matched=False):
    model.config._attn_implementation = "sdpa"
    input_ids = device_ids([tokens])
    first = model(input_ids, use_cache=True, logits_to_keep=1)
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    width = settings["beam_width"]
    finished = []
    active = expand_beams([()], [0.0], first.logits[:, -1].float(), width, eos, finished)
    if matched:
        active = active[:5]
    root = first.past_key_values
    previous = None
    records, page_batches = [], []
    if sparse:
        backend = QuestAttention(root, settings)
        AttentionInterface.register("aisys_quest", backend)
        model.config._attn_implementation = "aisys_quest"

    for depth in range(1, settings["decode_steps"] + 1):
        if not active:
            break
        scores, paths, parents, newest = zip(*active)
        rows = device_ids(parents)
        layers = [
            BranchLayer(layer, None if previous is None else previous.layers[i], rows)
            for i, layer in enumerate(root.layers)
        ]
        if sparse:
            backend.pages.clear()
        step = model(device_ids(newest).unsqueeze(1), past_key_values=Cache(layers=layers),
                     use_cache=True, logits_to_keep=1)
        if sparse:
            selections = torch.stack(backend.pages, dim=1).cpu().numpy().astype(np.uint16)
            page_batches.append(selections)
        records.extend({"depth": depth, "path": path, "score": score} for path, score in zip(paths, scores))
        if depth < settings["decode_steps"]:
            logits = step.logits[:, -1].float()
            next_active = (matched_design.advance(active, logits, eos) if matched else
                           expand_beams(paths, scores, logits, width, eos, finished))
            if not next_active:
                break
            active = next_active
        previous = step.past_key_values
    winner = select_winner(active, finished)
    model.config._attn_implementation = "sdpa"
    if sparse:
        AttentionInterface.register("aisys_quest", sdpa_attention_forward)
        return records, np.concatenate(page_batches, axis=0), winner
    return records, None, winner


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("runs/pilot"))
    args = parser.parse_args()
    settings = json.loads(Path("configs/pilot.json").read_text())
    if args.matched:
        settings.update(decode_steps=5, design="matched")
    tokenizer = AutoTokenizer.from_pretrained(snapshot("model"), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot("model"), dtype=getattr(torch, settings["dtype"]), attn_implementation="sdpa", local_files_only=True,
        device_map="cuda",
    ).eval()
    if args.smoke:
        short = tokenizer.encode("Solve step by step: What is 16 plus 27?")
        config = {**settings, "beam_width": 4, "decode_steps": 4}
        _, _, (_, actual) = beam_search(model, short, config, sparse=False)
        expected = model.generate(device_ids([short]), num_beams=4, max_new_tokens=4,
                                  do_sample=False)[0, len(short):].tolist()
        if list(actual) != expected:
            raise AssertionError(f"Beam smoke mismatch: {actual} vs {expected}")
        print("Model forward and Transformers beam parity:", expected, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for index, (row, document, tokens) in enumerate(inputs(tokenizer, settings)):
        base = args.output / f"prompt-{index:02}"
        if base.with_suffix(".json").exists() and base.with_suffix(".npz").exists():
            continue
        started = time.monotonic()
        records, pages, winner = beam_search(model, tokens, settings, sparse=True, matched=args.matched)
        np.savez_compressed(base.with_suffix(".npz"), pages=pages)
        base.with_suffix(".json").write_text(json.dumps({
            "gsm8k_row": row, "longbench_id": document, "prompt_tokens": tokens,
            "kv_heads": model.config.num_key_value_heads, "head_dim": model.config.head_dim,
            "settings": settings, "records": records, "winner": winner,
        }))
        print(f"{index + 1}/{settings['samples']} prompt={row} rows={len(records)} seconds={time.monotonic() - started:.1f} "
              f"peak_alloc_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)
        if args.smoke:
            break


if __name__ == "__main__":
    main()
