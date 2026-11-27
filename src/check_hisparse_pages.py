"""Exercise native vLLM HiSparse residency using Quest-selected historical rows."""
import argparse
import json
from pathlib import Path

import torch
from quest_scores import estimate, page_bounds

RUN = Path("runs/baseline")
SETTINGS = json.loads(Path("configs/baseline.json").read_text())


def bind_transfer(args, host, storage, hot_ids, host_ids, block, topk_rows, width):
    device = storage.device
    beams, hot_pages = hot_ids.shape
    hot_size = hot_pages * block
    request_ids = torch.arange(beams, dtype=torch.int32, device=device)
    valid = torch.tensor([beams], dtype=torch.int32, device=device)
    if args.standalone:
        library = (RUN / "hisparse-probe.path").read_text().strip()
        torch.ops.load_library(library)
        ops = torch.ops.aisys_hisparse
        hot = storage.view(host.dtype).view(-1, block, width)
        host_rows = host.view(-1, width)
        indices = torch.empty((beams, topk_rows), dtype=torch.int32, device=device)
        keys = torch.full((beams, hot_size), -1, dtype=torch.int32, device=device)
        lru = torch.arange(hot_size, device=device).short().repeat(beams, 1)
        src_rows, dst_rows = torch.empty_like(indices), torch.empty_like(indices)
        counts = torch.empty_like(request_ids)

        def transfer(logical):
            ops.hisparse_resolve_residency(
                host_rows, hot, hot_ids, logical, indices, keys, lru, request_ids,
                hot_size, topk_rows, None, None, block, request_ids, host_ids,
                block, None, src_rows, dst_rows, counts, None, 0, valid,
            )
            ops.hisparse_gather_compact(host_rows, hot, src_rows, dst_rows, counts)
            return indices, counts

        return transfer, hot, "upstream kernels with standalone PyTorch bindings"

    import vllm
    from vllm import _custom_ops  # Load the registered CUDA cache operators.
    from vllm.v1.hisparse.runtime import (
        HiSparseCacheHandle,
        HiSparseRuntime,
        ResolvedHiSparseConfig,
    )

    runtime = HiSparseRuntime(
        ResolvedHiSparseConfig(top_k=topk_rows, device_buffer_size=hot_size,
                               max_union_rows=topk_rows),
        max_num_reqs=beams, row_width=width, kv_dtype=host.dtype, device=device,
    )
    runtime.bind_hot_cache(storage, byte_offset=0, block_stride=block * width * host.element_size(),
                           num_blocks=beams * hot_pages + 1, block_size=block, block_table=hot_ids)
    runtime.bind_source_cache(host)
    runtime.request_state_indices = request_ids.clone()
    resident = HiSparseCacheHandle(runtime)

    def transfer(logical):
        runtime.begin_forward()
        physical = runtime.swap_in(
            resident=resident, req_id_per_token=request_ids, block_table=host_ids,
            logical_topk_indices=logical, block_size=block, num_valid_rows=valid,
        )
        return physical, runtime.index_group.shared_topk.swap_counts

    transfer.runtime = runtime
    return transfer, runtime.hot.attention_cache, f"vLLM {vllm.__version__} HiSparseRuntime"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--standalone", action="store_true")
    args = parser.parse_args()
    seed = SETTINGS["seed"]
    beams = SETTINGS["beam_width"]
    block = SETTINGS["quest_page_tokens"]
    historical_budget = SETTINGS["quest_page_budget_per_query_head"] - 1
    pages = SETTINGS["prefix_tokens"] // block
    hot_pages = SETTINGS["nominal_hot_pages_per_beam_layer"]
    kv_heads, head_dim, q_heads = 8, 128, 32
    width = 2 * kv_heads * head_dim
    dtype = torch.bfloat16
    rng = torch.Generator().manual_seed(seed)

    # One layer with historical K/V on the host. Block zero is reserved.
    if args.real:
        fixture = torch.load(RUN / "qwen-first-layer-kv.pt", map_location="cpu", weights_only=True)
        packed = torch.stack((fixture["key"], fixture["value"]), dim=2)[0].permute(2, 1, 0, 3)
        host = torch.empty((pages + 1, block, width), dtype=dtype, pin_memory=True)
        host[1:].copy_(packed.reshape(pages, block, width))
        query = fixture["query"].cuda()
    else:
        host = torch.randn((pages + 1, block, width), generator=rng, dtype=dtype).pin_memory()
        query = torch.randn((beams, q_heads, 1, head_dim), generator=rng, dtype=dtype).cuda()
    keys = host[1:].view(1, pages * block, 2, kv_heads, head_dim)[:, :, 0].transpose(1, 2)
    low, high = (bound.cuda() for bound in page_bounds(keys, block))
    kv_head = torch.arange(q_heads, device="cuda") // (q_heads // kv_heads)
    scores = estimate(query, low, high, kv_head)
    all_head_pages = scores.argsort(descending=True, stable=True)[..., :historical_budget]
    if args.real:
        assert torch.equal(all_head_pages.cpu(), fixture["selected"]), "Quest selection changed"
    union_pages = [row.unique() for row in all_head_pages]
    union_sizes = [len(row) for row in union_pages]
    kv_head_union = [
        [len(group.unique()) for group in row.view(kv_heads, q_heads // kv_heads, -1)]
        for row in all_head_pages
    ]

    selection = {
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "config": SETTINGS,
        "input": "Qwen3-4B first layer" if args.real else "one synthetic BF16 Qwen3-4B layer",
        "historical_pages": pages,
        "historical_selected_per_query_head": historical_budget,
        "historical_page_union_all_query_heads_per_beam": union_sizes,
        "historical_page_union_by_kv_head_per_beam": kv_head_union,
    }
    print("Historical page union per beam:", union_sizes, flush=True)
    if args.score_only:
        (RUN / "quest-page-union.json").write_text(json.dumps(selection, indent=2) + "\n")
        return

    if args.real:
        # One native request row can accept a single top-k list. Union the
        # head selections for transport; attention can still use its own mask.
        selected = torch.nn.utils.rnn.pad_sequence(union_pages, batch_first=True, padding_value=-1)
        hot_pages = max(union_sizes)
    else:
        selected = all_head_pages[:, 0]
    tokens = selected[..., None] * block + torch.arange(block, device="cuda")
    logical = tokens.masked_fill(selected[..., None] < 0, -1).flatten(1).int()
    topk_rows = logical.shape[1]
    row_bytes = width * dtype.itemsize
    block_bytes = block * row_bytes
    total_hot_blocks = beams * hot_pages + 1
    storage = torch.zeros(total_hot_blocks * block_bytes, dtype=torch.int8, device="cuda")
    hot_ids = torch.arange(1, total_hot_blocks, dtype=torch.int32, device="cuda").view(beams, hot_pages)
    host_ids = torch.arange(1, pages + 1, dtype=torch.int32, device="cuda").repeat(beams, 1)
    transfer, hot, implementation = bind_transfer(
        args, host, storage, hot_ids, host_ids, block, topk_rows, width,
    )
    valid_rows = (logical >= 0).cpu()
    expected = host.view(-1, width)[block + logical.cpu()[valid_rows].long()]
    required_copies = valid_rows.sum(1).tolist()
    runs = []
    for name in ("cold", "repeat"):
        physical, counters = transfer(logical)
        torch.cuda.synchronize()
        copies = counters.cpu().tolist()
        observed = hot.view(-1, width)[physical[valid_rows.cuda()].long()].cpu()
        assert torch.equal(observed, expected), name
        assert copies == (required_copies if name == "cold" else [0] * beams), copies
        runs.append({"pass": name, "copied_rows_per_beam": copies,
                     "host_to_gpu_bytes": sum(copies) * row_bytes, "bitwise_kv": True})
        print(runs[-1], flush=True)
    suffix = "-standalone" if args.standalone else ""
    fixture_name = "-qwen" if args.real else ""
    filename = f"hisparse{fixture_name}-pages{suffix}.json"
    (RUN / filename).write_text(json.dumps({
        **selection, "implementation": implementation,
        "copy_check_query_heads_per_beam": q_heads if args.real else 1,
        "hot_pages_per_beam": hot_pages,
        "selected_page_ids_per_beam": selected.cpu().tolist(), "passes": runs,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
