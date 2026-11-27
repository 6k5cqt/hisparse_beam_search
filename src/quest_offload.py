"""Quest selection over beam suffixes and head-grouped historical KV."""
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from check_hisparse_pages import bind_transfer
from quest_scores import estimate, page_bounds


class OffloadedLayer:
    def __init__(self, layer, block, beams, kv_per_group, hot_pages_limit, standalone=True,
                 *, shared_prefix=False):
        self.low, self.high = page_bounds(layer.keys, block)
        self.prefix = layer.keys.shape[-2]
        self.pages = self.prefix // block
        kv_heads, head_dim = layer.keys.shape[1], layer.keys.shape[-1]
        self.groups = kv_heads // kv_per_group
        self.shared_prefix = shared_prefix
        self.cache_copies = 1 if shared_prefix else beams
        if shared_prefix and not 1 <= self.pages <= 512:
            raise ValueError("Shared prefix currently requires 1–512 aligned prefix pages")
        self.hot_pages = self.pages if shared_prefix else min(self.pages, hot_pages_limit)
        row_width = 2 * kv_per_group * head_dim
        self.row_bytes = row_width * layer.keys.element_size()
        packed = torch.stack((layer.keys[0], layer.values[0]), dim=0)
        packed = packed.view(2, self.groups, kv_per_group, self.prefix, head_dim)
        packed = packed.permute(1, 3, 0, 2, 4)
        host = torch.empty((self.groups * self.pages + 1, block, row_width),
                           dtype=layer.keys.dtype, pin_memory=True)
        host[1:].view_as(packed).copy_(packed)
        requests = self.cache_copies * self.groups
        count = requests * self.hot_pages + 1
        storage = torch.empty(count * block * self.row_bytes, dtype=torch.int8, device="cuda")
        hot_ids = torch.arange(1, count, device="cuda", dtype=torch.int32).view(requests, self.hot_pages)
        host_ids = torch.arange(1, self.groups * self.pages + 1, device="cuda", dtype=torch.int32)
        host_ids = host_ids.view(self.groups, self.pages).repeat(self.cache_copies, 1)
        self.transfer, hot, self.implementation = bind_transfer(
            SimpleNamespace(standalone=standalone), host, storage, hot_ids, host_ids,
            block, self.hot_pages * block, row_width,
        )
        self.hot = hot.view(-1, 2, kv_per_group, head_dim)
        self.hot_bytes = storage.numel()
        self.host_bytes = host.numel() * host.element_size()

    def fetch(self, selected, block, kv_heads):
        beams, query_heads = selected.shape[:2]
        device = selected.device
        offsets = torch.arange(block, device=device)
        rows = beams * self.groups
        selection = selected.reshape(rows, -1)
        union = torch.zeros((rows, self.pages + 1), dtype=torch.bool, device=device)
        union.scatter_(1, selection.clamp(max=self.pages), True)
        if self.shared_prefix:
            # One native residency request per KV head. The hot region can
            # hold the entire prefix, so no active beam can lose a selected row.
            union = union.view(beams, self.groups, -1).any(dim=0)
            rows = self.groups
        pages = torch.arange(self.pages, device=device)
        ranked = torch.where(union[:, :-1], pages, self.pages)
        requested = ranked.topk(self.hot_pages, dim=-1, largest=False).values
        logical = requested[..., None] * block + offsets
        logical = logical.masked_fill(requested[..., None] == self.pages, -1).flatten(1).int()
        physical, copies = self.transfer(logical)
        if hasattr(self, "transfer_metrics"):
            group = self.transfer.runtime.index_group
            sources = group.shared_topk.swap_host_physical_rows
            positions = torch.arange(sources.shape[1], device=device)
            destinations = group.shared_topk.swap_device_physical_rows
            valid = (positions < copies[:, None]) & (destinations >= 0)
            valid_sources = torch.where(valid, sources, 0)
            seen = torch.zeros(self.host_bytes // self.row_bytes, dtype=torch.bool, device=device)
            seen.scatter_(0, valid_sources.flatten().long(), True)
            occupied = group.device_global_indices >= 0
            occupied_rows = occupied.sum()
            distinct_copies = seen[1:].sum()
            duplicate_resident = occupied_rows.new_zeros(())
            if self.measure_residency:
                resident_ids = group.device_global_indices.masked_fill(~occupied, 0)
                seen.zero_()
                seen.scatter_(0, resident_ids.flatten().long(), True)
                duplicate_resident = occupied_rows - seen[1:].sum()
            self.transfer_metrics.append(torch.stack((
                valid.sum(), distinct_copies, occupied_rows, duplicate_resident,
            )) * self.row_bytes)
        present = torch.full((rows, self.prefix + 1), -1, dtype=torch.int32, device=device)
        present.scatter_(1, logical.masked_fill(logical < 0, self.prefix).long(), physical)
        tokens = (selected[..., None] * block + offsets).flatten(-2)
        row = torch.arange(query_heads, device=device)[None, :, None] // (query_heads // self.groups)
        if not self.shared_prefix:
            row = row + torch.arange(beams, device=device)[:, None, None] * self.groups
        indices = present[row, tokens.clamp(max=self.prefix)].clamp_min(0).long()
        heads = kv_heads[None, :, None] % self.hot.shape[2]
        return (
            tokens, self.hot[indices, 0, heads], self.hot[indices, 1, heads],
            copies.view(self.cache_copies, self.groups).sum(dim=-1),
            union[:, :-1].sum(dim=-1).view(self.cache_copies, self.groups).sum(dim=-1),
        )


class QuestOffload:
    def __init__(self, layers, block, budget, record_pages=False):
        self.layers = layers
        self.block = block
        self.budget = budget
        self.steps = []
        self.page_ids = [] if record_pages else None
        self.overlap = None

    def prepare_overlap(self, paths, prefix_pages, block):
        self.overlap = []
        self.prefix_pages = prefix_pages
        past_full = (len(paths[0]) - 1) // block
        suffix_ids = {}
        suffix_by_beam = []
        for path in paths:
            row = []
            for p in range(1, past_full + 1):
                ancestors = path[:p * block]
                row.append(suffix_ids.setdefault(ancestors, len(suffix_ids)))
            suffix_by_beam.append(row)
        self.suffix_ids = torch.tensor(suffix_by_beam, dtype=torch.long, device="cuda")
        self.suffix_id_count = len(suffix_ids)

    def record_overlap(self, selected, query_per_kv):
        beams, query_heads, _ = selected.shape
        kv_heads = query_heads // query_per_kv
        prefix = self.prefix_pages
        width = prefix + self.suffix_ids.shape[1]
        union = torch.zeros((beams, kv_heads, width), dtype=torch.int32, device=selected.device)
        union.scatter_(2, selected.reshape(beams, kv_heads, -1), 1)
        prefix_counts = union[..., :prefix].sum(0).flatten()
        suffix_counts = union.new_zeros((kv_heads, self.suffix_id_count))
        idx = self.suffix_ids[:, None].expand(-1, kv_heads, -1).transpose(0, 1).flatten(1)
        suffix = union[..., prefix:].transpose(0, 1).flatten(1)
        suffix_counts.scatter_add_(1, idx, suffix)
        groups = []
        for counts in (prefix_counts, suffix_counts.flatten()):
            hist = union.new_zeros(beams + 1)
            hist.scatter_add_(0, counts.long(), hist.new_ones(counts.shape))
            groups.append(hist)
        self.overlap.append(torch.stack(groups))

    @classmethod
    def from_cache(cls, root, beam_width, block, budget, kv_head_pages, query_per_kv):
        kv_per_group = 1 if kv_head_pages else root.layers[0].keys.shape[1]
        max_hot = (budget - 1) * query_per_kv if kv_head_pages else root.layers[0].keys.shape[-2] // block
        layers = [OffloadedLayer(layer, block, beam_width, kv_per_group, max_hot) for layer in root.layers]
        return cls(layers, block, budget)

    def __call__(self, layer, query, key, value, attention_mask, **kwargs):
        return self.attend(layer.layer_idx, query, key, value, layer.num_key_value_groups,
                           kwargs.get("scaling"))

    def attend(self, layer_index, query, key, value, query_per_kv, scale, shared_suffix=None):
        prefix = self.layers[layer_index]
        beams, q_heads = query.shape[:2]
        device = query.device
        kv_heads = torch.arange(q_heads, device=device) // query_per_kv
        low, high = prefix.low, prefix.high
        private_full = (key.shape[-2] - 1) // self.block
        shared_tokens = shared_suffix[0].shape[-2] if shared_suffix is not None else 0
        past_full = shared_tokens // self.block + private_full
        if past_full:
            lows = [low.expand(beams, -1, -1, -1)]
            highs = [high.expand(beams, -1, -1, -1)]
            if shared_suffix is not None:
                shared_low, shared_high = page_bounds(shared_suffix[0], self.block)
                lows.append(shared_low.expand(beams, -1, -1, -1))
                highs.append(shared_high.expand(beams, -1, -1, -1))
            if private_full:
                private_low, private_high = page_bounds(key[..., :private_full * self.block, :], self.block)
                lows.append(private_low)
                highs.append(private_high)
            low, high = torch.cat(lows, dim=-2), torch.cat(highs, dim=-2)
        selected = estimate(query, low, high, kv_heads).argsort(descending=True, stable=True)[..., :self.budget - 1]
        if self.overlap is not None:
            self.record_overlap(selected, query_per_kv)
        if self.page_ids is not None:
            tail = torch.full_like(selected[..., :1], prefix.prefix // self.block + past_full)
            self.page_ids.append(torch.cat((selected, tail), dim=-1))
        tokens, selected_k, selected_v, copies, prefix_pages = prefix.fetch(selected, self.block, kv_heads)
        private_start = prefix.prefix + shared_tokens
        heads = kv_heads[None, :, None]
        if shared_suffix is not None:
            in_shared = ((tokens >= prefix.prefix) & (tokens < private_start))[..., None]
            offset = (tokens - prefix.prefix).clamp(0, shared_tokens - 1)
            shared_k, shared_v = shared_suffix
            selected_k = torch.where(in_shared, shared_k[0, heads, offset], selected_k)
            selected_v = torch.where(in_shared, shared_v[0, heads, offset], selected_v)
        if private_full:
            from_private = (tokens >= private_start)[..., None]
            rows = torch.arange(beams, device=device)[:, None, None]
            offset = (tokens - private_start).clamp_min(0)
            selected_k = torch.where(from_private, key[rows, heads, offset], selected_k)
            selected_v = torch.where(from_private, value[rows, heads, offset], selected_v)
        tail_start = private_full * self.block
        selected_k = torch.cat((selected_k, key[:, kv_heads, tail_start:]), dim=-2)
        selected_v = torch.cat((selected_v, value[:, kv_heads, tail_start:]), dim=-2)
        output = F.scaled_dot_product_attention(query, selected_k, selected_v, scale=scale)
        self.steps.append((copies, prefix_pages))
        return output.transpose(1, 2).contiguous(), None
