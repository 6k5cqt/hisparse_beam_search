import json
from pathlib import Path

import torch
import torch.nn.functional as F

import quest.utils as quest
from pilot import estimate, page_bounds


@torch.inference_mode()
def check():
    torch.manual_seed(42)
    device = torch.device("cuda")
    results = {}
    for dtype in (torch.float16,):
        # Upstream stores one KV head per query head. Expand GQA heads at this comparison boundary.
        prefix, page, heads, kv_heads, dim, budget = 8192, 16, 32, 8, 128, 64
        keys = torch.randn((prefix + 1, kv_heads, dim), device=device, dtype=dtype)
        values = torch.randn_like(keys)
        q = torch.randn((1, heads, dim), device=device, dtype=dtype)
        kv_group = torch.arange(heads, device=device) // (heads // kv_heads)
        expanded_k = keys[:, kv_group].contiguous()
        expanded_v = values[:, kv_group].contiguous()
        ctrl = quest.InferenceController(1, heads, dim, page, budget, prefix + page, dtype, device)
        ctrl.prepare_metadata(prefix)
        ctrl.begin_forward(prefix)
        quest.append_kv(expanded_k[:-1], expanded_v[:-1], ctrl, 0)
        ctrl.end_forward()
        ctrl.prepare_metadata(1)
        ctrl.begin_forward(1)
        quest.append_kv(expanded_k[-1:], expanded_v[-1:], ctrl, 0)
        official_scores = quest.decode_estimate(q, ctrl, 0)
        quest.decode_topk(official_scores, ctrl)
        official_ids = ctrl.topk_dindices_buffer.long()
        actual = quest.decode_sparse_attn(q, ctrl, 0, ctrl.topk_dindices_buffer)
        low, high = page_bounds(keys[:-1].transpose(0, 1).unsqueeze(0), page)
        reference_scores = estimate(q.transpose(0, 1).unsqueeze(0), low, high, kv_group).squeeze(0)
        torch.testing.assert_close(official_scores, reference_scores, rtol=0.02, atol=0.08)
        expected_ids = reference_scores.argsort(descending=True, stable=True)[..., :budget - 1]
        official_ref_scores = reference_scores.gather(-1, official_ids)
        selected_ref_scores = reference_scores.gather(-1, expected_ids)
        torch.testing.assert_close(
            official_ref_scores.sort(dim=-1).values, selected_ref_scores.sort(dim=-1).values,
            rtol=0.02, atol=0.08,
        )
        tokens = (official_ids[..., None] * page + torch.arange(page, device=device)).flatten(-2)
        tokens = F.pad(tokens, (0, 1), value=prefix)
        h = torch.arange(heads, device=device)[:, None]
        k, v = expanded_k[tokens, h], expanded_v[tokens, h]
        expected = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0))
        torch.testing.assert_close(actual, expected.squeeze(0).transpose(0, 1), rtol=0.03, atol=0.025)
        intersection = (official_ids[:, :, None] == expected_ids[:, None, :]).any(dim=-1)
        results[str(dtype)] = {
            "max_score_delta": (official_scores - reference_scores).abs().max().item(),
            "page_match_fraction": intersection.float().mean().item(),
            "max_attention_delta": (actual - expected.squeeze(0).transpose(0, 1)).abs().max().item(),
        }
        ctrl.end_forward()
    Path("runs/setup/quest-parity.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    check()
