"""Quest page bounds and grouped-query upper-bound scoring."""
import torch


def page_bounds(keys, size):
    shape = (*keys.shape[:-2], -1, size, keys.shape[-1])
    pages = keys.reshape(shape)
    return pages.amin(dim=-2), pages.amax(dim=-2)


def estimate(query, low, high, kv_head):
    q = query.squeeze(-2).float()
    return (
        torch.maximum(q, torch.zeros_like(q)).unsqueeze(-2) * high[:, kv_head].float()
        + torch.minimum(q, torch.zeros_like(q)).unsqueeze(-2) * low[:, kv_head].float()
    ).sum(dim=-1).to(query.dtype)

