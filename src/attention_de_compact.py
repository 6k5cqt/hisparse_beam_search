"""Experimental direct paged attention and cross-beam shared-KV attention."""
import gc
import torch
import triton
import triton.language as tl
from quest_offload import OffloadedLayer, QuestOffload
from quest_scores import estimate, page_bounds

class AddressLayer(OffloadedLayer):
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
        return tokens, indices, copies, union[:, :-1].sum(dim=-1).view(self.cache_copies, self.groups).sum(dim=-1)

    def fetch_addresses(self, selected, block, kv_heads):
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
        return present, copies, union[:, :-1].sum(dim=-1).sum()

@triton.jit
def prefix_kernel(Q, HOT, PRESENT, MASK, OUT, LSE,
                  H:tl.constexpr, G:tl.constexpr, BEAMS:tl.constexpr, DIM:tl.constexpr,
                  PREFIX:tl.constexpr, PAGES:tl.constexpr, QS0:tl.constexpr, QS1:tl.constexpr,
                  SCALE:tl.constexpr, M:tl.constexpr, SHARED:tl.constexpr,
                  CHUNK:tl.constexpr):
    group=tl.program_id(0)
    split=tl.program_id(1)
    if SHARED:
        kh=group
        qi=tl.arange(0,M)
    else:
        kh=group//(BEAMS*G)
        qi=group%(BEAMS*G)+tl.arange(0,M)
    valid=qi<BEAMS*G
    b=qi//G
    h=kh*G+qi%G
    d=tl.arange(0,DIM)
    q=tl.load(Q+b[:,None]*QS0+h[:,None]*QS1+d[None,:],valid[:,None],0)
    maximum=tl.full((M,),-float('inf'),tl.float32)
    total=tl.zeros((M,),tl.float32)
    acc=tl.zeros((M,DIM),tl.float32)
    for p in range(split*CHUNK,tl.minimum((split+1)*CHUNK,PAGES)):
        active=tl.load(MASK+(b*H+h)*PAGES+p,valid,0)>0
        if tl.sum(active.to(tl.int32),0)>0:
            t=p*16+tl.arange(0,16)
            physical=tl.load(PRESENT+kh*(PREFIX+1)+t)
            k=tl.load(HOT+physical[:,None]*(2*DIM)+d[None,:])
            v=tl.load(HOT+physical[:,None]*(2*DIM)+DIM+d[None,:])
            if SHARED:
                scores=tl.dot(q,tl.trans(k)).to(tl.float32)*SCALE
            else:
                scores=tl.sum(q[:,None,:].to(tl.float32)*k[None,:,:].to(tl.float32),2)*SCALE
            scores=tl.where(active[:,None],scores,-float('inf'))
            newmax=tl.maximum(maximum,tl.max(scores,1))
            safe=tl.where(newmax == -float('inf'),0.,newmax)
            alpha=tl.exp(maximum-safe)
            probs=tl.exp(scores-safe[:,None])
            total=total*alpha+tl.sum(probs,1)
            if SHARED:
                acc=acc*alpha[:,None]+tl.dot(probs.to(v.dtype),v)
            else:
                acc=acc*alpha[:,None]+tl.sum(probs[:,:,None]*v[None,:,:].to(tl.float32),1)
            maximum=newmax
    base=((b*H+h)*tl.cdiv(PAGES,CHUNK)+split)
    tl.store(OUT+base[:,None]*DIM+d[None,:],acc/tl.maximum(total[:,None],1.e-20),valid[:,None])
    tl.store(LSE+base,tl.where(total>0,maximum+tl.log(total),-float('inf')),valid)


def direct_attention(query, prefix, selected, key, value, shared_suffix, grouped):
    """Prefix tiles read directly from the hot buffer; generated KV stays private/shared."""
    b,h,_,dim=query.shape
    g=h//prefix.groups
    physical,copies,pages=prefix.fetch_addresses(
        selected,16,torch.arange(h,device=query.device)//g)
    mask=torch.zeros((b,h,prefix.pages+1),dtype=torch.int32,device=query.device)
    mask.scatter_(2,selected.clamp(max=prefix.pages),1)
    mask=mask[...,:prefix.pages].contiguous()
    splits=triton.cdiv(prefix.pages,32)
    out=torch.empty((b,h,splits,dim),device=query.device,dtype=torch.float32)
    lse=torch.empty((b,h,splits),device=query.device,dtype=torch.float32)
    m= max(16,triton.next_power_of_2(b*g)) if grouped else 1
    prefix_kernel[(prefix.groups if grouped else b*h,splits)](
        query,prefix.hot,physical,mask,out,lse,h,g,b,dim,prefix.prefix,prefix.pages,
        query.stride(0),query.stride(1),dim**-0.5,m,grouped,32,num_warps=4)
    # Generated sequences are short in this study. Compute their independent
    # softmax statistics, then merge with prefix statistics using log-sum-exp.
    if shared_suffix is not None:
        sk,sv=shared_suffix
        key=torch.cat((sk.expand(b,-1,-1,-1),key),dim=2)
        value=torch.cat((sv.expand(b,-1,-1,-1),value),dim=2)
    length=key.shape[2]
    kv=torch.arange(h,device=query.device)//g
    k=key[:,kv];v=value[:,kv]
    positions=torch.arange(length,device=query.device)
    full=(length-1)//16
    chosen=selected-prefix.pages
    generated_pages=triton.cdiv(length,16)
    page_mask=torch.zeros((b,h,generated_pages+1),device=query.device,dtype=torch.bool)
    valid_page=(chosen>=0)&(chosen<full)
    page_mask.scatter_(2,torch.where(valid_page,chosen,generated_pages),True)
    allowed=page_mask[...,positions//16]
    allowed|=positions>=full*16
    scores=(query.float()*k.float()).sum(-1)*(dim**-0.5)
    scores=scores.masked_fill(~allowed,-torch.inf)
    suffix_lse=torch.logsumexp(scores,-1)
    suffix_out=(torch.softmax(scores,-1)[...,None]*v.float()).sum(-2)
    all_lse=torch.cat((lse,suffix_lse[...,None]),-1)
    weights=torch.softmax(all_lse,-1)
    result=(out*weights[...,:-1,None]).sum(-2)+suffix_out*weights[...,-1,None]
    return result.to(query.dtype).unsqueeze(2),copies,pages


class DirectOps(QuestOffload):
    grouped=False
    def attend(self, layer_index, query, key, value, query_per_kv, scale, shared_suffix=None):
        prefix=self.layers[layer_index]
        beams,qheads=query.shape[:2]
        kv=torch.arange(qheads,device=query.device)//query_per_kv
        private_full=(key.shape[-2]-1)//self.block
        low=[prefix.low.expand(beams,-1,-1,-1)]
        high=[prefix.high.expand(beams,-1,-1,-1)]
        if shared_suffix is not None:
            lo,hi=page_bounds(shared_suffix[0],self.block)
            low.append(lo.expand(beams,-1,-1,-1));high.append(hi.expand(beams,-1,-1,-1))
        if private_full:
            lo,hi=page_bounds(key[...,:private_full*self.block,:],self.block)
            low.append(lo);high.append(hi)
        scores=[]
        for lo,hi in zip(low,high):
            scores.append(compact_estimate(query,lo,hi,query_per_kv))
        scores=scores[0] if len(scores)==1 else torch.cat(scores,-1)
        selected=scores.argsort(descending=True,stable=True)[...,:self.budget-1]
        output,copies,pages=direct_attention(query,prefix,selected,key,value,shared_suffix,self.grouped)
        self.steps.append((copies,pages))
        return output.transpose(1,2).contiguous(),None


class DEWorker:
    def aisys_run_de(self,ids,config,offload):
        import large_eval_worker as base
        from quest_offload import OffloadedLayer as original_layer, QuestOffload as original_ops
        gc.collect()
        variant=config['attention_variant']
        base.OffloadedLayer=AddressLayer if variant in ('d','e') else original_layer
        base.QuestOffload=DirectOps if variant in ('d','e') else original_ops
        DirectOps.grouped=variant=='e'
        try:
            return base.run_worker(self,ids,config,offload)
        finally:
            base.OffloadedLayer=original_layer
            base.QuestOffload=original_ops


def compact_estimate(query, low, high, query_per_kv):
    """Bound the scoring workspace while preserving PyTorch's reduction order."""
    kv_heads = torch.arange(query.shape[1], device=query.device) // query_per_kv
    scores = []
    for start in range(0, low.shape[-2], 64):
        end = start + 64
        scores.append(estimate(query, low[..., start:end, :], high[..., start:end, :], kv_heads))
    return scores[0] if len(scores) == 1 else torch.cat(scores, dim=-1)
