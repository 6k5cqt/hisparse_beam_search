"""D/E metric adapter using the frozen compact attention implementation."""
import gc
import torch
import large_eval_worker as base
from attention_de_compact import AddressLayer,DirectOps,compact_estimate,direct_attention
from quest_offload import OffloadedLayer,QuestOffload
from quest_scores import page_bounds

class MetricOps(DirectOps):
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
        if self.overlap is not None:
            self.record_overlap(selected,query_per_kv)
        if self.page_ids is not None:
            shared_tokens=shared_suffix[0].shape[-2] if shared_suffix is not None else 0
            tail=torch.full_like(selected[...,:1],prefix.prefix//self.block+shared_tokens//self.block+private_full)
            self.page_ids.append(torch.cat((selected,tail),dim=-1))
        output,copies,pages=direct_attention(query,prefix,selected,key,value,shared_suffix,self.grouped)
        self.steps.append((copies,pages))
        return output.transpose(1,2).contiguous(),None


class FullDEWorker:
    def aisys_run_de(self,ids,config,offload):
        gc.collect()
        base.OffloadedLayer=AddressLayer
        base.QuestOffload=MetricOps
        MetricOps.grouped=config['attention_variant']=='e'
        try:
            return base.run_worker(self,ids,config,offload)
        finally:
            base.OffloadedLayer=OffloadedLayer
            base.QuestOffload=QuestOffload

    def aisys_run_quest(self,ids,config,offload):
        gc.collect()
        return base.run_worker(self,ids,config,offload)
