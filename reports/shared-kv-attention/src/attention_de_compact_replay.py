"""Replay fixed real queries against C/D/E, including selection and address setup."""
import gc
import torch
import large_eval_worker as base
from attention_de_compact import AddressLayer,DirectOps,compact_estimate
from attention_de import DirectOps as OldOps
from quest_scores import estimate,page_bounds
from check_attention_de import timed
from quest_offload import QuestOffload,OffloadedLayer

class ReplayOps(DirectOps):
    records=[]
    calls=0
    def attend(self,index,q,k,v,g,scale,shared_suffix=None):
        prefix=self.layers[index]
        def reference():
            prefix.fetch=OffloadedLayer.fetch.__get__(prefix)
            try:
                return QuestOffload.attend(self,index,q,k,v,g,scale,shared_suffix)[0]
            finally:
                prefix.fetch=AddressLayer.fetch.__get__(prefix)
        ref=reference()
        if index==0 and self.calls<3:
            low,high=prefix.low.expand(q.shape[0],-1,-1,-1),prefix.high.expand(q.shape[0],-1,-1,-1)
            kv=torch.arange(q.shape[1],device=q.device)//g
            original=estimate(q,low,high,kv)
            compact=compact_estimate(q,low,high,g)
            assert torch.equal(original,compact), 'prefix page score mismatch'
            assert torch.equal(original.argsort(descending=True,stable=True),compact.argsort(descending=True,stable=True))
            del original,compact
            row=dict(selection_scores_exact=True,step=self.calls,beams=q.shape[0],private_tokens=k.shape[2],shared_tokens=0 if shared_suffix is None else shared_suffix[0].shape[2],c=timed(reference))
            for variant in ('d_old','e_old','d','e'):
                self.grouped=variant.startswith('e')
                implementation=OldOps if variant.endswith('_old') else DirectOps
                def fn():return implementation.attend(self,index,q,k,v,g,scale,shared_suffix)[0]
                out=fn();diff=(out.float()-ref.float()).abs()
                row[variant]=dict(max_abs_error=diff.max().item(),rms_error=diff.square().mean().sqrt().item(),passed=torch.allclose(out.float(),ref.float(),atol=1e-3,rtol=1e-2),**timed(fn))
            row['selection_old']=timed(lambda:estimate(q,low,high,kv).argsort(descending=True,stable=True)[...,:self.budget-1])
            row['selection_compact']=timed(lambda:compact_estimate(q,low,high,g).argsort(descending=True,stable=True)[...,:self.budget-1])
            selected=compact_estimate(q,low,high,g).argsort(descending=True,stable=True)[...,:self.budget-1]
            row['address_old']=timed(lambda:prefix.fetch(selected,16,kv))
            row['address_compact']=timed(lambda:prefix.fetch_addresses(selected,16,kv))
            self.records.append(row);self.calls+=1
        return ref,None

class ReplayWorker:
    def aisys_run_de(self,ids,config,offload):
        gc.collect();ReplayOps.records=[]
        base.OffloadedLayer=AddressLayer;base.QuestOffload=ReplayOps
        try:
            result=base.run_worker(self,ids,config,offload)
            result['fixed_query_replay']=ReplayOps.records
            return result
        finally:
            base.OffloadedLayer=OffloadedLayer;base.QuestOffload=QuestOffload
