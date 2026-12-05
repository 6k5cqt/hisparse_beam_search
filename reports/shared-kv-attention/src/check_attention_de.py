"""Numerical and GPU timing checks for experimental D/E attention."""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from attention_de import direct_attention

class Fixture:
    def __init__(self,b,h,g,prefix,dim):
        self.groups=h//g; self.prefix=prefix;self.pages=prefix//16
        self.hot=torch.randn((self.groups*prefix,2,1,dim),device='cuda',dtype=torch.bfloat16)
    def fetch(self,selected,block,kv):
        tokens=(selected[...,None]*16+torch.arange(16,device='cuda')).flatten(-2)
        indices=kv[None,:,None]*self.prefix+tokens.clamp(max=self.prefix-1)
        return tokens,indices,None,None

def baseline(q,p,selected,k,v,shared):
    kv=torch.arange(q.shape[1],device='cuda')//(q.shape[1]//p.groups)
    tokens,indices,_,_=p.fetch(selected,16,kv)
    sk=p.hot[indices,0,0];sv=p.hot[indices,1,0]
    if shared is not None:
        k=torch.cat((shared[0].expand(q.shape[0],-1,-1,-1),k),2)
        v=torch.cat((shared[1].expand(q.shape[0],-1,-1,-1),v),2)
    off=tokens-p.prefix
    rows=torch.arange(q.shape[0],device='cuda')[:,None,None]
    heads=kv[None,:,None]
    sk=torch.where((off>=0)[...,None],k[rows,heads,off.clamp(min=0,max=k.shape[2]-1)],sk)
    sv=torch.where((off>=0)[...,None],v[rows,heads,off.clamp(min=0,max=v.shape[2]-1)],sv)
    tail=(k.shape[2]-1)//16*16
    return F.scaled_dot_product_attention(q,torch.cat((sk,k[:,kv,tail:]),2),torch.cat((sv,v[:,kv,tail:]),2))

def timed(fn):
    for _ in range(3):fn()
    torch.cuda.synchronize();base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    events=[]
    for _ in range(10):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record();fn();end.record();events.append((start,end))
    torch.cuda.synchronize()
    return dict(ms=float(torch.tensor([a.elapsed_time(b) for a,b in events]).median()),extra_peak_bytes=torch.cuda.max_memory_allocated()-base)

def main():
    torch.manual_seed(42);rows=[]
    for beams in (1,5,8):
      for suffix,shared_tokens in ((1,0),(33,0),(129,0),(1,32),(33,32),(129,32)):
        h,g,dim=32,4,128
        p=Fixture(beams,h,g,8192,dim)
        q=torch.randn(beams,h,1,dim,device='cuda',dtype=torch.bfloat16)
        k=torch.randn(beams,h//g,suffix,dim,device='cuda',dtype=torch.bfloat16);v=torch.randn_like(k)
        shared=None
        if shared_tokens:
            shared=(torch.randn(1,h//g,shared_tokens,dim,device='cuda',dtype=torch.bfloat16),torch.randn(1,h//g,shared_tokens,dim,device='cuda',dtype=torch.bfloat16))
        # Include per-query divergent page sets and generated-page selections.
        selected=torch.stack([torch.randperm(p.pages+(suffix+shared_tokens-1)//16,device='cuda')[:63] for _ in range(beams*h)]).reshape(beams,h,63)
        ref=baseline(q,p,selected,k,v,shared)
        row=dict(beams=beams,suffix=suffix,shared_tokens=shared_tokens,baseline=timed(lambda:baseline(q,p,selected,k,v,shared)))
        for variant in ('d','e'):
            fn=lambda:direct_attention(q,p,selected,k,v,shared,variant=='e')[0]
            out=fn();diff=(out.float()-ref.float()).abs()
            row[variant]=dict(max_abs_error=diff.max().item(),rms_error=diff.square().mean().sqrt().item(),passed=torch.allclose(out.float(),ref.float(),atol=1e-3,rtol=1e-2),**timed(fn))
        rows.append(row);print(json.dumps(row),flush=True)
    Path('runs/attention-de/kernel-check.json').write_text(json.dumps(rows,indent=2))
    assert all(row[v]['passed'] for row in rows for v in ('d','e'))
if __name__=='__main__':main()
