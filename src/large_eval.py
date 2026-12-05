"""Resumable large-scale quality, ABC parity/memory, and clean latency evaluation."""
import argparse
import hashlib
import itertools
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import background_bird as bird
import torch
from transformers import AutoTokenizer
from vllm import LLM, __version__

from context_memory import BASE,write_json
from large_eval_data import grade
from shared_prefix_ab import parity

ROOT=Path('runs/large-countdown-bird')
PLAN=Path('configs/large-countdown-bird.json')
SOURCES=['src/large_eval.py','src/large_eval_data.py','src/large_eval_worker.py','src/quest_offload.py',
         'src/beam_candidates.py','src/check_hisparse_pages.py','src/quest_scores.py','src/background_bird.py','src/countdown_verifier.py']


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_inputs():
    tasks={};prompts={}
    for name in ('countdown','bird'):
        tasks[name]=read(ROOT/'inputs'/name/'tasks.json')
        prompts[name]=np.load(ROOT/'inputs'/name/'prompts.npz',allow_pickle=False)
    return tasks,prompts


def signatures(case):return [(tuple(c['token_ids']),c['ended_with_eos']) for c in case['candidates']]


def stamp(stage,plan,tasks):
    folder=ROOT/stage
    folder.mkdir(parents=True,exist_ok=True)
    setup=dict(plan=plan,stage=stage,model=read(BASE/'model.json'),
        vllm=__version__,vllm_commit=(BASE/'vllm.commit').read_text().strip(),torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),source_sha256={p:sha(p) for p in SOURCES},
        input_sha256={name:dict(tasks=sha(ROOT/'inputs'/name/'tasks.json'),prompts=sha(ROOT/'inputs'/name/'prompts.npz')) for name in tasks},
        actual_task_counts={n:len(t) for n,t in tasks.items()})
    if (folder/'setup.json').exists():assert read(folder/'setup.json')==setup,'Saved setup differs'
    write_json(folder/'setup.json',setup)
    for p in SOURCES:
        dest=folder/'sources'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    (folder/'packages.lock').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    (folder/'gpu.txt').write_text(subprocess.check_output(['nvidia-smi','-q'],text=True))
    return folder


def make_config(base,plan,name,ids,width,variant,mode,cap=None,numerical=False):
    latency=mode in ('timing','profile')
    return dict(base,seed=plan['seed'],prefix_tokens=len(ids),beam_width=width,n_best=width,
        decode_steps=cap or plan[name]['max_output_tokens'],eos_token_ids=plan['_eos'],
        shared_prefix=variant in ('b','c'),share_generated=variant=='c',
        measure_memory=not latency,measure_residency=not latency,measure_selection_overlap=not latency,
        audit_selection=not latency,audit_values=numerical,measure_management=not latency and variant=='c',
        latency_mode=latency,profile_mode=mode=='profile')


def run_case(llm,tok,target,task,ids,config,mode,force=False,reference=False):
    if target.exists() and not force:
        saved=read(target)
        assert saved['task']==task and saved['config']==config
        return saved
    assert hashlib.sha256(ids.tobytes()).hexdigest()==task['prompt_sha256']
    start=time.monotonic()
    [result]=llm.collective_rpc('aisys_run_reference' if reference else 'aisys_run_quest',timeout=1800,args=(ids.tolist(),config,True))
    for candidate in result['candidates']:
        candidate['response']=tok.decode(candidate['token_ids'],skip_special_tokens=True)
    if 'selection_multiplicity_histograms' in result:
        hist=np.asarray(result.pop('selection_multiplicity_histograms'),dtype=np.int32)
        transfers=np.asarray(result.pop('layer_transfer_counts_bytes'),dtype=np.int64)
        target.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target.with_suffix('.npz'),selection_multiplicity=hist,layer_transfer_bytes=transfers)
        result['layer_trace']=target.with_suffix('.npz').name
    case=dict(task=task,config=config,mode=mode,wall_seconds=time.monotonic()-start,**result)
    case=json.loads(json.dumps(case))
    write_json(target,case)
    print('DONE',str(target),f'{case["wall_seconds"]:.2f}s',flush=True)
    return case


def smoke(llm,tok,folder,tasks,prompts,base,plan):
    old=read('runs/background-bird/tasks.json')[plan['smoke']['prior_bird_index']]
    bi=next(i for i,t in enumerate(tasks['bird']) if t['id']==old['id'])
    assert tasks['bird'][bi]['prompt_sha256']==old['prompt_sha256']
    comparisons=[]
    for name,i in [('countdown',0),('bird',bi)]:
        task,ids=tasks[name][i],prompts[name][str(i)]
        cap=plan['smoke'][name+'_steps']
        cfg=make_config(base,plan,name,ids,5,'a','smoke',cap,numerical=True)
        refs=[]
        for rep in range(3):
            refs.append(run_case(llm,tok,folder/name/f'reference-a-r{rep}.json',task,ids,cfg,'smoke',reference=True))
        for other in refs[1:]:
            p=parity(refs[0],other,numerical=True)
            assert p['same_candidates'] and p['first_decode_difference'] is None and p['same_prefill_logits'] and p['max_candidate_score_error']==0,p
        cases={}
        for variant in 'abc':
            c=make_config(base,plan,name,ids,5,variant,'smoke',cap,numerical=True)
            cases[variant]=run_case(llm,tok,folder/name/f'{variant}.json',task,ids,c,'smoke')
            p=parity(refs[0],cases[variant],numerical=True)
            assert p['same_candidates'] and p['first_decode_difference'] is None and p['same_prefill_logits'] and p['max_candidate_score_error']==0,(name,variant,p)
            comparisons.append(dict(benchmark=name,variant=variant,**p))
        if name=='bird':assert max(r['shared_generated_pages'] for r in cases['c']['trace'])>0
        for variant in 'abc':
            c=make_config(base,plan,name,ids,5,variant,'timing',cap)
            timed=run_case(llm,tok,folder/name/f'{variant}-clean.json',task,ids,c,'timing')
            assert signatures(timed)==signatures(cases[variant]),(name,variant,'clean candidate mismatch')
            assert timed['decode_wall_seconds']>0 and all(r['step_wall_seconds']>0 for r in timed['trace'])
    write_json(ROOT/'smoke-pass.json',dict(passed=True,comparisons=comparisons,source_sha256={p:sha(p) for p in SOURCES},criterion='Exact candidate tokens/EOS, prefill/attention/logits/page hashes, scores; three reference A repeats; clean latency candidate parity'))


def full(llm,tok,folder,tasks,prompts,base,plan,max_items=None):
    order=[]
    for i in range(max(map(len,tasks.values()))):
        for name in ('countdown','bird'):
            if i<len(tasks[name]):order.append((name,i))
    start=time.monotonic();done=0;expected=sum(map(len,tasks.values()))*len(plan['full_jobs'])
    for name,i in order[:max_items]:
        task,ids=tasks[name][i],prompts[name][str(i)]
        jobs=[('a',1),('a',5),('a',8),('b',5),('c',5)]
        random.Random(plan['seed']+i).shuffle(jobs)
        cases={}
        for variant,width in jobs:
            config=make_config(base,plan,name,ids,width,variant,'full')
            target=folder/name/f'{i:04d}-{variant}-w{width}.json'
            cases[(variant,width)]=run_case(llm,tok,target,task,ids,config,'full')
            done+=1
            write_json(ROOT/'progress.json',dict(stage='full',completed_jobs=done,total_jobs=expected,
                completed_questions=order.index((name,i)),current_benchmark=name,current_index=i,
                stage_seconds=time.monotonic()-start,last_completed=str(target),updated_unix=time.time()))
        check={}
        for other in ('b','c'):
            p=parity(cases[('a',5)],cases[(other,5)],numerical=False)
            p['same_h2d_as_b']=all(x['host_to_gpu_bytes']==y['host_to_gpu_bytes'] for x,y in zip(cases[('b',5)]['trace'],cases[('c',5)]['trace'],strict=True))
            check[other]=p
        write_json(folder/name/f'{i:04d}-parity.json',check)
        assert all(v['same_candidates'] and v['first_decode_difference'] is None for v in check.values()),(name,i,check)
        # Grade once for exactly identical SQL candidates to avoid timeout noise
        # being mistaken for a different output from the memory optimization.
        reference_answer=bird.execute(task['database'],task['gold_sql']) if name=='bird' else None
        for variant,width in [('a',1),('a',5),('a',8),('b',5),('c',5)]:
            target=folder/name/f'{i:04d}-{variant}-w{width}.json';case=cases[(variant,width)]
            if 'evaluation' in case:continue
            if variant!='a' and signatures(case)==signatures(cases[('a',5)]):
                case['evaluation']=cases[('a',5)]['evaluation'];case['grade_reused_from']=f'{i:04d}-a-w5.json'
            else:case['evaluation']=grade(name,task,case['candidates'],gold_result=reference_answer)
            write_json(target,case)
        if (i+1)%100==0:
            subprocess.run([sys.executable,'src/summarize_large_eval.py','--partial'],check=True)
    write_json(ROOT/'full-complete.json',dict(completed=True,jobs=done,expected_jobs=expected,partial=max_items is not None))


def timing(llm,tok,folder,tasks,prompts,base,plan):
    selected=read(ROOT/'timing-selection.json')
    permutations=list(itertools.permutations('abc'))
    done=0
    for name in ('countdown','bird'):
        for width in (5,1,8):
            indices=selected[name]['primary' if width==5 else 'scaling']
            for offset,i in enumerate(indices):
                task,ids=tasks[name][i],prompts[name][str(i)]
                expected=[folder/name/f'{i:04d}-{v}-w{width}-r{r}.json' for r in range(3) for v in 'abc']
                if all(p.exists() for p in expected):done+=len(expected);continue
                for variant in permutations[offset%6]:
                    cfg=make_config(base,plan,name,ids,width,variant,'timing')
                    run_case(llm,tok,folder/name/f'{i:04d}-{variant}-w{width}-warmup.json',task,ids,cfg,'timing',force=True)
                for rep in range(3):
                    for variant in permutations[(offset+rep)%6]:
                        cfg=make_config(base,plan,name,ids,width,variant,'timing')
                        path=folder/name/f'{i:04d}-{variant}-w{width}-r{rep}.json'
                        case=run_case(llm,tok,path,task,ids,cfg,'timing')
                        reference=read(ROOT/'full'/name/f'{i:04d}-a-w{width}.json')
                        case['same_candidates_as_a_full']=signatures(case)==signatures(reference)
                        write_json(path,case);done+=1
                        write_json(ROOT/'progress.json',dict(stage='timing',completed_jobs=done,current_benchmark=name,current_index=i,current_width=width,updated_unix=time.time()))
                for rep in range(3):
                    a=read(folder/name/f'{i:04d}-a-w{width}-r{rep}.json')
                    for variant in 'bc':
                        b=read(folder/name/f'{i:04d}-{variant}-w{width}-r{rep}.json')
                        write_json(folder/name/f'{i:04d}-a-vs-{variant}-w{width}-r{rep}.json',dict(same_candidates=signatures(a)==signatures(b)))
            subprocess.run([sys.executable,'src/summarize_large_eval.py','--partial'],check=True)
    write_json(ROOT/'timing-complete.json',dict(completed=True,measured_cases=done))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['smoke','full','timing'])
    ap.add_argument('--max-items',type=int)
    args=ap.parse_args()
    plan=read(PLAN);tasks,prompts=load_inputs()
    base=read('configs/baseline.json')
    tok=AutoTokenizer.from_pretrained((BASE/'model.path').read_text().strip(),local_files_only=True)
    plan['_eos']=sorted({tok.eos_token_id,tok.convert_tokens_to_ids('<|endoftext|>')})
    folder=stamp(args.stage,plan,tasks)
    if args.stage!='smoke':assert read(ROOT/'smoke-pass.json')['passed']
    stock=2*2**30
    llm=LLM(model=(BASE/'model.path').read_text().strip(),dtype=base['dtype'],seed=plan['seed'],
        max_model_len=plan['input_tokens']+plan['bird']['max_output_tokens'],max_num_seqs=max(plan['beam_widths']),
        max_num_batched_tokens=4096,enforce_eager=True,enable_sleep_mode=True,block_size=base['quest_page_tokens'],
        worker_extension_cls='large_eval_worker.LargeEvalWorker',kv_cache_memory_bytes=stock)
    llm.sleep(level=0,mode='wait');llm.release_kv_cache_memory()
    try:
        if args.stage=='smoke':smoke(llm,tok,folder,tasks,prompts,base,plan)
        elif args.stage=='full':full(llm,tok,folder,tasks,prompts,base,plan,args.max_items)
        else:timing(llm,tok,folder,tasks,prompts,base,plan)
    finally:llm.wake_up(tags=['kv_cache','scheduling'])


if __name__=='__main__':main()
