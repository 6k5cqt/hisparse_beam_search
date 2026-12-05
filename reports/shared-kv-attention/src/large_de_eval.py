"""Resumable full D/E quality/system evaluation and matched A–E latency."""
import argparse
import gc
import hashlib
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM
import background_bird as bird
from large_eval import BASE,load_inputs,make_config,signatures
from large_eval_data import grade

ROOT=Path('runs/large-countdown-bird-de')
PRIOR=Path('runs/large-countdown-bird')
SOURCES=['src/'+name+'.py' for name in ('large_de_eval','large_de_worker','attention_de_compact','large_eval_worker','quest_offload','quest_scores','check_hisparse_pages','beam_candidates','large_eval_data','background_bird','countdown_verifier','summarize_large_de','render_large_de')]

def read(path):
    return json.loads(Path(path).read_text())

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2))
    os.replace(temporary,path)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def progress(stage,**values):
    write(ROOT/'progress.json',dict(stage=stage,updated_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),**values))

def configuration(base,plan,name,ids,width,variant,mode):
    config=make_config(base,plan,name,ids,width,'c' if variant in 'de' else variant,mode)
    if variant in 'de':config['attention_variant']=variant
    return config

def infer(llm,tokenizer,path,task,ids,config,variant,mode):
    if path.exists():
        result=read(path)
        assert result['task']==task and result['config']==config,path
        return result
    assert digest_ids(ids)==task['prompt_sha256']
    start=time.monotonic()
    [result]=llm.collective_rpc('aisys_run_de' if variant in 'de' else 'aisys_run_quest',timeout=1800,args=(ids.tolist(),config,True))
    for candidate in result['candidates']:
        candidate['response']=tokenizer.decode(candidate['token_ids'],skip_special_tokens=True)
    if 'selection_multiplicity_histograms' in result:
        hist=np.asarray(result.pop('selection_multiplicity_histograms'),dtype=np.int32)
        transfers=np.asarray(result.pop('layer_transfer_counts_bytes'),dtype=np.int64)
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path.with_suffix('.npz'),selection_multiplicity=hist,layer_transfer_bytes=transfers)
        result['layer_trace']=path.with_suffix('.npz').name
    case=dict(task=task,config=config,variant=variant,mode=mode,wall_seconds=time.monotonic()-start,**result)
    case=json.loads(json.dumps(case))
    write(path,case)
    print('DONE',path,round(case['wall_seconds'],2),flush=True)
    return case

def digest_ids(ids):
    return hashlib.sha256(ids.tobytes()).hexdigest()

def smoke(llm,tok,tasks,prompts,base,plan):
    if (ROOT/'smoke-pass.json').exists():return
    validations=[]
    for name in ('countdown','bird'):
        for variant in 'de':
            ids=prompts[name]['0'];task=tasks[name][0]
            cfg=configuration(base,plan,name,ids,5,variant,'full')
            metric=infer(llm,tok,ROOT/'smoke'/f'{name}-{variant}-metric.json',task,ids,cfg,variant,'smoke')
            cfg=configuration(base,plan,name,ids,5,variant,'timing')
            clean=infer(llm,tok,ROOT/'smoke'/f'{name}-{variant}-clean.json',task,ids,cfg,variant,'smoke')
            pilot=read(Path('runs/attention-de-compact')/f'{name}-0-{variant}-r0.json')
            assert signatures(metric)==signatures(clean)==signatures(pilot),(name,variant,'instrumentation mismatch')
            assert [c['score'] for c in metric['candidates']]==[c['score'] for c in clean['candidates']]==[c['score'] for c in pilot['candidates']]
            assert all(0<=r['duplicate_host_to_gpu_bytes']<=r['host_to_gpu_bytes'] for r in metric['trace'])
            assert len(metric['trace'])==len(clean['trace'])
            validations.append(dict(benchmark=name,variant=variant,candidates_and_scores_exact=True,metric_steps=len(metric['trace'])))
    write(ROOT/'smoke-pass.json',dict(passed=True,validations=validations))

def full(llm,tok,tasks,prompts,base,plan):
    total=sum(map(len,tasks.values()))*2
    done=0;start=time.monotonic();new=0
    for i in range(max(map(len,tasks.values()))):
        for name in ('countdown','bird'):
            if i>=len(tasks[name]):continue
            ids=prompts[name][str(i)];task=tasks[name][i]
            order=list('de');random.Random(plan['seed']+i).shuffle(order)
            gold=None
            for variant in order:
                path=ROOT/'full'/name/f'{i:04d}-{variant}-w5.json'
                cfg=configuration(base,plan,name,ids,5,variant,'full')
                existed=path.exists()
                case=infer(llm,tok,path,task,ids,cfg,variant,'full')
                reference=read(PRIOR/'full'/name/f'{i:04d}-c-w5.json')
                if 'evaluation' not in case:
                    if signatures(case)==signatures(reference):
                        case['evaluation']=reference['evaluation'];case['grade_reused_from']=str(PRIOR/'full'/name/f'{i:04d}-c-w5.json')
                    else:
                        if name=='bird' and gold is None:gold=bird.execute(task['database'],task['gold_sql'])
                        case['evaluation']=grade(name,task,case['candidates'],gold_result=gold)
                    case['same_candidates_as_c']=signatures(case)==signatures(reference)
                    case['same_top1_as_c']=signatures(case)[0]==signatures(reference)[0]
                    case['same_selected_response_as_c']=case['evaluation']['selected_response']==reference['evaluation']['selected_response']
                    case['same_active_page_path_as_c']=[(r.get('selected_pages_sha256'),r.get('active_tokens'),r.get('active_parents')) for r in case['trace']]==[(r.get('selected_pages_sha256'),r.get('active_tokens'),r.get('active_parents')) for r in reference['trace']]
                    write(path,case)
                done+=1
                if not existed:new+=1
                progress('full',completed_jobs=done,total_jobs=total,current_benchmark=name,current_index=i,current_variant=variant,new_jobs=new,elapsed_seconds=time.monotonic()-start)
    write(ROOT/'full-complete.json',dict(completed=True,jobs=done,expected_jobs=total))

def timing(llm,tok,tasks,prompts,base,plan):
    selected=read(PRIOR/'timing-selection.json');done=0
    groups=[]
    for name in ('countdown','bird'):
        for width in (5,1,8):
            for offset,i in enumerate(selected[name]['primary' if width==5 else 'scaling']):groups.append((name,width,offset,i))
    expected=len(groups)*5*3
    for name,width,offset,i in groups:
        ids=prompts[name][str(i)];task=tasks[name][i]
        # Balanced cyclic orders, alternating direction for adjacent groups.
        sequence=list('abcde') if offset%2==0 else list('edcba')
        for rep in (-1,0,1,2):
            shift=(offset+rep+1)%5
            order=sequence[shift:]+sequence[:shift]
            for variant in order:
                path=ROOT/'timing'/name/f'{i:04d}-{variant}-w{width}-r{rep}.json'
                cfg=configuration(base,plan,name,ids,width,variant,'timing')
                case=infer(llm,tok,path,task,ids,cfg,variant,'timing')
                if rep>=0:
                    reference=read((ROOT if variant in 'de' and width==5 else PRIOR)/'full'/name/f'{i:04d}-{variant if variant in "de" and width==5 else "a"}-w{width}.json')
                    case['same_candidates_as_full']=signatures(case)==signatures(reference)
                    write(path,case);done+=1
                    progress('timing',completed_jobs=done,total_jobs=expected,current_benchmark=name,current_index=i,current_width=width,current_variant=variant)
    write(ROOT/'timing-complete.json',dict(completed=True,measured_cases=done,warmups=len(groups)*5))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['smoke','all']);args=parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    plan=read('configs/large-countdown-bird.json');base=read('configs/baseline.json')
    tasks,prompts=load_inputs()
    setup=dict(plan=plan,model=read(BASE/'model.json'),vllm_commit=(BASE/'vllm.commit').read_text().strip(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),source_sha256={p:digest(p) for p in SOURCES},input_sha256={str(p):digest(p) for name in tasks for p in (PRIOR/'inputs'/name/'tasks.json',PRIOR/'inputs'/name/'prompts.npz')},counts={name:len(rows) for name,rows in tasks.items()},full_jobs=5116,timing_measured=1440,timing_warmups=480,abc_full_reused=str(PRIOR),policy='Original selection, verifier and execution voting. Candidate differences are measured. Fresh A–E latency with identical task selection and repeats.')
    if (ROOT/'setup.json').exists():assert read(ROOT/'setup.json')==setup,'Frozen experiment setup changed'
    else:
        write(ROOT/'setup.json',setup)
        for path in SOURCES:
            target=ROOT/'sources'/Path(path).name;target.parent.mkdir(exist_ok=True);shutil.copyfile(path,target)
        shutil.copyfile(PRIOR/'timing-selection.json',ROOT/'timing-selection.json')
        (ROOT/'packages.lock').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
        (ROOT/'gpu.txt').write_text(subprocess.check_output(['nvidia-smi','-q'],text=True))
    tok=AutoTokenizer.from_pretrained((BASE/'model.path').read_text().strip(),local_files_only=True)
    plan['_eos']=sorted({tok.eos_token_id,tok.convert_tokens_to_ids('<|endoftext|>')})
    llm=LLM(model=(BASE/'model.path').read_text().strip(),dtype=base['dtype'],seed=plan['seed'],max_model_len=8384,max_num_seqs=8,max_num_batched_tokens=4096,enforce_eager=True,enable_sleep_mode=True,block_size=16,worker_extension_cls='large_de_worker.FullDEWorker',kv_cache_memory_bytes=2*2**30)
    llm.sleep(level=0,mode='wait');llm.release_kv_cache_memory()
    try:
        progress('smoke');smoke(llm,tok,tasks,prompts,base,plan)
        if args.stage=='all':
            full(llm,tok,tasks,prompts,base,plan)
            timing(llm,tok,tasks,prompts,base,plan)
    finally:
        llm.wake_up(tags=['kv_cache','scheduling'])

if __name__=='__main__':main()
