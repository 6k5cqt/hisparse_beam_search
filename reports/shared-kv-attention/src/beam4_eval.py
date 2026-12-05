"""Frozen width-four A-E evaluation; reuse A, rerun B-E, and measure fresh latency."""
import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from beam_power2_eval import read, write, sha

ROOT=Path('runs/beam4-abcde')
PRIOR=Path('runs/large-countdown-bird')
BACKGROUND=Path('runs/background-beam-1248')
PLAN=Path('configs/beam4-abcde.json')
NAMES=('countdown','bird')
SOURCES=['src/'+n+'.py' for n in ('beam4_eval','beam4_worker','summarize_beam4','build_beam4_report',
    'render_beam4','large_de_eval','large_de_worker','large_eval','large_eval_data','large_eval_worker',
    'attention_de_compact','attention_de_compact_replay','attention_de','check_attention_de',
    'quest_offload','quest_scores','check_hisparse_pages','beam_candidates','background_bird',
    'countdown_verifier','beam_power2_eval','summarize_large_eval','shared_prefix_ab','context_memory')]
SOURCES+=['src/run_beam4.sh','src/build_research_report.py','configs/current-experiment.json',str(PLAN),str(ROOT/'method.md')]


def progress(stage,**values):
    write(ROOT/'progress.json',dict(stage=stage,updated_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),**values))


def baseline_path(name,i,width=4):
    folder=BACKGROUND if width in (2,4) else PRIOR
    return folder/'full'/name/f'{i:04d}-a-w{width}.json'


def config(base,plan,name,ids,width,variant,mode='full'):
    from large_eval import make_config
    result=make_config(base,plan,name,ids,width,'c' if variant in 'de' else variant,mode)
    if variant in 'de':result['attention_variant']=variant
    return result


def validate_reuse(tasks,prompts,base,plan):
    prior=read(PRIOR/'full/setup.json')
    recovery=read(PRIOR/'timing-recovery-validation.json')
    assert read(BACKGROUND/'summary.json')['complete']
    assert read(BACKGROUND/'pipeline-exit.json')['completed']
    for path,digest in prior['source_sha256'].items():
        expected=recovery['worker_sha256'] if path=='src/large_eval_worker.py' else digest
        assert sha(path)==expected,path
    for name in NAMES:
        for key,filename in [('tasks','tasks.json'),('prompts','prompts.npz')]:
            assert sha(PRIOR/'inputs'/name/filename)==prior['input_sha256'][name][key]
    manifest=[]
    for name in NAMES:
        for i,task in enumerate(tasks[name]):
            path=baseline_path(name,i);case=read(path);ids=prompts[name][str(i)]
            assert case['task']==task and case['config']==config(base,plan,name,ids,4,'a')
            assert 'evaluation' in case and path.with_suffix('.npz').exists()
            manifest.append(dict(benchmark=name,index=i,path=str(path),sha256=sha(path),trace_sha256=sha(path.with_suffix('.npz'))))
    write(ROOT/'reuse-manifest.json',manifest)
    return prior


def stamp(tasks,prompts,base,plan):
    import torch,vllm
    prior=validate_reuse(tasks,prompts,base,plan)
    assert torch.__version__==prior['torch'] and vllm.__version__==prior['vllm'] and torch.version.cuda==prior['cuda']
    setup=dict(plan=plan,model=read('runs/baseline/model.json'),vllm=vllm.__version__,
        vllm_commit=Path('runs/baseline/vllm.commit').read_text().strip(),torch=torch.__version__,
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        counts={n:len(tasks[n]) for n in NAMES},input_sha256=prior['input_sha256'],
        timing_selection_sha256=sha(PRIOR/'timing-selection.json'),source_sha256={p:sha(p) for p in SOURCES})
    assert setup['model']==prior['model']
    if (ROOT/'setup.json').exists():assert read(ROOT/'setup.json')==setup,'Frozen beam4 setup changed'
    else:
        write(ROOT/'setup.json',setup)
        for p in SOURCES:
            dest=ROOT/'sources'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        shutil.copyfile(PRIOR/'timing-selection.json',ROOT/'timing-selection.json')
        (ROOT/'packages.lock').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
        (ROOT/'gpu.txt').write_text(subprocess.check_output(['nvidia-smi','-q'],text=True))
    return setup


def infer(llm,tok,path,task,ids,cfg,variant,mode='full'):
    from large_de_eval import infer as existing_infer
    path.parent.mkdir(parents=True,exist_ok=True)
    return existing_infer(llm,tok,path,task,ids,cfg,variant,mode)


def flags(reference,case):
    from large_eval import signatures
    same=lambda a,b: [(r.get('selected_pages_sha256'),r.get('active_tokens'),r.get('active_parents')) for r in a['trace']]==[(r.get('selected_pages_sha256'),r.get('active_tokens'),r.get('active_parents')) for r in b['trace']]
    return dict(same_candidates_as_c=signatures(reference)==signatures(case),
        same_top1_as_c=signatures(reference)[0]==signatures(case)[0],
        same_selected_response_as_c=reference['evaluation']['selected_response']==case['evaluation']['selected_response'],
        same_active_page_path_as_c=same(reference,case))


def grade_case(name,task,case,reference,gold):
    import background_bird as bird
    from large_eval import signatures
    from large_eval_data import grade
    if signatures(case)==signatures(reference):
        case['evaluation']=reference['evaluation'];case['grade_reused_identical_candidates']=True
    else:
        if name=='bird' and gold is None:
            if not reference['evaluation']['scorable']:
                gold=(None,reference['evaluation']['gold_error'])
            else:
                for _ in range(3):
                    gold=bird.execute(task['database'],task['gold_sql'])
                    if gold[1] is None:break
                assert gold[1] is None,(name,task['id'],'Previously scorable reference SQL failed',gold[1])
        case['evaluation']=grade(name,task,case['candidates'],gold_result=gold)
        assert case['evaluation']['scorable']==reference['evaluation']['scorable']
    return gold


def smoke(llm,tok,tasks,prompts,base,plan):
    from large_eval import signatures
    from shared_prefix_ab import parity
    checks=[]
    for name in NAMES:
        task,ids=tasks[name][0],prompts[name]['0'];original=read(baseline_path(name,0))
        for rep in range(3):
            cfg=config(base,plan,name,ids,4,'a')
            case=infer(llm,tok,ROOT/'smoke'/name/f'a-repeat{rep}.json',task,ids,cfg,'a')
            assert signatures(case)==signatures(original)
            assert [c['score'] for c in case['candidates']]==[c['score'] for c in original['candidates']]
            p=parity(original,case,numerical=False)
            assert p['same_candidates'] and p['first_decode_difference'] is None,(name,rep,p)
        metric={}
        for variant in 'bcde':
            cfg=config(base,plan,name,ids,4,variant)
            path=ROOT/'full'/name/f'0000-{variant}-w4.json'
            case=infer(llm,tok,path,task,ids,cfg,variant)
            if variant in 'bc':
                p=parity(original,case,numerical=False)
                assert p['same_candidates'] and p['first_decode_difference'] is None and p['max_candidate_score_error']==0,(name,variant,p)
            if 'evaluation' not in case:
                grade_case(name,task,case,original,None)
                if variant in 'de':case.update(flags(metric['c'],case))
                write(path,case)
            metric[variant]=case
            cfg=config(base,plan,name,ids,4,variant,'timing')
            clean=infer(llm,tok,ROOT/'smoke'/name/f'{variant}-clean.json',task,ids,cfg,variant,'timing')
            assert signatures(case)==signatures(clean),(name,variant,'Metric/clean output mismatch')
            checks.append(dict(benchmark=name,variant=variant,metric_clean_exact=True,a_exact=variant in 'bc'))
        cfg=config(base,plan,name,ids,4,'c','timing');cfg['decode_steps']=4
        replay_path=ROOT/'replay'/f'{name}-fixed-query.json'
        if not replay_path.exists():
            [result]=llm.collective_rpc('aisys_replay_beam4',timeout=1800,args=(ids.tolist(),cfg,True))
            write(replay_path,dict(task=task,config=cfg,**result))
        rows=read(replay_path)['fixed_query_replay']
        assert len(rows)==3
        assert all(r['selection_scores_exact'] and r['d']['passed'] and r['e']['passed'] for r in rows),(name,'Fixed-query numerical mismatch')
    write(ROOT/'smoke-pass.json',dict(passed=True,checks=checks,a_repeats=3,real_query_replays=6,primary_width=4))


def full(llm,tok,tasks,prompts,base,plan):
    from shared_prefix_ab import parity
    total=sum(map(len,tasks.values()))*4;done=0;start=time.monotonic()
    for i in range(max(map(len,tasks.values()))):
        for name in NAMES:
            if i>=len(tasks[name]):continue
            task,ids=tasks[name][i],prompts[name][str(i)];original=read(baseline_path(name,i))
            cases={};gold=None
            for variant in 'bcde':
                path=ROOT/'full'/name/f'{i:04d}-{variant}-w4.json'
                case=infer(llm,tok,path,task,ids,config(base,plan,name,ids,4,variant),variant)
                if variant in 'bc':
                    p=parity(original,case,numerical=False)
                    assert p['same_candidates'] and p['first_decode_difference'] is None and p['max_candidate_score_error']==0,(name,i,variant,p)
                    case['parity_with_a']=p
                if 'evaluation' not in case:gold=grade_case(name,task,case,cases['c'] if variant in 'de' else original,gold)
                if variant in 'de':case.update(flags(cases['c'],case))
                write(path,case);cases[variant]=case;done+=1
                progress('full',completed_new_jobs=done,total_new_jobs=total,reused_primary_a=2558,
                    benchmark=name,index=i,variant=variant,elapsed_seconds=time.monotonic()-start)
            if done%400==0:
                subprocess.run([sys.executable,'src/summarize_beam4.py','--partial'],check=True)
    write(ROOT/'full-complete.json',dict(completed=True,new_jobs=done,reused_a=2558,primary_width=4))


def timing(llm,tok,tasks,prompts,base,plan):
    from large_eval import signatures
    selected=read(ROOT/'timing-selection.json');done=0;warmups=0
    for name in NAMES:
        for width in (4,1,2,8):
            indices=selected[name]['primary' if width==4 else 'scaling']
            for offset,i in enumerate(indices):
                task,ids=tasks[name][i],prompts[name][str(i)];references={}
                for variant in 'abcde':
                    if variant=='a':path=baseline_path(name,i,width);case=read(path)
                    elif width==4:path=ROOT/'full'/name/f'{i:04d}-{variant}-w4.json';case=read(path)
                    else:
                        path=ROOT/'scaling-reference'/name/f'{i:04d}-{variant}-w{width}.json'
                        case=infer(llm,tok,path,task,ids,config(base,plan,name,ids,width,variant),variant)
                    references[variant]=case
                sequence=list('abcde') if offset%2==0 else list('edcba')
                for rep in (-1,0,1,2):
                    shift=(offset+rep+1)%5;order=sequence[shift:]+sequence[:shift]
                    for variant in order:
                        path=ROOT/'timing'/name/f'{i:04d}-{variant}-w{width}-r{rep}.json'
                        case=infer(llm,tok,path,task,ids,config(base,plan,name,ids,width,variant,'timing'),variant,'timing')
                        case['same_candidates_as_full']=signatures(case)==signatures(references[variant])
                        case['reference_mode']='full' if width==4 else 'scaling-reference'
                        write(path,case)
                        if rep>=0:done+=1
                        else:warmups+=1
                        progress('timing',completed_measured=done,total_measured=1800,warmups=warmups,
                            benchmark=name,index=i,width=width,variant=variant)
    assert done==1800 and warmups==600,(done,warmups)
    write(ROOT/'timing-complete.json',dict(completed=True,measured=done,warmups=warmups,widths=[1,2,4,8]))


def main():
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM
    from large_eval import load_inputs
    plan=read(PLAN);base=read('configs/baseline.json');tasks,prompts=load_inputs()
    tok=AutoTokenizer.from_pretrained(Path('runs/baseline/model.path').read_text().strip(),local_files_only=True)
    plan['_eos']=sorted({tok.eos_token_id,tok.convert_tokens_to_ids('<|endoftext|>')})
    setup=stamp(tasks,prompts,base,plan)
    llm=LLM(model=Path('runs/baseline/model.path').read_text().strip(),dtype=base['dtype'],seed=plan['seed'],
        max_model_len=8384,max_num_seqs=8,max_num_batched_tokens=4096,enforce_eager=True,
        enable_sleep_mode=True,block_size=16,worker_extension_cls='beam4_worker.Beam4Worker',kv_cache_memory_bytes=2*2**30)
    llm.sleep(level=0,mode='wait');llm.release_kv_cache_memory()
    try:
        progress('smoke');smoke(llm,tok,tasks,prompts,base,plan)
        full(llm,tok,tasks,prompts,base,plan)
        timing(llm,tok,tasks,prompts,base,plan)
        for path,digest in setup['source_sha256'].items():assert sha(path)==digest,path
    finally:llm.wake_up(tags=['kv_cache','scheduling'])

if __name__=='__main__':main()
