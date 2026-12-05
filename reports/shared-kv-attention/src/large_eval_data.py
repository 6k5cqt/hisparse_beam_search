"""Frozen Countdown holdout and eligible BIRD dev coverage for large ABC evaluation."""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

import background_bird as bird
from background_benchmarks import make_prompt
from countdown_verifier import verify
from context_memory import write_json

ROOT=Path('runs/large-countdown-bird')
PLAN=Path('configs/large-countdown-bird.json')


def prepare_countdown(plan,tokenizer):
    cfg=plan['countdown']
    source=hf_hub_download(cfg['dataset'],'data/train-00000-of-00001.parquet',repo_type='dataset',revision=cfg['revision'],local_files_only=True)
    table=pq.read_table(source,columns=['nums','target'])
    prior=json.loads(Path('runs/beam-countdown/tasks.json').read_text())
    support=json.loads(Path('runs/beam-countdown/support.json').read_text())
    excluded={tuple(sorted(t['numbers'])) for t in prior+support}
    selected=[]
    counts=Counter()
    seen=set(excluded)
    for idx in np.random.default_rng(plan['seed']).permutation(len(table)):
        numbers=table['nums'][int(idx)].as_py()
        target=table['target'][int(idx)].as_py()
        k=tuple(sorted(numbers)); size=len(numbers)
        if size not in cfg['operands'] or k in seen or counts[size]>=cfg['per_operand_count']: continue
        seen.add(k); counts[size]+=1
        selected.append(dict(id=f'countdown-{idx}',source_row=int(idx),numbers=numbers,target=target,operand_count=size,split='new_holdout'))
        if len(selected)==cfg['documents']:break
    assert dict(counts)=={n:cfg['per_operand_count'] for n in cfg['operands']}
    encode=lambda t:tokenizer.encode(t,add_special_tokens=False,verbose=False)
    def problem(ns,target):return f"Numbers: {', '.join(map(str,ns))}; target: {target}\nExpression:"
    examples=[]
    for row in support:
        assert verify(row['solution'],row['numbers'],row['target'])
        examples.append(encode(f"{problem(row['numbers'],row['target'])} {row['solution'][1:-1]}\n"))
    instructions=('Solve Countdown numbers puzzles. Write one arithmetic expression using each '
        'given number exactly once and only +, -, *, / and parentheses. Your expression '
        'must equal the target. Output the expression only. The following solved examples '
        'use the same rules.\n')
    newline=encode('\n'); assert len(newline)==1
    prompts=[]
    for row in selected:
        text=instructions+'__AISYS_EXAMPLES__'+'\nSolve this new puzzle.\n'+problem(row['numbers'],row['target'])
        chat=tokenizer.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        left,right=map(encode,chat.split('__AISYS_EXAMPLES__'))
        room=plan['input_tokens']-len(left)-len(right)
        archive=[]
        for example in examples:
            if len(archive)+len(example)>room:break
            archive.extend(example)
        assert 0<=room-len(archive)<60
        prompts.append(np.asarray(left+archive+newline*(room-len(archive))+right,dtype='<i4'))
    return selected,prompts,dict(source_revision=cfg['revision'],excluded_prior_multisets=len(excluded),new_test_multisets=len(selected),operand_counts=dict(counts),support_source_sha256=hashlib.sha256(Path('runs/beam-countdown/support.json').read_bytes()).hexdigest())


def prepare_bird(plan,tokenizer):
    source=json.loads((bird.ROOT/'dev.json').read_text())
    exposed={r['id'] for r in json.loads(Path('runs/background-bird/tasks.json').read_text())}
    cache={}; tasks=[]; prompts=[]; rejected=[]
    for row in sorted(source,key=lambda r:r['question_id']):
        db=row['db_id']
        if db not in cache:cache[db]=bird.schema_context(db)
        schema,samples=cache[db]
        head=('You are given a SQLite database. Write one read-only SELECT query that '
              'answers the question. Return only SQL.\n\nDatabase schema and column descriptions:\n'+schema+'\n\nExample database rows:\n')
        tail=f"\n\nQuestion: {row['question']}\nEvidence: {row['evidence']}\nAnswer with a single SQL query."
        try:ids=make_prompt(tokenizer,head,tail,samples,plan['input_tokens'],16)
        except ValueError:
            rejected.append(dict(id=row['question_id'],database=db,difficulty=row['difficulty'],reason='Complete schema/question exceeds fixed 8192-token budget'))
            continue
        tasks.append(dict(id=row['question_id'],database=db,difficulty=row['difficulty'],gold_sql=row['SQL'],prior_pilot_exposed=row['question_id'] in exposed))
        prompts.append(ids)
    return tasks,prompts,dict(source_questions=len(source),eligible_questions=len(tasks),excluded_questions=rejected,
        eligibility_rule='Input fit only; no gold SQL execution or model correctness used to select questions',
        by_difficulty=dict(Counter(r['difficulty'] for r in tasks)),by_database=dict(Counter(r['database'] for r in tasks)),
        prior_pilot_exposed=sum(r['prior_pilot_exposed'] for r in tasks),dev_json_sha256=hashlib.sha256((bird.ROOT/'dev.json').read_bytes()).hexdigest())


def grade(name,task,candidates,gold_result=None):
    if name=='countdown':
        valid=[verify(c['response'],task['numbers'],task['target']) for c in candidates]
        selected=next((i for i,x in enumerate(valid) if x),0)
        return dict(correct=valid[selected],top1_correct=valid[0],any_correct=any(valid),selected_candidate=selected,
                    executable_candidates=sum(valid),candidate_count=len(valid),scorable=True,selected_response=candidates[selected]['response'])
    # Selection is fully determined before reference SQL is executed.
    votes=Counter(); indices={}; seen=set(); checks=[]
    for index,candidate in enumerate(candidates):
        text=candidate['response'].strip()
        match=re.search(r'\x60{3}(?:sql)?\s*(.*?)\x60{3}',text,re.I|re.S)
        sql=match.group(1).strip() if match else text
        result,error=bird.execute(task['database'],sql)
        checks.append(dict(sql=sql,executable=error is None,error=error,result=result))
        normalized=sql.strip().rstrip(';')
        if error is None and normalized not in seen:
            seen.add(normalized);votes[result]+=1;indices.setdefault(result,index)
    selected=indices[max(votes,key=lambda rows:(votes[rows],-indices[rows]))] if votes else 0
    gold,error=gold_result if gold_result is not None else bird.execute(task['database'],task['gold_sql'])
    valid=[c['executable'] and c['result']==gold for c in checks] if error is None else [None]*len(checks)
    return dict(correct=valid[selected],top1_correct=valid[0],any_correct=any(valid) if error is None else None,
                scorable=error is None,gold_error=error,selected_candidate=selected,
                executable_candidates=sum(c['executable'] for c in checks),candidate_count=len(checks),
                selected_executable=checks[selected]['executable'],selected_response=checks[selected]['sql'],
                execution_errors=[c['error'] for c in checks])


def prepare():
    plan=json.loads(PLAN.read_text())
    tok=AutoTokenizer.from_pretrained(Path('runs/baseline/model.path').read_text().strip(),local_files_only=True)
    for name,fn in [('countdown',prepare_countdown),('bird',prepare_bird)]:
        folder=ROOT/'inputs'/name;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'tasks.json').exists():continue
        tasks,prompts,coverage=fn(plan,tok)
        for task,ids in zip(tasks,prompts,strict=True):
            assert 0<len(ids)<=plan['input_tokens'] and len(ids)%16==0
            task.update(prompt_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),input_tokens=len(ids))
        np.savez(folder/'prompts.npz',**{str(i):ids for i,ids in enumerate(prompts)})
        write_json(folder/'tasks.json',tasks);write_json(folder/'coverage.json',coverage)
        print(name,len(tasks),coverage.get('by_difficulty',coverage.get('operand_counts')),flush=True)
    selection={}
    rng=random.Random(plan['seed']+1)
    for name in ['countdown','bird']:
        tasks=json.loads((ROOT/'inputs'/name/'tasks.json').read_text())
        groups={}
        for i,t in enumerate(tasks):groups.setdefault(str(t['operand_count'] if name=='countdown' else t['difficulty']),[]).append(i)
        chosen=[];scaling=[]
        for key,group in sorted(groups.items()):
            if name=='bird':group=[i for i in group if not tasks[i]['prior_pilot_exposed']]
            rng.shuffle(group)
            n=plan['timing']['primary_countdown']//2 if name=='countdown' else plan['timing']['primary_bird_per_difficulty']
            chosen.extend(group[:n])
            scaling.extend(group[:plan["timing"]["scaling_per_benchmark"]//len(groups)])
        selection[name]=dict(primary=sorted(chosen),scaling=sorted(scaling))
    write_json(ROOT/'timing-selection.json',selection)


if __name__=='__main__':prepare()
