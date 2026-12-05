"""Extend the frozen Countdown/BIRD background baseline to beam widths 1,2,4,8."""
import argparse
import hashlib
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

ROOT = Path('runs/background-beam-1248')
PRIOR = Path('runs/large-countdown-bird')
PLAN = Path('configs/background-beam-1248.json')
NAMES = ('countdown', 'bird')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()


def progress(stage, **values):
    write(ROOT/'progress.json', dict(stage=stage, updated_at=now(), **values))


def validate():
    import numpy as np
    from large_eval import load_inputs, make_config
    prior = read(PRIOR/'full/setup.json')
    recovery = read(PRIOR/'timing-recovery-validation.json')
    assert recovery['passed'] and recovery['candidate_parity']
    sources = {}
    for path, original in prior['source_sha256'].items():
        expected = recovery['worker_sha256'] if path == 'src/large_eval_worker.py' else original
        assert sha(path) == expected, path
        sources[path] = expected
    assert read(PRIOR/'full-complete.json')['completed']
    tasks, prompts = load_inputs()
    base = read('configs/baseline.json')
    config_plan = dict(read(PRIOR/'plan.json'), _eos=[151643, 151645])
    manifest = []
    for name in NAMES:
        for kind, filename in [('tasks', 'tasks.json'), ('prompts', 'prompts.npz')]:
            assert sha(PRIOR/'inputs'/name/filename) == prior['input_sha256'][name][kind]
        for i, task in enumerate(tasks[name]):
            ids = prompts[name][str(i)]
            assert hashlib.sha256(ids.tobytes()).hexdigest() == task['prompt_sha256']
            eligibility = []
            for width in (1, 8):
                path = PRIOR/'full'/name/f'{i:04d}-a-w{width}.json'
                case = read(path)
                assert case['task'] == task and 'evaluation' in case
                assert case['config'] == make_config(base, config_plan, name, ids, width, 'a', 'full')
                assert path.with_suffix('.npz').exists()
                eligibility.append(case['evaluation']['scorable'])
                manifest.append(dict(benchmark=name, index=i, width=width, path=str(path),
                    sha256=sha(path), trace_sha256=sha(path.with_suffix('.npz'))))
            assert eligibility[0] == eligibility[1], (name, i, 'eligibility mismatch')
    write(ROOT/'reuse-manifest.json', manifest)
    result = dict(passed=True, updated_at=now(), reused_cases=len(manifest),
        task_counts={n:len(tasks[n]) for n in NAMES}, prior_setup_sha256=sha(PRIOR/'full/setup.json'),
        input_sha256=prior['input_sha256'], source_sha256=sources,
        worker_change='Previously validated gc.collect only for latency_mode; instrumented full path unchanged')
    write(ROOT/'reuse-validation.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return tasks, prompts


def run():
    import numpy as np
    import torch
    import vllm
    import background_bird as bird
    from transformers import AutoTokenizer
    from vllm import LLM
    from large_eval import make_config, run_case, signatures
    from large_eval_data import grade
    tasks, prompts = validate()
    plan = read(PLAN)
    model = Path('runs/baseline/model.path').read_text().strip()
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    plan['_eos'] = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|endoftext|>')})
    base = read('configs/baseline.json')
    prior_setup = read(PRIOR/'full/setup.json')
    assert torch.__version__ == prior_setup['torch'] and torch.version.cuda == prior_setup['cuda']
    assert vllm.__version__ == prior_setup['vllm']
    source_paths = list(read(ROOT/'reuse-validation.json')['source_sha256']) + [
        'src/beam_power2_eval.py', 'src/summarize_beam_power2.py', 'src/render_beam_power2.py',
        'src/run_beam_power2.sh', str(PLAN)]
    setup = dict(plan=plan, model=read('runs/baseline/model.json'),
        vllm=vllm.__version__, vllm_commit=Path('runs/baseline/vllm.commit').read_text().strip(),
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        source_sha256={p:sha(p) for p in source_paths}, input_sha256=prior_setup['input_sha256'])
    assert setup['model'] == prior_setup['model']
    if (ROOT/'setup.json').exists():
        assert read(ROOT/'setup.json') == setup, 'Frozen setup changed'
    write(ROOT/'setup.json', setup)
    for path in source_paths:
        destination = ROOT/'sources'/path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    (ROOT/'packages.lock').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    (ROOT/'gpu.txt').write_text(subprocess.check_output(['nvidia-smi', '-q'], text=True))
    llm = LLM(model=model, dtype=base['dtype'], seed=plan['seed'],
        max_model_len=plan['input_tokens']+plan['bird']['max_output_tokens'], max_num_seqs=8,
        max_num_batched_tokens=4096, enforce_eager=True, enable_sleep_mode=True,
        block_size=base['quest_page_tokens'], worker_extension_cls='large_eval_worker.LargeEvalWorker',
        kv_cache_memory_bytes=2*2**30)
    llm.sleep(level=0, mode='wait')
    llm.release_kv_cache_memory()
    try:
        progress('smoke')
        checks = []
        for name in NAMES:
            task, ids = tasks[name][0], prompts[name]['0']
            for width in (1, 2, 4, 8):
                cfg = make_config(base, plan, name, ids, width, 'a', 'full')
                case = run_case(llm, tokenizer, ROOT/'smoke'/name/f'0000-a-w{width}.json', task, ids, cfg, 'full')
                assert 0 < len(case['candidates']) <= width
                assert all(0 <= r['duplicate_host_to_gpu_bytes'] <= r['host_to_gpu_bytes'] for r in case['trace'])
                if width in (1, 8):
                    old = read(PRIOR/'full'/name/f'0000-a-w{width}.json')
                    assert signatures(case) == signatures(old), (name, width, 'candidate mismatch')
                    assert [c['score'] for c in case['candidates']] == [c['score'] for c in old['candidates']]
                    assert [r.get('selected_pages_sha256') for r in case['trace']] == [r.get('selected_pages_sha256') for r in old['trace']]
                checks.append(dict(benchmark=name, width=width, passed=True, old_output_exact=width in (1,8)))
        write(ROOT/'smoke-pass.json', dict(passed=True, checks=checks, updated_at=now()))
        done = 0
        total = sum(map(len, tasks.values()))*2
        started = time.monotonic()
        for i in range(max(map(len, tasks.values()))):
            for name in NAMES:
                if i >= len(tasks[name]):
                    continue
                task, ids = tasks[name][i], prompts[name][str(i)]
                original = read(PRIOR/'full'/name/f'{i:04d}-a-w1.json')
                gold = None
                widths = [2, 4]
                random.Random(plan['seed']+i).shuffle(widths)
                for width in widths:
                    target = ROOT/'full'/name/f'{i:04d}-a-w{width}.json'
                    target.parent.mkdir(parents=True, exist_ok=True)
                    cfg = make_config(base, plan, name, ids, width, 'a', 'full')
                    if i == 0 and not target.exists():
                        shutil.copyfile(ROOT/'smoke'/name/target.name, target)
                        shutil.copyfile((ROOT/'smoke'/name/target.name).with_suffix('.npz'), target.with_suffix('.npz'))
                    case = run_case(llm, tokenizer, target, task, ids, cfg, 'full')
                    if 'evaluation' not in case:
                        if name == 'bird' and gold is None:
                            if not original['evaluation']['scorable']:
                                gold = (None, original['evaluation']['gold_error'])
                            else:
                                for attempt in range(3):
                                    gold = bird.execute(task['database'], task['gold_sql'])
                                    if gold[1] is None:
                                        break
                                assert gold[1] is None, (name, i, 'Previously scorable gold failed', gold[1])
                        case['evaluation'] = grade(name, task, case['candidates'], gold_result=gold)
                        assert case['evaluation']['scorable'] == original['evaluation']['scorable']
                        case['eligibility_source'] = str(PRIOR/'full'/name/f'{i:04d}-a-w1.json')
                        write(target, case)
                    done += 1
                    progress('full', completed_new_jobs=done, total_new_jobs=total, reused_jobs=total,
                        current_benchmark=name, current_index=i, current_width=width,
                        elapsed_seconds=time.monotonic()-started, last_completed=str(target))
                if done % 100 == 0:
                    subprocess.run([sys.executable, 'src/summarize_beam_power2.py', '--partial'], check=True)
        for p, digest in setup['source_sha256'].items():
            assert sha(p) == digest, p
        write(ROOT/'full-complete.json', dict(completed=True, new_jobs=done, reused_jobs=total,
            expected_new_jobs=total, updated_at=now()))
    finally:
        llm.wake_up(tags=['kv_cache', 'scheduling'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['validate', 'run'])
    args = parser.parse_args()
    if args.stage == 'validate':
        validate()
    else:
        run()
