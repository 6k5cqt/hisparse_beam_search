"""Frozen-pool GenPRM transfer pilot. No reference labels enter PRM inference."""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams, __version__ as vllm_version

ROOT = Path('runs/prm-longbench')
PLAN = Path('configs/prm-longbench.json')
SOURCE = Path('runs/self-eval-longbench/cases')
POOLS = ('step_logprob', 'self_eval')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.pending')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def key(tokens):
    return digest(np.asarray(tokens, dtype='<i4').tobytes())


def build_pool(method):
    # A carried finished candidate can have step_tokens=0. Keep the actual
    # nonempty generation boundary for reconstructing that candidate's ancestry.
    nodes, terminals = {}, {}
    for level in method['history']:
        for node in level['candidates']:
            tokens = tuple(node['token_ids'])
            if node['step_tokens']:
                if tokens in nodes:
                    assert nodes[tokens]['step_tokens'] == node['step_tokens']
                nodes[tokens] = node
            if node['done']:
                terminals[tokens] = node
    result = []
    needed = {}
    for tokens, node in sorted(terminals.items()):
        chain, current = [], tokens
        while current:
            ancestor = nodes[current]
            parent = current[:-ancestor['step_tokens']]
            chain.append(key(current))
            needed[key(current)] = dict(token_ids=current, parent_token_ids=parent)
            current = parent
        assert chain, 'Empty completed response'
        result.append(dict(token_ids=tokens, response=node['response'],
                           logprob=node['logprob'], chain=list(reversed(chain))))
    assert result
    return result, needed


def prepare_case(i, gen_tokenizer, prompts):
    raw = json.loads((SOURCE / f'{i:02d}.json').read_text())
    ids = prompts[i]
    assert digest(ids.tobytes()) == raw['document']['prompt_sha256']
    text = gen_tokenizer.decode(ids, skip_special_tokens=False)
    assert text.startswith('<|im_start|>user\n')
    message, suffix = text[len('<|im_start|>user\n'):].split('<|im_end|>', 1)
    assert suffix.startswith('\n<|im_start|>assistant\n')
    # Preserve every character of the retained document, question, and options;
    # remove only the generator's output-format instruction.
    question = message.rsplit('\n\nGive a brief explanation in at most three sentences.', 1)[0]
    assert question != message
    pools, needed = {}, {}
    for method in POOLS:
        pools[method], nodes = build_pool(raw['methods'][method])
        for k, node in nodes.items():
            if k in needed:
                assert needed[k] == node
            needed[k] = node
    return dict(index=i, document_id=raw['document']['id'],
                original_prompt_sha256=raw['document']['prompt_sha256'],
                source_sha256=digest((SOURCE / f'{i:02d}.json').read_bytes()),
                question=question, question_sha256=digest(question.encode()),
                pools=pools, needed=needed)


def score_prompts(llm, tokenizer, prompts, plan, depths):
    starts = [f"<analyze>\nLet's analyze the Paragraph {depth} step by step: " for depth in depths]
    analyze_prompts = [p + start for p, start in zip(prompts, starts, strict=True)]
    params = SamplingParams(temperature=0, seed=plan['seed'], max_tokens=plan['analysis_tokens'],
                            stop=['</analyze>'], include_stop_str_in_output=True)
    t0 = time.monotonic()
    analyses = llm.generate(analyze_prompts, params, use_tqdm=False)
    judgement = []
    for p, start, out in zip(prompts, starts, analyses, strict=True):
        # Explicit stage transition is the upstream analyze-only inference mode.
        rationale = out.outputs[0].text.split('</analyze>', 1)[0]
        judgement.append(p + start + rationale + '</analyze>\n<output>\n**Judgement**: $\\boxed{')
    labels = [tokenizer.encode(s, add_special_tokens=False) for s in ('Yes', 'No')]
    assert all(len(x) == 1 for x in labels)
    yes, no = [x[0] for x in labels]
    decisions = llm.generate(judgement, SamplingParams(temperature=0, max_tokens=1,
        logprobs=2, logprob_token_ids=[yes, no], seed=plan['seed']), use_tqdm=False)
    rows = []
    for p, analysis, decision in zip(analyze_prompts, analyses, decisions, strict=True):
        out, dec = analysis.outputs[0], decision.outputs[0]
        probs = dec.logprobs[0]
        y, n = probs[yes].logprob, probs[no].logprob
        # Exact requested logits, no missing top-k alternative approximation.
        lp = -float(np.logaddexp(0., n - y))
        assert math.isfinite(lp) and lp <= 0
        rows.append(dict(prompt_sha256=digest(p.encode()), input_tokens=len(analysis.prompt_token_ids),
                         analysis=out.text, analysis_token_ids=out.token_ids,
                         analysis_finish_reason=out.finish_reason,
                         analysis_truncated=out.finish_reason == 'length',
                         yes_logprob=y, no_logprob=n, log_p_yes=lp, p_yes=math.exp(lp),
                         judgement_token_ids=dec.token_ids, judgement_text=dec.text,
                         decision_input_tokens=len(decision.prompt_token_ids)))
    return rows, time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--output-dir', type=Path, help='Separate directory for reproducibility checks')
    args = ap.parse_args()
    plan = json.loads(PLAN.read_text())
    outdir = args.output_dir or ROOT / ('smoke' if args.smoke else 'cases')
    outdir.mkdir(parents=True, exist_ok=True)
    model = (ROOT / 'model.path').read_text().strip()
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    generator = AutoTokenizer.from_pretrained(Path('runs/baseline/model.path').read_text().strip(), local_files_only=True)
    prompts = np.load('runs/beam-longbench/prompts.npy', allow_pickle=False)
    setup = dict(plan=plan, model_path=model, model_config=json.loads(Path(model, 'config.json').read_text()),
                 generator=json.loads(Path('runs/baseline/model.json').read_text()),
                 source_setup_sha256=digest((SOURCE / 'setup.json').read_bytes()),
                 upstream_commit=subprocess.check_output(['git', '-C', 'third_party/GenPRM', 'rev-parse', 'HEAD'], text=True).strip(),
                 vllm=vllm_version, torch=torch.__version__, cuda=torch.version.cuda,
                 gpu=torch.cuda.get_device_name(), code_sha256=digest(Path(__file__).read_bytes()),
                 requested_kv_cache_bytes=6*2**30,
                 execution_mode='frozen completed-pool reranking; dense PRM; no generator invocation',
                 label_access='Reference answers excluded from prepare_case output and PRM prompts')
    if (outdir / 'setup.json').exists():
        assert json.loads((outdir / 'setup.json').read_text()) == setup
    save(outdir / 'setup.json', setup)
    shutil.copyfile(__file__, outdir / 'source.py')
    shutil.copyfile(PLAN, outdir / 'plan.json')
    (outdir / 'packages.lock').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    (outdir / 'gpu.txt').write_text(subprocess.check_output(['nvidia-smi', '-q'], text=True))
    llm = LLM(model=model, dtype='bfloat16', seed=plan['seed'], max_model_len=plan['max_model_len'],
              tensor_parallel_size=1, max_num_seqs=plan['max_num_seqs'], max_num_batched_tokens=4096,
              enforce_eager=True, enable_prefix_caching=True, kv_cache_memory_bytes=6*2**30)
    (outdir / 'gpu-loaded.txt').write_text(subprocess.check_output(['nvidia-smi', '-q'], text=True))
    if args.smoke:
        fixture_prompts = [tokenizer.apply_chat_template([
            {'role':'system', 'content':plan['system_prompt']},
            {'role':'user', 'content':f'Question: Document: Alice owns exactly three red books and two blue books.\nQuestion: How many books does Alice own?\n\nParagraph 1: {step}'}
        ], tokenize=False, add_generation_prompt=True) for step in ('Alice owns five books in total.', 'Alice owns one hundred books in total.')]
        scores, elapsed = score_prompts(llm, tokenizer, fixture_prompts, plan, [1, 1])
        save(outdir / 'fixture.json', dict(scores=scores, seconds=elapsed,
             distinguishes_correct_from_wrong=scores[0]['log_p_yes'] > scores[1]['log_p_yes']))
        print('FIXTURE', [(x['p_yes'], x['analysis_truncated']) for x in scores], flush=True)
    for i in range(1 if args.smoke else args.limit or plan['documents']):
        target = outdir / f'{i:02d}.json'
        if target.exists():
            continue
        case = prepare_case(i, generator, prompts)
        cache_file = outdir / f'{i:02d}-scores.json'
        scores = json.loads(cache_file.read_text()) if cache_file.exists() else {}
        pending = [(k, n) for k, n in case['needed'].items() if k not in scores]
        elapsed = 0.
        for offset in range(0, len(pending), plan['batch_size']):
            batch = pending[offset:offset+plan['batch_size']]
            inputs, depths = [], []
            for k, node in batch:
                chain, current = [], k
                while current in case['needed']:
                    anc = case['needed'][current]
                    chunk = anc['token_ids'][len(anc['parent_token_ids']):]
                    chain.append(generator.decode(chunk, skip_special_tokens=True))
                    current = key(anc['parent_token_ids'])
                chain.reverse()
                paragraphs = '\n\n'.join(f'Paragraph {j+1}: {s}' for j,s in enumerate(chain))
                messages = [{'role':'system', 'content':plan['system_prompt']},
                            {'role':'user', 'content':'Question: ' + case['question'] + '\n\n' + paragraphs}]
                inputs.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
                depths.append(len(chain))
            values, seconds = score_prompts(llm, tokenizer, inputs, plan, depths)
            elapsed += seconds
            for (k, node), value in zip(batch, values, strict=True):
                scores[k] = dict(node, **value, accounted_inference_seconds=seconds/len(batch))
            save(cache_file, scores)
            print(f'Doc {i:02d} scored {len(scores)}/{len(case["needed"])} steps; batch {seconds:.2f}s', flush=True)
        selected = {}
        for method, pool in case['pools'].items():
            for n in pool:
                n['log_rewards'] = [scores[k]['log_p_yes'] for k in n['chain']]
                n['score'] = sum(n['log_rewards']) / len(n['log_rewards'])
            ranked = sorted(pool, key=lambda n: (-n['score'], n['token_ids']))
            selected[method] = dict(winner=ranked[0], candidates=ranked)
        case.pop('question')
        case.pop('needed')
        case.pop('pools')
        save(target, dict(**case, selected=selected, inference_seconds_this_process=elapsed,
             setup_sha256=digest((outdir / 'setup.json').read_bytes())))
        print(f'FINISHED document {i:02d}, pools {[len(x["candidates"]) for x in selected.values()]}', flush=True)


if __name__ == '__main__':
    main()
