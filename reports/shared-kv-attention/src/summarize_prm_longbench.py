"""Score fixed PRM selections after inference. Reference labels are used here only."""
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path('runs/prm-longbench')


def read(p):
    return json.loads(Path(p).read_text())


def prediction(text):
    matches = re.findall(r'The correct answer is\s*(?:\(([A-D])\)|([A-D])\b)', text.replace('*', ''), re.I)
    return (matches[-1][0] or matches[-1][1]).upper() if matches else None


def paired(a, b):
    gain = sum(not x and y for x, y in zip(a, b, strict=True))
    loss = sum(x and not y for x, y in zip(a, b, strict=True))
    n = gain + loss
    return dict(gains=gain, losses=loss,
                exact_mcnemar_p=min(1., 2*sum(math.comb(n, k) for k in range(min(gain, loss)+1))/2**n) if n else 1.)


def auc(positive, negative):
    return sum((p > n) + .5*(p == n) for p in positive for n in negative)/(len(positive)*len(negative)) if positive and negative else None


def main():
    plan = read('configs/prm-longbench.json')
    files = sorted((ROOT / 'cases').glob('[0-9][0-9].json'))
    assert len(files) == plan['documents'], f'Incomplete: {len(files)}'
    results = [read(p) for p in files]
    truth = read('runs/beam-longbench/documents.json')
    summary, detail = {}, []
    baseline = [read(f'runs/beam-longbench/cases/{i:02d}-w1.json')['correct'] for i in range(len(results))]
    summary['greedy'] = dict(correct=sum(baseline), total=len(results))
    steps = []
    matched_old, matched_prm = [], []
    for i, result in enumerate(results):
        assert result['index'] == i and result['document_id'] == truth[i]['id']
        source = Path(f'runs/self-eval-longbench/cases/{i:02d}.json')
        assert result['source_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert result['original_prompt_sha256'] == truth[i]['prompt_sha256']
        scored = read(ROOT / f'cases/{i:02d}-scores.json')
        steps.extend(scored.values())
        seen = set()
        import numpy as np
        for level in read(source)['methods']['self_eval']['history']:
            for node in level['candidates']:
                k = hashlib.sha256(np.asarray(node['token_ids'], dtype='<i4').tobytes()).hexdigest()
                if k in scored and k not in seen and node['step_tokens'] and node['p_yes']:
                    seen.add(k)
                    matched_old.append(node['p_yes'][-1])
                    matched_prm.append(scored[k]['p_yes'])
    for pool in ('step_logprob', 'self_eval'):
        old, control, new, oracle = [], [], [], []
        pos, neg, by_doc_auc = [], [], []
        for i, result in enumerate(results):
            answer = truth[i]['answer']
            original = read(f'runs/self-eval-longbench/cases/{i:02d}.json')['methods'][pool]
            selected = result['selected'][pool]
            correct = prediction(selected['winner']['response']) == answer
            old.append(original['correct'])
            original_terminals = {tuple(n['token_ids']): n for level in original['history']
                                  for n in level['candidates'] if n['done']}
            def control_score(candidate):
                n = original_terminals[tuple(candidate['token_ids'])]
                return n['score']
            control_winner = sorted(selected['candidates'], key=lambda n: (-control_score(n), n['token_ids']))[0]
            control.append(prediction(control_winner['response']) == answer)
            new.append(correct)
            oracle.append(any(prediction(n['response']) == answer for n in selected['candidates']))
            p = [n['score'] for n in selected['candidates'] if prediction(n['response']) == answer]
            n = [n['score'] for n in selected['candidates'] if prediction(n['response']) != answer]
            pos.extend(p)
            neg.extend(n)
            a = auc(p, n)
            if a is not None:
                by_doc_auc.append(a)
            detail.append(dict(index=i, pool=pool, answer=answer,
                               original_prediction=original['prediction'], original_correct=old[-1],
                               fixed_control_prediction=prediction(control_winner['response']), fixed_control_correct=control[-1],
                               prm_prediction=prediction(selected['winner']['response']), prm_correct=correct,
                               oracle_correct=oracle[-1], candidates=len(selected['candidates']),
                               winner_score=selected['winner']['score']))
        summary[pool] = dict(original_correct=sum(old), fixed_pool_control_correct=sum(control), prm_correct=sum(new), total=len(new),
            fixed_pool_comparison=paired(control,new),
            completed_pool_oracle_correct=sum(oracle), matched_comparison=paired(old,new),
            versus_greedy=paired(baseline,new),
            completed_candidate_auroc=auc(pos,neg),
            mean_within_question_auroc=statistics.mean(by_doc_auc) if by_doc_auc else None,
            questions_with_correct_and_wrong_candidates=len(by_doc_auc),
            original_correct_flags=old, prm_correct_flags=new)
    summary['step_diagnostics'] = dict(unique_scored_steps=len(steps),
        analysis_output_tokens=sum(len(s['analysis_token_ids']) for s in steps),
        decision_output_tokens=sum(len(s['judgement_token_ids']) for s in steps),
        analysis_truncated=sum(s['analysis_truncated'] for s in steps),
        p_yes_median=statistics.median(s['p_yes'] for s in steps),
        p_yes_min=min(s['p_yes'] for s in steps), p_yes_max=max(s['p_yes'] for s in steps),
        fraction_ge_099=sum(s['p_yes'] >= .99 for s in steps)/len(steps),
        analysis_input_token_range=[min(s['input_tokens'] for s in steps), max(s['input_tokens'] for s in steps)],
        evaluation_wall_seconds=sum(s['accounted_inference_seconds'] for s in steps),
        caveat='Wall time shared across the two candidate pools; includes resumed batches via persisted per-batch timing')
    summary['matched_step_confidence'] = dict(count=len(matched_old),
        old_fraction_ge_099=sum(p >= .99 for p in matched_old)/len(matched_old),
        prm_fraction_ge_099=sum(p >= .99 for p in matched_prm)/len(matched_prm))
    smoke = read(ROOT / 'smoke/00-scores.json')
    full = read(ROOT / 'cases/00-scores.json')
    summary['smoke_full_replay'] = dict(steps=len(smoke),
        max_absolute_log_p_yes_difference=max(abs(smoke[k]['log_p_yes']-full[k]['log_p_yes']) for k in smoke),
        all_analysis_token_ids_equal=all(smoke[k]['analysis_token_ids']==full[k]['analysis_token_ids'] for k in smoke),
        fixture=read(ROOT / 'smoke/fixture.json')['distinguishes_correct_from_wrong'])
    summary['smoke_full_replay']['all_prompt_hashes_equal'] = all(smoke[k]['prompt_sha256']==full[k]['prompt_sha256'] for k in smoke)
    smoke_result = read(ROOT / 'smoke/00.json')
    summary['smoke_full_replay']['winner_tokens_equal_in_both_pools'] = all(smoke_result['selected'][p]['winner']['token_ids']==results[0]['selected'][p]['winner']['token_ids'] for p in ('step_logprob','self_eval'))
    if (ROOT / 'replay/00-scores.json').exists():
        replay = read(ROOT / 'replay/00-scores.json')
        result = read(ROOT / 'replay/00.json')
        summary['same_condition_first_case_replay'] = dict(steps=len(replay),
            max_absolute_log_p_yes_difference=max(abs(replay[k]['log_p_yes']-full[k]['log_p_yes']) for k in replay),
            all_analysis_token_ids_equal=all(replay[k]['analysis_token_ids']==full[k]['analysis_token_ids'] for k in replay),
            all_prompt_hashes_equal=all(replay[k]['prompt_sha256']==full[k]['prompt_sha256'] for k in replay),
            winner_tokens_equal_in_both_pools=all(result['selected'][p]['winner']['token_ids']==results[0]['selected'][p]['winner']['token_ids'] for p in ('step_logprob','self_eval')))
    summary['details'] = detail
    (ROOT / 'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    lines = [
        '# LongBench v2: 학습된 GenPRM으로 기존 후보 재평가', '',
        '[보고서 색인](README.md) · [이전 자기평가](10-self-eval-longbench.md) · [기존 beam 비교](04-beam-longbench.md)', '',
        '## 결과', '',
        '| 고정된 후보 집합 | 기존 온라인 선택 | 같은 pool·기존 점수 재선택 | PRM 선택 | 후보에 정답 존재 |',
        '| --- | --- | --- | --- | --- |']
    for pool in ('step_logprob','self_eval'):
        s=summary[pool]
        lines.append(f'| {pool} | {s["original_correct"]}/24 | {s["fixed_pool_control_correct"]}/24 | {s["prm_correct"]}/24 | {s["completed_pool_oracle_correct"]}/24 |')
    d = summary['step_diagnostics']
    lines += ['', '기존 greedy는 8/24다. 각 행은 해당 방법의 모든 라운드에서 생성된 고유 완료 후보를 고정하고 재평가했다. 두 집합은 합치지 않았다. 기존 선택은 온라인 탐색에서 남은 최종 후보 중의 선택이고, 이번 재평가는 과거 라운드에서 탈락한 완료 후보도 포함하므로 선택 시점의 후보 가용성은 다를 수 있다. 이를 분리하기 위해 같은 완료 pool을 기존 점수로 다시 선택한 대조군도 계산했다. 주 비교는 이 고정 pool 대조군과 PRM 선택이다.', '',
        '## 판단과 후속 범위', '',
        '두 고정 pool 모두 기존 점수 대조군과 PRM 선택이 5/24로 같았고, greedy 8/24를 넘지 못했다. 이 설정에서 온라인 PRM 가지치기로 확장할 품질 근거는 얻지 못해 이번 실행은 후보 재평가까지 진행했다.', '',
        '같은 단계에서 점수 포화는 감소했지만 정답 선택의 순이득으로 이어지지 않았다. 분석 길이 제한, 반복 출력, 수학 학습 모델의 문서 QA 전이가 한계다. 후속 실험에서는 별도 개발 문항에서 문서 근거 판단 능력과 충분한 분석 예산을 검증한 뒤 온라인 탐색을 비교해야 한다.', '',
        '## 설정과 재현', '',
        '- 생성 모델·후보·입력은 실험 10 원본을 재사용했다. 추가 후보 생성이나 PRM 학습은 하지 않았다.',
        f'- 평가 모델: `GenPRM/GenPRM-1.5B`, revision `{plan["model_revision"]}`, BF16. 모델 설정의 context 한도는 131,072토큰이며 실행 한도는 24,576토큰이다.',
        '- Skywork 1.5B와 Qwen Math PRM 7B는 기본 context 설정이 4,096이어서 이 16K 비교에서 제외했다. RoPE 연장이나 문서 추가 절단은 하지 않았다.',
        '- 기존 16,384 Qwen3 토큰 입력의 보존된 문서·질문·선택지를 그대로 복원하고 PRM tokenizer로 다시 인코딩했다. 생성용 출력 형식 지시문만 제거했다. 입력 해시와 문항 ID를 전부 확인했다.',
        '- 공식 GenPRM analyze-only 방식을 문서 QA로 적용했다. 이전 해결 단계와 마지막 평가 대상을 제공하고, 최대 512토큰 분석 뒤 boxed Yes/No 판단 위치의 두 토큰 log-prob를 정확하게 요청했다. code verification과 외부 도구 실행은 하지 않았다.',
        '- chat template은 모델 카드 예제와 같이 `add_generation_prompt=True`를 사용했다. 공식 예제의 sampling 대신 greedy, seed 42, 평가 샘플 1개를 사용했다. 분석 종료 경계에 도달하지 않으면 512토큰에서 끊고 명시적으로 판단 단계로 전환했다. 이전 PRM 비평은 다음 단계 입력에 넣지 않고 해결 단계만 제공했다. 공식 벤치마크 설정의 완전 재현은 아니다.',
        '- 점수는 비어 있지 않은 생성 단계별 `mean(log P(Yes))`. EOS만 생성한 단계는 중복 가산하지 않았다. 동점은 생성 토큰열 사전순으로 처리했다. 정답을 사용한 설정 탐색은 하지 않았다.',
        '- 정답 라벨은 입력 준비 함수의 반환값과 PRM prompt에서 제외했고, 별도 집계 단계에서 최종 객관식 답만 채점했다. 중간 단계의 정답 라벨은 없다.',
        '- PRM은 별도 프로세스에서 dense attention, prefix caching, KV cache 6 GiB로 실행했다. 생성 모델과 동시 탑재하거나 Quest/HiSparse beam에 통합한 실행은 아니다.', '',
        '```bash', 'source configs/env.sh', 'bash src/run_prm_longbench.sh --smoke > runs/prm-longbench/smoke.log 2>&1',
        'bash src/run_prm_longbench.sh > runs/prm-longbench/run.log 2>&1',
        '.venv-quest/bin/python src/summarize_prm_longbench.py', '```', '',
        '현재 드라이버에는 실행 후 검증을 위해 `--output-dir` 옵션을 추가했다. 본실행 당시 코드 스냅샷은 `runs/prm-longbench/cases/source.py`에 있다. 현재 코드로 재현할 때는 `--output-dir runs/prm-longbench/reproduction`처럼 비어 있는 별도 출력 폴더를 지정한다. 기존 setup과 코드 해시가 다른 경우 원본 결과에 덮어쓰지 않도록 실행을 거부한다.', '',
        '## 진단과 해석 범위', '',
        f'- 고유 단계 {d["unique_scored_steps"]}개, 분석 출력 {d["analysis_output_tokens"]:,}토큰. 분석 한도 도달 {d["analysis_truncated"]}개.',
        f'- P(Yes) 중앙값 {d["p_yes_median"]:.6f}, 0.99 이상 비율 {100*d["fraction_ge_099"]:.1f}%.',
        f'- 분석 입력 길이 {d["analysis_input_token_range"][0]:,}–{d["analysis_input_token_range"][1]:,} PRM 토큰. 두 pool의 공통 단계 평가를 공유한 평가 시간 합계 {d["evaluation_wall_seconds"]:.1f}초. 모델 로딩은 제외한다.',
        '- 분석 출력 일부에서 문장 반복과 평가 대신 자체 답 생성이 관찰됐다. 원본 분석 출력을 함께 보존했다.',
        '- GenPRM은 수학 데이터로 학습된 모델이다. 긴 입력을 수용하는 설정은 긴 문서 QA 평가 능력을 보장하지 않는다. 이 결과는 문서 QA로의 zero-shot 전이 파일럿이다.',
        '- 후보의 최종 정답 여부로 계산한 AUROC는 중간 단계 평가 정확도가 아니다. 후보 간 상대 순위의 진단이며 정답 확률 보정 결과도 아니다.',
        '- 24문항은 이전과 같은 탐색용 표본이다. 추가 계산량이 들며 동일 시간·연산량 비교가 아니다. 온라인 PRM beam search의 품질이나 KV 공유 효과로 일반화하지 않는다.', '']
    c = summary['matched_step_confidence']
    lines.append(f'- 같은 자기평가 후보 단계 {c["count"]}개에서 0.99 이상 점수 비율: 기존 자기평가 {100*c["old_fraction_ge_099"]:.1f}%, GenPRM {100*c["prm_fraction_ge_099"]:.1f}%. 표본을 일치시킨 포화 진단이다.')
    r = summary['smoke_full_replay']
    lines.append(f'- 첫 문항 smoke/본실행의 {r["steps"]}단계 재실행: 분석 토큰열 전부 일치={r["all_analysis_token_ids_equal"]}, log P(Yes) 최대 차이={r["max_absolute_log_p_yes_difference"]}. 단순 정오 fixture 구분={r["fixture"]}.')
    lines.append(f'- Smoke와 본실행의 입력 prompt 해시는 전부 일치했고 두 pool의 선택 후보도 같았다. 다만 fixture 평가를 먼저 수행한 smoke와 본실행 사이에 분석 토큰과 점수는 달라졌으므로 bitwise 재현성을 가정하지 않는다.')
    if 'same_condition_first_case_replay' in summary:
        a = summary['same_condition_first_case_replay']
        lines.append(f'- Fixture 없이 본실행과 같은 조건으로 첫 문항을 추가 반복: 분석 토큰열 전부 일치={a["all_analysis_token_ids_equal"]}, log P(Yes) 최대 차이={a["max_absolute_log_p_yes_difference"]}, 입력 해시 전부 일치={a["all_prompt_hashes_equal"]}, 두 pool 선택 후보 일치={a["winner_tokens_equal_in_both_pools"]}. 24문항 전체 반복 검증은 아니다. [원본](../runs/prm-longbench/replay/)')
    for pool in ('step_logprob','self_eval'):
        s=summary[pool]
        lines.append(f'- {pool}: 고정 pool 대조군 대비 새 정답 {s["fixed_pool_comparison"]["gains"]}건, 새 오답 {s["fixed_pool_comparison"]["losses"]}건, exact McNemar p={s["fixed_pool_comparison"]["exact_mcnemar_p"]:.4f}. 기존 온라인 선택 대비 새 정답 {s["matched_comparison"]["gains"]}건, 새 오답 {s["matched_comparison"]["losses"]}건, exact McNemar p={s["matched_comparison"]["exact_mcnemar_p"]:.4f}. 정오 후보가 함께 있는 {s["questions_with_correct_and_wrong_candidates"]}문항의 문항 내 AUROC 평균 {s["mean_within_question_auroc"]}.')
    lines += ['', '## 문항별 결과', '', '| 문항 | 정답 | step log-prob | 해당 pool PRM | 자기평가 | 해당 pool PRM |', '| --- | --- | --- | --- | --- | --- |']
    for i in range(len(results)):
        a,b=[next(r for r in detail if r['index']==i and r['pool']==p) for p in ('step_logprob','self_eval')]
        def fmt(pred, correct): return f'{pred} ({"O" if correct else "X"})'
        lines.append(f'| {i:02d} | {a["answer"]} | {fmt(a["original_prediction"],a["original_correct"])} | {fmt(a["prm_prediction"],a["prm_correct"])} | {fmt(b["original_prediction"],b["original_correct"])} | {fmt(b["prm_prediction"],b["prm_correct"])} |')
    lines += ['', '## 원본과 관련 자료', '',
        '- [고정 설정](../configs/prm-longbench.json) · [드라이버](../src/prm_longbench.py) · [집계 코드](../src/summarize_prm_longbench.py)',
        '- [집계 JSON](../runs/prm-longbench/summary.json) · [모든 후보·단계 평가와 분석 출력](../runs/prm-longbench/cases/) · [실행 로그](../runs/prm-longbench/run.log)',
        '- [모델 선정 시 확인한 설정](../runs/prm-longbench/model-screening.json) · [환경·revision·commit](../runs/prm-longbench/cases/setup.json) · [패키지 버전](../runs/prm-longbench/cases/packages.lock) · [GPU 정보](../runs/prm-longbench/cases/gpu.txt)',
        '- [GPU 로드 후 관측](../runs/prm-longbench/cases/gpu-loaded.txt) · [간단한 정오 판별 smoke](../runs/prm-longbench/smoke/fixture.json) · [첫 문항 smoke](../runs/prm-longbench/smoke/00.json)',
        '- [GenPRM 공식 모델](https://huggingface.co/GenPRM/GenPRM-1.5B) · [공식 코드](https://github.com/RyanLiu112/GenPRM) · [논문](https://arxiv.org/abs/2504.00891)', '']
    Path('reports/11-prm-longbench.md').write_text('\n'.join(lines))
    index=Path('reports/README.md')
    text=index.read_text()
    row=f'| [11. LongBench 학습된 PRM 재평가](11-prm-longbench.md) | GenPRM-1.5B, 기존 16K·24문항 완료 후보 고정 | step log-prob pool {summary["step_logprob"]["prm_correct"]}/24, 자기평가 pool {summary["self_eval"]["prm_correct"]}/24; greedy 8/24 | [집계](../runs/prm-longbench/summary.json) · [실행 폴더](../runs/prm-longbench/) |\n'
    if '[11. LongBench 학습된 PRM 재평가]' not in text:
        text=text.replace('\n## 다음 실험에서 먼저 볼 곳',row+'\n## 다음 실험에서 먼저 볼 곳')
        index.write_text(text)
    (ROOT / 'summary-source.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps({k:v for k,v in summary.items() if k!='details'},indent=2))


if __name__ == '__main__':
    main()
