"""Build presentation tables with paired uncertainty; partial reports never claim completion."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

import numpy as np

ROOT=Path('runs/large-countdown-bird')


def read(p):return json.loads(Path(p).read_text())
def median(xs):return float(np.median(xs)) if len(xs) else None

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def wilson(k,n):
    if not n:return [None,None]
    z=1.959963984540054;p=k/n;d=1+z*z/n
    c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [100*(c-h),100*(c+h)]


def bootstrap(x,repeats=10000,stat='median'):
    x=np.asarray(x,dtype=float)
    if not len(x):return [None,None]
    rng=np.random.default_rng(20261128);out=[]
    for start in range(0,repeats,256):
        idx=rng.integers(len(x),size=(min(256,repeats-start),len(x)))
        values=x[idx]
        out.extend((np.mean(values,axis=1) if stat=='mean' else np.median(values,axis=1)).tolist())
    return [float(v) for v in np.quantile(out,[.025,.975])]


def paired(a,b,partial):
    ids=sorted(set(a)&set(b));x=np.array([a[i] for i in ids],dtype=bool);y=np.array([b[i] for i in ids],dtype=bool)
    gain=int(np.sum(~x&y));loss=int(np.sum(x&~y));n=gain+loss
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(gain,loss)+1))/2**n) if n else 1.
    return dict(n=len(ids),gains=gain,losses=loss,delta_pp=100*float(np.mean(y.astype(float)-x)) if len(ids) else None,
        exact_mcnemar_p=p,delta_ci_pp=bootstrap(100*(y.astype(float)-x),stat='mean') if not partial else None)


def metrics(case,path):
    trace=case['trace'];cfg=case['config'];width=cfg['beam_width']
    maximum=lambda key:max((r.get(key,0) for r in trace),default=0)
    average=lambda key:float(np.mean([r.get(key,0) for r in trace])) if trace else 0.0
    row=dict(index=int(path.name.split('-')[0]),variant='b' if cfg['shared_prefix'] and not cfg['share_generated'] else 'c' if cfg['share_generated'] else 'a',width=width,
        input_tokens=case['task']['input_tokens'],decode_steps=len(trace),winner_tokens=len(case['candidates'][0]['token_ids']),
        hot_reserved_bytes=case['gpu_hot_reserved_bytes'],peak_kv_stored_bytes=maximum('gpu_kv_bytes'),
        kv_buffer_and_generation_peak_bytes=case['gpu_hot_reserved_bytes']+maximum('gpu_suffix_bytes'),
        peak_generation_bytes=maximum('gpu_suffix_bytes'),peak_duplicate_prefix_bytes=maximum('gpu_hot_duplicate_bytes'),
        cpu_kv_reserved_bytes=case['cpu_kv_reserved_bytes'],gpu_index_bytes=case['gpu_quest_index_bytes'],gpu_metadata_bytes=case['gpu_resolver_metadata_bytes'],
        cuda_peak_allocated_bytes=case['cuda_peak_allocated_bytes'],cuda_increment_peak_bytes=case['cuda_peak_allocated_bytes']-case['cuda_idle_allocated_bytes'],
        cuda_allocator_reserved_peak_bytes=case['cuda_peak_reserved_bytes'],
        h2d_bytes=sum(r['host_to_gpu_bytes'] for r in trace),duplicate_h2d_bytes=sum(r['duplicate_host_to_gpu_bytes'] for r in trace),
        steady_h2d_bytes=sum(r['host_to_gpu_bytes'] for r in trace[1:]),
        h2d_bytes_per_step=average('host_to_gpu_bytes'),
        promoted_pages=sum(r.get('promoted_generated_pages',0) for r in trace),max_shared_generated_pages=maximum('shared_generated_pages'),
        max_same_step_generated_saving_bytes=(width-1)*maximum('gpu_shared_suffix_bytes'),
        common_path_cpu_ms_per_step=1000*average('common_path_cpu_seconds'),
        promotion_submit_ms_per_step=1000*average('promotion_submit_seconds'),
        promotion_gpu_ms_per_step=average('promotion_gpu_ms'),
        metric_instrumented_wall_seconds=case['wall_seconds'],
        candidate_sha256=hashlib.sha256(json.dumps([(c['token_ids'],c['ended_with_eos']) for c in case['candidates']]).encode()).hexdigest())
    hist_path=path.with_suffix('.npz')
    if hist_path.exists():
        with np.load(hist_path) as z:
            a=z['selection_multiplicity']
            h=a.sum(axis=(0,1,2)) if a.ndim>=4 else np.zeros(width+1,dtype=np.int64)
        denominator=sum(k*v for k,v in enumerate(h))
        row['R2']=sum((k-1)*h[k] for k in range(2,len(h)))/denominator if denominator and width>1 else None
        row['R_all']=sum((k-1)*h[k] for k in range(width,len(h)))/denominator if denominator and width>1 else None
    for step in [16,32,64,128]:
        if len(trace)>=step:row[f'kv_at_{step}']=trace[step-1]['gpu_kv_bytes']
    return row


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');args=ap.parse_args()
    partial=args.partial;plan=read(ROOT/'plan.json');tables=ROOT/'tables';tables.mkdir(exist_ok=True)
    expected=sum(len(read(ROOT/'inputs'/n/'tasks.json')) for n in ['countdown','bird'])*5
    paths=[p for n in ['countdown','bird'] for p in (ROOT/'full'/n).glob('[0-9][0-9][0-9][0-9]-[abc]-w*.json')]
    if not partial:
        assert len(paths)==expected,(len(paths),expected)
        assert read(ROOT/'full-complete.json')['completed'] and not read(ROOT/'full-complete.json')['partial']
        assert read(ROOT/'timing-complete.json')['completed']
    extracted=[];quality_records=[];parity_records=[]
    for path in sorted(paths):
        case=read(path)
        row=metrics(case,path);row['benchmark']=path.parent.name
        extracted.append(row)
        if 'evaluation' in case:
            e=case['evaluation'];task=case['task']
            quality_records.append(dict(benchmark=path.parent.name,index=row['index'],variant=row['variant'],width=row['width'],
                correct=e['correct'],raw_correct=e['top1_correct'],oracle_correct=e['any_correct'],scorable=e['scorable'],
                candidate_count=e['candidate_count'],executable_candidates=e['executable_candidates'],
                selected_executable=e.get('selected_executable'),selected_candidate=e['selected_candidate'],
                gold_error=e.get('gold_error'),prior_pilot_exposed=task.get('prior_pilot_exposed',False),
                group=str(task.get('operand_count',task.get('difficulty'))),database=task.get('database'),
                extraction_or_execution_errors=str(e.get('execution_errors',[])),
                ended_with_eos=case['candidates'][e['selected_candidate']]['ended_with_eos']))
    for name in ['countdown','bird']:
        for p in (ROOT/'full'/name).glob('[0-9][0-9][0-9][0-9]-parity.json'):
            for tag,v in read(p).items():parity_records.append(dict(benchmark=name,index=int(p.name.split('-')[0]),comparison='a-vs-'+tag,**v))
    quality=[];paired_results={};abc=[];memory_comparisons={}
    for name in ['countdown','bird']:
        for variant,width in [('a',1),('a',5),('a',8),('b',5),('c',5)]:
            selected=[r for r in quality_records if r['benchmark']==name and r['variant']==variant and r['width']==width]
            for group in ['all','heldout',*sorted({r['group'] for r in selected})]:
                subgroup=[r for r in selected if group=='all' or group=='heldout' and not r['prior_pilot_exposed'] or group==r['group']]
                scored=[r for r in subgroup if r['scorable']]
                if not subgroup:continue
                k=sum(r['correct'] for r in scored);n=len(scored)
                quality.append(dict(benchmark=name,variant=variant,width=width,group=group,completed=len(subgroup),scorable=n,unscorable=len(subgroup)-n,
                    correct=k,accuracy_pct=100*k/n if n else None,accuracy_ci_pct=wilson(k,n),
                    raw_correct=sum(r['raw_correct'] for r in scored),oracle_correct=sum(r['oracle_correct'] for r in scored),
                    executable_candidates=sum(r['executable_candidates'] for r in subgroup),candidate_count=sum(r['candidate_count'] for r in subgroup),
                    eos_rate=sum(r['ended_with_eos'] for r in subgroup)/len(subgroup)))
        for w in [5,8]:
            def flags(width):return {r['index']:r['correct'] for r in quality_records if r['benchmark']==name and r['variant']=='a' and r['width']==width and r['scorable']}
            paired_results[f'{name}_1_to_{w}']=paired(flags(1),flags(w),partial)
        subsets={tag:{r['index']:r for r in extracted if r['benchmark']==name and r['width']==5 and r['variant']==tag} for tag in 'abc'}
        for tag in 'abc':
            data=list(subsets[tag].values())
            if not data:continue
            values=dict(benchmark=name,variant=tag,questions=len(data))
            for key in ['hot_reserved_bytes','peak_kv_stored_bytes','kv_buffer_and_generation_peak_bytes','peak_generation_bytes','cpu_kv_reserved_bytes',
                'cuda_peak_allocated_bytes','cuda_increment_peak_bytes','cuda_allocator_reserved_peak_bytes','gpu_index_bytes','gpu_metadata_bytes',
                'peak_duplicate_prefix_bytes','h2d_bytes','h2d_bytes_per_step','duplicate_h2d_bytes','R2','R_all',
                'max_shared_generated_pages','max_same_step_generated_saving_bytes','common_path_cpu_ms_per_step','promotion_gpu_ms_per_step']:
                xs=[r[key] for r in data if r.get(key) is not None]
                values['median_'+key]=median(xs)
            values['total_h2d_bytes']=sum(r['h2d_bytes'] for r in data)
            values['sharing_question_fraction']=sum(r['max_shared_generated_pages']>0 for r in data)/len(data)
            abc.append(values)
        for left,right in [('a','b'),('b','c'),('a','c')]:
            ids=sorted(set(subsets[left])&set(subsets[right]));out=dict(n=len(ids))
            for key in ['kv_buffer_and_generation_peak_bytes','peak_generation_bytes','h2d_bytes']:
                diff=[subsets[left][i][key]-subsets[right][i][key] for i in ids]
                ratios=[1-subsets[right][i][key]/subsets[left][i][key] for i in ids if subsets[left][i][key]>0]
                out[key]=dict(paired_median_saved=median(diff),paired_median_reduction_pct=100*median(ratios) if ratios else None,
                    saved_ci=bootstrap(diff) if not partial else None,reduction_ci_pct=bootstrap([100*x for x in ratios]) if not partial else None)
            memory_comparisons[f'{name}_{left}_to_{right}']=out
    timed={}
    for name in ['countdown','bird']:
        for p in (ROOT/'timing'/name).glob('[0-9][0-9][0-9][0-9]-[abc]-w*-r*.json'):
            match=re.fullmatch(r'(\d+)-([abc])-w(\d+)-r(\d+)\.json',p.name)
            if not match:continue
            i,tag,w,rep=match.groups();r=read(p);steps=np.array([x['step_wall_seconds'] for x in r['trace']])*1000
            key=(name,int(i),tag,int(w))
            timed.setdefault(key,[]).append(dict(repeat=int(rep),decode_seconds=r['decode_wall_seconds'],prefill_seconds=r['prefill_seconds'],
                p50_ms=float(np.quantile(steps,.5)) if len(steps) else 0.0,p95_ms=float(np.quantile(steps,.95)) if len(steps) else 0.0,
                winner_tokens=len(r['candidates'][0]['token_ids']),active_tokens=sum(s['active_beam_tokens'] for s in r['trace']),
                same_candidates_as_full=r['same_candidates_as_a_full']))
    timing_rows=[];speedups={}
    for (name,i,tag,w),values in sorted(timed.items()):
        if len(values)!=3:continue
        row=dict(benchmark=name,index=i,variant=tag,width=w,repeats=3,all_outputs_match=all(v['same_candidates_as_full'] for v in values))
        for key in ['decode_seconds','prefill_seconds','p50_ms','p95_ms']:row[key]=median([v[key] for v in values])
        row['winner_tokens_per_second']=median([v['winner_tokens']/v['decode_seconds'] if v['decode_seconds'] else 0.0 for v in values])
        row['active_beam_tokens_per_second']=median([v['active_tokens']/v['decode_seconds'] if v['decode_seconds'] else 0.0 for v in values])
        timing_rows.append(row)
    for name in ['countdown','bird']:
        for w in [1,5,8]:
            by={v:{r['index']:r for r in timing_rows if r['benchmark']==name and r['width']==w and r['variant']==v} for v in 'abc'}
            for left,right in [('a','b'),('b','c'),('a','c')]:
                ids=sorted(i for i in set(by[left])&set(by[right]) if by[left][i]['decode_seconds']>0 and by[right][i]['decode_seconds']>0)
                if not ids:continue
                ratios=[by[left][i]['decode_seconds']/by[right][i]['decode_seconds'] for i in ids]
                speedups[f'{name}_w{w}_{left}_to_{right}']=dict(n=len(ids),median_speedup=median(ratios),ci=bootstrap(ratios) if not partial else None,
                    all_outputs_match=all(by[t][i]['all_outputs_match'] for i in ids for t in [left,right]))
    coverage={n:read(ROOT/'inputs'/n/'coverage.json') for n in ['countdown','bird']}
    result=dict(complete=not partial,planned_jobs=expected,completed_jobs=len(paths),quality=quality,quality_paired=paired_results,
        abc=abc,memory_paired=memory_comparisons,latency_paired=speedups,profiling=read(ROOT/'profiling-status.json'),coverage=coverage,
        parity=dict(comparisons=len(parity_records),same_candidates=sum(p['same_candidates'] for p in parity_records),
            first_decode_mismatches=sum(p['first_decode_difference'] is not None for p in parity_records),
            b_c_h2d_equal=sum(p['same_h2d_as_b'] for p in parity_records),max_candidate_score_error=max((p['max_candidate_score_error'] or 0 for p in parity_records),default=0)),
        smoke=read(ROOT/'smoke-pass.json'))
    if (ROOT/'timing-recovery-validation.json').exists():
        result['timing_recovery_validation']=read(ROOT/'timing-recovery-validation.json')
    destination=ROOT/('summary-partial.json' if partial else 'summary.json')
    temp=destination.with_suffix('.pending');temp.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda x:x.item())+'\n');temp.replace(destination)
    write_csv(tables/'quality.csv',quality);write_csv(tables/'per-question-quality.csv',quality_records)
    write_csv(tables/'per-question-system.csv',extracted);write_csv(tables/'abc.csv',abc);write_csv(tables/'latency.csv',timing_rows)
    write_csv(tables/'parity.csv',parity_records)
    curve=[]
    for name in ['countdown','bird']:
        for tag in 'abc':
            data=[r for r in extracted if r['benchmark']==name and r['variant']==tag and r['width']==5]
            for step in [16,32,64,128]:
                reached=[r[f'kv_at_{step}'] for r in data if f'kv_at_{step}' in r]
                curve.append(dict(benchmark=name,variant=tag,step=step,reached=len(reached),total=len(data),median_kv_bytes=median(reached)))
    write_csv(tables/'checkpoints.csv',curve)
    if partial:
        print(f'PARTIAL {len(paths)}/{expected} full cases; {len(timing_rows)} completed timing conditions',flush=True)
        return
    (ROOT/'summary-source.py').write_bytes(Path(__file__).read_bytes())
    report(result,timing_rows)
    print('FINAL summary, CSVs, and report generated',flush=True)


def report(s,timing):
    def q(n,w):return next(r for r in s['quality'] if r['benchmark']==n and r['variant']=='a' and r['width']==w and r['group']=='all')
    lines=['# Countdown·BIRD 대규모 Beam 및 KV 공유 A/B/C 평가','',
        '[보고서 색인](README.md) · [Countdown 선행](05-countdown-verifier-beam.md) · [BIRD 선행](06-background-bird.md) · [A/B/C 선행](09-shared-generated-abc.md)','',
        '## 평가 범위와 품질','',
        'Countdown은 기존 평가·예시와 피연산자 멀티셋이 겹치지 않는 새 1,024문항(3개·4개 각 512건)이다. 기존 support 예시와 prompt를 유지했다. BIRD는 고정 8K 상한에 스키마 전체가 들어가는 dev 문항을 대상으로 하며, 전체 원본 대비 커버리지를 기록했다. 정답 SQL 실행 실패·시간 초과는 별도로 표시하고 채점 가능한 분모를 보고한다. 내부 unordered row-set 실행 동등성 점수이며 공식 BIRD leaderboard 점수가 아니다.','',
        '| 과제 | Beam | 채점 가능/완료 | 모델 1위 | 최종 선택 정답률 [95% CI] | 후보에 정답 |','| --- | --- | --- | --- | --- | --- |']
    for name in ['countdown','bird']:
        for w in [1,5,8]:
            r=q(name,w);lo,hi=r['accuracy_ci_pct']
            lines.append(f'| {name} | {w} | {r["scorable"]}/{r["completed"]} | {r["raw_correct"]} | {r["correct"]}/{r["scorable"]} = {r["accuracy_pct"]:.2f}% [{lo:.2f}, {hi:.2f}] | {r["oracle_correct"]} |')
    lines+=['','Countdown은 입력에 주어진 목표값을 정확한 유리수 산술 검증기로 확인하고, 통과 후보 중 모델 점수 1위를 선택했다. BIRD는 실행 가능한 고유 SQL의 반환 행 집합 투표로 선택하고 동점은 모델 순위로 해결했다. 정답 라벨/SQL은 선택에 사용하지 않았다. 생성은 원본 log-prob 토큰 beam이며 sampling·자기평가·PRM은 사용하지 않았다. 같은 문항의 정답 SQL 결과는 beam 폭 사이에 공유했고, A/B/C의 후보가 완전히 일치하면 동일 SQL의 채점 결과를 재사용해 timeout 변동을 최적화 차이로 오인하지 않게 했다.','']
    for key,p in s['quality_paired'].items():lines.append(f'- {key}: 새 정답 {p["gains"]}, 새 오답 {p["losses"]}, 차이 {p["delta_pp"]:.2f}%p, paired bootstrap CI {p["delta_ci_pp"]}, exact McNemar p={p["exact_mcnemar_p"]:.6g}.')
    lines+=['','## A/B/C 정확성과 메모리','',
        'A: beam별 prefix hot buffer와 생성 KV. B: 요청·레이어·KV head별 prefix hot buffer 공유. C: B에 활성 경로의 공통 생성 prefix 중 완성된 페이지 공유를 추가한다. 현재 tail과 서로 다른 경로는 private로 남긴다.','',
        f'- 후보·EOS 일치 {s["parity"]["same_candidates"]}/{s["parity"]["comparisons"]} 비교. 선택 페이지·활성 경로의 첫 불일치 {s["parity"]["first_decode_mismatches"]}건. 후보 점수 최대 오차 {s["parity"]["max_candidate_score_error"]}.',
        '- 계측 smoke에서 원본 A를 3회 반복한 뒤 A/B/C의 prefill·attention·logits·선택 페이지 해시와 후보·EOS·점수를 비교했다. 별도의 clean latency 실행도 후보 일치를 확인했다.','',
        '| 과제 | 구성 | KV buffer+생성 저장 피크 GiB | 유효 KV 피크 GiB | 생성 KV 피크 MiB | 전체 H2D GiB | 생성 공유 문항 |','| --- | --- | --- | --- | --- | --- | --- |']
    for r in s['abc']:
        lines.append(f'| {r["benchmark"]} | {r["variant"].upper()} | {r["median_kv_buffer_and_generation_peak_bytes"]/2**30:.3f} | {r["median_peak_kv_stored_bytes"]/2**30:.3f} | {r["median_peak_generation_bytes"]/2**20:.3f} | {r["total_h2d_bytes"]/2**30:.3f} | {100*r["sharing_question_fraction"]:.1f}% |')
    lines+=['','各 피크는 문항별 최대치의 중앙값이다. KV buffer+생성 저장 피크는 hot buffer 예약과 생성 KV 저장 최대치의 합이다. 승격 중 임시 복사, index·metadata·가중치·작업 공간은 이 지표에 합치지 않고 별도 전체 CUDA 할당 피크로 기록했다. CUDA allocator reserved는 이전 실행의 캐시 영향을 받을 수 있어 독립 구성 메모리 절감 근거로 사용하지 않는다. CPU KV 예약량은 실제 pinned tensor 할당 바이트다.',
        'A는 beam별 최대 과거 252페이지, B/C는 prefix 전체 최대 512페이지를 한 벌 예약하는 현 구현이다. 동일 총 hot buffer 예산을 맞춘 최소 용량 탐색 실험은 아니다. H2D 절감에는 공유뿐 아니라 공유 캐시의 더 넓은 고유 페이지 상주 범위 효과가 포함된다. H2D는 HiSparse가 복사한 decode KV payload 바이트이며 전체 PCIe 트래픽이 아니다.','']
    for key,p in s['memory_paired'].items():
        v=p['kv_buffer_and_generation_peak_bytes'];g=p['peak_generation_bytes']
        lines.append(f'- {key}, n={p["n"]}: 문항별 KV 저장 피크 절감 중앙값 {v["paired_median_saved"]/2**20:.2f} MiB, 절감률 {v["paired_median_reduction_pct"]:.2f}%, 생성 KV 절감 중앙값 {g["paired_median_saved"]/2**20:.2f} MiB. 신뢰구간은 집계 JSON에 보존했다.')
    lines+=['','## 지연·처리량','',
        '품질·메모리 원본의 instrumented wall time을 속도 개선 근거로 쓰지 않는다. 반복 요청의 GPU tensor 참조 누적을 막기 위한 gc.collect는 측정 구간 밖에서 수행한다. 초기 폴더 누락·메모리 누적 오류가 있던 지연 측정은 recovery-20261201에 보존하고 최종 통계에서 제외했다. 수정본은 30회 연속 실행에서 후보 일치와 시작 메모리 안정성을 검증했다. 원래 본평가 12,790개 원본과 입력·모델·선택 알고리즘은 변경하지 않았다. 고정 층화 표본에서 상세 memory/residency/overlap/page hash 수집을 끄고, 각 A/B/C 구성에 워밍업 1회와 측정 3회를 수행했다. 순서는 문항과 반복별로 균형 있게 바꿨다. 전체 decode step wall time에는 beam 확장/가지치기와 C 공통 경로 관리가 포함된다. 별도 CUDA event span도 저장했다. 문항별 3회 중앙값으로 paired speedup을 계산했다.','',
        '| 비교 | 문항 수 | Decode speedup 중앙값 | 95% CI | 출력 일치 |','| --- | --- | --- | --- | --- |']
    for key,p in s['latency_paired'].items():lines.append(f'| {key} | {p["n"]} | {p["median_speedup"]:.3f}× | {p["ci"][0]:.3f}–{p["ci"][1]:.3f} | {p["all_outputs_match"]} |')
    lines+=['','CSV에는 문항별 step p50·p95, prefill, decode, winner tokens/s와 모든 활성 beam tokens/s를 구분해 기록했다. 한 요청씩 수행한 실험이며 동시 요청 수용량/serving throughput 실험은 아니다. C의 공통 경로 CPU 관리 및 승격 GPU 시간은 별도 계측 실행의 지표이며 CPU/GPU 시간이 중첩될 수 있어 단순 합산하지 않는다.',
        'GPU DRAM bytes는 NVIDIA 성능 카운터 권한 제한(ERR_NVGPUCTRPERM)으로 미측정이다. H2D 바이트나 논리적 KV 크기로 대체·추정하지 않았다.','',
        '## 발표용 그림과 원본','',
        '- [품질와 beam 메모리](../runs/large-countdown-bird/figures/quality-memory.png)',
        '- [A/B/C 메모리·전송량](../runs/large-countdown-bird/figures/abc-memory-transfer.png)',
        '- [B→C 생성 KV 절감 분포](../runs/large-countdown-bird/figures/generated-sharing.png)',
        '- [A/B/C decode 지연과 처리량](../runs/large-countdown-bird/figures/latency-throughput.png)',
        '- [집계 JSON](../runs/large-countdown-bird/summary.json) · [발표용 CSV](../runs/large-countdown-bird/tables/) · [계획](../configs/large-countdown-bird.json)',
        '- [전체 문항별 원본](../runs/large-countdown-bird/full/) · [지연 반복 원본](../runs/large-countdown-bird/timing/) · [smoke 검증](../runs/large-countdown-bird/smoke-pass.json)',
        '- [입력·제외 사유](../runs/large-countdown-bird/inputs/) · [파이프라인 로그](../runs/large-countdown-bird/pipeline.log)',
        '- 각 stage/setup.json에 모델·데이터·upstream commit·소스 해시, packages.lock에 패키지 버전, gpu.txt에 GPU·CUDA 정보를 보존했다.',
        '','## 재현','', '```bash','source configs/env.sh','bash src/run_large_eval_pipeline.sh',
        '# 완료된 문항은 같은 설정·입력 해시를 확인하고 건너뛴다.','```','']
    text='\n'.join(lines).replace('各 피크','각 피크')
    Path('reports/13-large-countdown-bird.md').write_text(text)
    index=Path('reports/README.md');old=index.read_text()
    row=f'| [13. Countdown·BIRD 대규모 A/B/C](13-large-countdown-bird.md) | Countdown 1,024·BIRD dev, beam 1·5·8 및 A/B/C | 평가 완료; 후보/EOS 일치 {s["parity"]["same_candidates"]}/{s["parity"]["comparisons"]}, 95% CI·반복 지연 포함 | [집계](../runs/large-countdown-bird/summary.json) · [발표 자료](../runs/large-countdown-bird/figures/) |'
    existing=[l for l in old.splitlines() if '[13. Countdown·BIRD 대규모 A/B/C]' in l]
    if existing:old=old.replace(existing[0],row)
    else:old=old.replace('\n## 다음 실험에서 먼저 볼 곳',row+'\n\n## 다음 실험에서 먼저 볼 곳')
    index.write_text(old)


if __name__=='__main__':main()
