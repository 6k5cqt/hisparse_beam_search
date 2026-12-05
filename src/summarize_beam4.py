"""Full A–E presentation tables with paired uncertainty and explicit coverage."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from summarize_large_eval import wilson,bootstrap,paired,metrics,write_csv

ROOT=Path('runs/beam4-abcde')
PRIOR=Path('runs/background-beam-1248')

def read(path):
    return json.loads(path.read_text())

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true');args=parser.parse_args()
    tables=ROOT/'tables';tables.mkdir(exist_ok=True)
    quality_rows=[];system_rows=[];parity_rows=[]
    for name in ('countdown','bird'):
        for variant in 'abcde':
            folder=(ROOT if variant != 'a' else PRIOR)/'full'/name
            for path in sorted(folder.glob(f'[0-9][0-9][0-9][0-9]-{variant}-w4.json')):
                case=read(path)
                if 'evaluation' not in case:continue
                evaluation=case['evaluation'];task=case['task'];index=int(path.name.split('-')[0])
                quality_rows.append(dict(benchmark=name,index=index,variant=variant,scorable=evaluation['scorable'],correct=evaluation['correct'],top1_correct=evaluation['top1_correct'],any_correct=evaluation['any_correct'],gold_error=evaluation.get('gold_error'),prior_pilot_exposed=task.get('prior_pilot_exposed',False),difficulty=task.get('difficulty'),operand_count=task.get('operand_count'),selected_response=evaluation['selected_response']))
                row=metrics(case,path);row.update(benchmark=name,variant=variant);system_rows.append(row)
                if variant in 'de':
                    parity_rows.append(dict(benchmark=name,index=index,variant=variant,same_candidates_as_c=case['same_candidates_as_c'],same_top1_as_c=case['same_top1_as_c'],same_selected_response_as_c=case['same_selected_response_as_c'],same_active_page_path_as_c=case['same_active_page_path_as_c']))
    de_count=sum(row['variant'] in 'de' for row in quality_rows)
    complete=de_count==5116 and len(quality_rows)==12790 and len(system_rows)==12790 and (ROOT/'full-complete.json').exists() and (ROOT/'timing-complete.json').exists()
    if not args.partial:assert complete,(de_count,'incomplete evaluation')
    qualities=[];systems=[];comparisons=[]
    for name in ('countdown','bird'):
        for variant in 'abcde':
            rows=[r for r in quality_rows if r['benchmark']==name and r['variant']==variant]
            groups={'all':rows}
            if name=='bird':
                groups['unexposed']=[r for r in rows if not r['prior_pilot_exposed']]
                for level in sorted({r['difficulty'] for r in rows}):groups[level]=[r for r in rows if r['difficulty']==level]
            else:
                for count in (3,4):groups[f'operands-{count}']=[r for r in rows if r['operand_count']==count]
            for group,subset in groups.items():
                eligible=[r for r in subset if r['scorable']];n=len(eligible);correct=sum(bool(r['correct']) for r in eligible)
                qualities.append(dict(benchmark=name,variant=variant,group=group,completed=len(subset),scorable=n,unscorable=len(subset)-n,correct=correct,accuracy_pct=100*correct/n if n else None,accuracy_ci_pct=wilson(correct,n),raw_correct=sum(bool(r['top1_correct']) for r in eligible),oracle_correct=sum(bool(r['any_correct']) for r in eligible)))
            sysrows=[r for r in system_rows if r['benchmark']==name and r['variant']==variant]
            if sysrows:
                systems.append(dict(benchmark=name,variant=variant,count=len(sysrows),median_kv_buffer_and_generation_peak_bytes=float(np.median([r['kv_buffer_and_generation_peak_bytes'] for r in sysrows])),median_cuda_increment_peak_bytes=float(np.median([r['cuda_increment_peak_bytes'] for r in sysrows])),total_h2d_bytes=sum(r['h2d_bytes'] for r in sysrows),median_generation_peak_bytes=float(np.median([r['peak_generation_bytes'] for r in sysrows]))))
        for left,right in [('a','d'),('a','e'),('c','d'),('c','e'),('d','e')]:
            a={r['index']:r['correct'] for r in quality_rows if r['benchmark']==name and r['variant']==left and r['scorable']}
            b={r['index']:r['correct'] for r in quality_rows if r['benchmark']==name and r['variant']==right and r['scorable']}
            comparisons.append(dict(benchmark=name,left=left,right=right,**paired(a,b,args.partial)))
    latency_rows=[]
    for name in ('countdown','bird'):
        for path in sorted((ROOT/'timing'/name).glob('*-r[012].json')):
            case=read(path);config=case['config'];trace=case['trace']
            _,variant,width,rep=path.stem.split('-')
            seconds=case['decode_wall_seconds']
            latency_rows.append(dict(benchmark=name,index=int(path.name.split('-')[0]),variant=variant,width=int(width[1:]),repetition=int(rep[1:]),decode_seconds=seconds,prefill_seconds=case['prefill_seconds'],decode_steps=len(trace),winner_tokens=len(case['candidates'][0]['token_ids']),winner_tokens_per_second=len(case['candidates'][0]['token_ids'])/seconds if seconds else 0,active_tokens_per_second=sum(r.get('active_beam_tokens',0) for r in trace)/seconds if seconds else 0,step_p50_ms=1000*float(np.median([r['step_wall_seconds'] for r in trace])) if trace else 0,step_p95_ms=1000*float(np.quantile([r['step_wall_seconds'] for r in trace],.95)) if trace else 0,same_candidates_as_full=case['same_candidates_as_full']))
    latencies=[]
    for name in ('countdown','bird'):
        for width in (1,2,4,8):
            medians={}
            for variant in 'abcde':
                subset=[r for r in latency_rows if r['benchmark']==name and r['width']==width and r['variant']==variant]
                for index in {r['index'] for r in subset}:
                    runs=[r for r in subset if r['index']==index]
                    if len(runs)==3:medians[variant,index]=float(np.median([r['decode_seconds'] for r in runs]))
            for left,right in [('a','b'),('a','c'),('a','d'),('a','e'),('c','d'),('c','e'),('d','e')]:
                ids=sorted({i for v,i in medians if v==left}&{i for v,i in medians if v==right})
                ratios=[medians[left,i]/medians[right,i] for i in ids if medians[right,i]>0]
                if ratios:latencies.append(dict(benchmark=name,width=width,left=left,right=right,questions=len(ratios),speedup_median=float(np.median(ratios)),speedup_ci=bootstrap(ratios) if not args.partial else None))
    parity=[]
    for name in ('countdown','bird'):
        for variant in 'de':
            group=[r for r in parity_rows if r['benchmark']==name and r['variant']==variant]
            parity.append(dict(benchmark=name,variant=variant,count=len(group),**{key:sum(r[key] for r in group) for key in ('same_candidates_as_c','same_top1_as_c','same_selected_response_as_c','same_active_page_path_as_c')}))
    write_csv(tables/'per-question-quality.csv',quality_rows);write_csv(tables/'per-question-system.csv',system_rows)
    write_csv(tables/'quality.csv',qualities);write_csv(tables/'system.csv',systems);write_csv(tables/'parity.csv',parity_rows)
    write_csv(tables/'latency.csv',latency_rows)
    summary=dict(complete=complete,completed_de_jobs=de_count,planned_de_jobs=5116,quality=qualities,systems=systems,quality_comparisons=comparisons,latency=latencies,parity=parity,latency_measured_runs=len(latency_rows),a_full_source=str(PRIOR),primary_width=4,completed_primary_cases=len(quality_rows),new_full_jobs=sum(r['variant']!='a' for r in quality_rows),reused_primary_a=sum(r['variant']=='a' for r in quality_rows),previous_width_quality=read(PRIOR/'summary.json')['quality'])
    (ROOT/('summary-partial.json' if args.partial else 'summary.json')).write_text(json.dumps(summary,indent=2))
    if args.partial:return
    lines=['# Countdown·BIRD 전체 A–E 평가','',
    'D는 compact 직접 페이지 attention, E는 같은 KV head의 query 묶음으로 prefix 타일 읽기를 공유하는 compact attention이다. 두 구성 모두 C의 prefix·공통 생성 페이지 공유를 사용한다. 현재 설정을 고정하고 기존 Countdown 1,024문항과 BIRD dev 1,534문항의 동일 입력을 사용했다. Qwen3-4B BF16, seed 42, Quest page 16·과거 63페이지와 tail, 최대 입력 8,192토큰, 출력 Countdown 40·BIRD 192, EOS 허용이다. 원래 log-prob beam과 Countdown 산술 검증기·BIRD 실행 voting을 사용했다.', '',
    'D/E beam 4의 전체 품질·메모리·전송 5,116건을 새로 실행했다. A의 beam 4 원본 2,558건을 재사용하고 B/C 5,116건과 D/E 5,116건을 새로 실행했다.  A–E 지연은 같은 층화 표본·beam 1·2·4·8에서 워밍업 600회와 측정 1,800회를 새로 실행했다. 요청·반복마다 순서를 순환하고 인접 문항에서는 방향을 번갈아 사용했다. 지연은 상세 메모리·선택 계측을 끈 실행이며 요청 간 gc.collect는 측정 구간 밖이다.', '',
    '| 과제 | 구성 | 정답/채점 가능 | 정답률 및 Wilson 95% CI | raw top1 | oracle |', '|---|---|---:|---|---:|---:|']
    for r in qualities:
        if r['group']=='all':lines.append(f"| {r['benchmark']} | {r['variant'].upper()} | {r['correct']}/{r['scorable']} | {r['accuracy_pct']:.2f}% [{r['accuracy_ci_pct'][0]:.2f}, {r['accuracy_ci_pct'][1]:.2f}] | {r['raw_correct']} | {r['oracle_correct']} |")
    lines+=['','BIRD 채점 가능 여부는 기존 A의 1,530문항 마스크를 고정했다. BIRD는 내부 unordered row-set 실행 일치 지표다. 원본 gold SQL 실행 오류는 scorable과 gold_error를 함께 기록했다. SQL reference는 후보 선택 이후 채점에만 사용했다. prior-pilot 노출 여부와 난이도별 결과도 CSV에 포함했다.', '', '| 과제 | 구성 | KV 버퍼+생성 피크 중앙값 GiB | 전체 decode KV H2D GiB | 요청 추가 피크 중앙값 GiB |', '|---|---|---:|---:|---:|']
    for r in systems:lines.append(f"| {r['benchmark']} | {r['variant'].upper()} | {r['median_kv_buffer_and_generation_peak_bytes']/2**30:.4f} | {r['total_h2d_bytes']/2**30:.3f} | {r['median_cuda_increment_peak_bytes']/2**30:.4f} |")
    lines+=['','A와 B–E의 고유 prefix 상주 예산이 다르다. H2D 절감에는 재복사 감소가 포함된다. KV 버퍼 지표는 전체 GPU 메모리와 구분하며, 요청 추가 피크에는 prefill이 포함된다. D/E의 수치 오차와 호출 임시 메모리는 이번 beam 4 고정 query 재생 원본과 함께 해석한다. GPU DRAM 하드웨어 카운터는 권한 제약으로 측정하지 못했다.', '', '| 과제 | 비교 | 정답률 변화 pp 및 paired bootstrap 95% CI | McNemar p |', '|---|---|---|---:|']
    for r in comparisons:lines.append(f"| {r['benchmark']} | {r['left'].upper()}→{r['right'].upper()} | {r['delta_pp']:+.2f} [{r['delta_ci_pp'][0]:+.2f}, {r['delta_ci_pp'][1]:+.2f}] | {r['exact_mcnemar_p']:.4g} |")
    lines+=['','| 과제 | beam | 비교 | decode speedup 중앙값 및 paired bootstrap 95% CI |', '|---|---:|---|---|']
    for r in latencies:lines.append(f"| {r['benchmark']} | {r['width']} | {r['left'].upper()}→{r['right'].upper()} | {r['speedup_median']:.3f}× [{r['speedup_ci'][0]:.3f}, {r['speedup_ci'][1]:.3f}] |")
    lines+=['','각 문항의 3회 decode 시간 중앙값으로 paired ratio를 계산하고, 문항 단위 bootstrap 10,000회·seed 20261128을 사용했다. 후보나 생성 길이가 달라진 실행의 전체 decode 속도에는 작업량 차이가 포함된다. 표에는 후보·선택 답·페이지 경로 일치율과 step p50·p95, winner 및 active-beam tokens/s 원본도 연결한다.', '', '| 과제 | 구성 | 문항 | C와 전체 후보 일치 | C와 top1 일치 | C와 선택 답 일치 | C와 활성 페이지 경로 일치 |', '|---|---|---:|---:|---:|---:|---:|']
    for r in parity:lines.append(f"| {r['benchmark']} | {r['variant'].upper()} | {r['count']} | {r['same_candidates_as_c']} | {r['same_top1_as_c']} | {r['same_selected_response_as_c']} | {r['same_active_page_path_as_c']} |")
    lines+=['','## 재현과 원본','', '```sh', 'source configs/env.sh', 'bash src/run_beam4.sh', '```', '', '[고정 설정·모델 revision·입력 및 소스 해시](../runs/beam4-abcde/setup.json) · [실행 원본](../runs/beam4-abcde/) · [CSV](../runs/beam4-abcde/tables/) · [그림](../runs/beam4-abcde/figures/)', '', '[선행 A/B/C 전체 평가](13-large-countdown-bird.md) · [D/E 파일럿](14-attention-de.md) · [임시 메모리 최적화](15-attention-de-compact.md)']
    Path('reports/19-beam4-abcde.md').write_text('\n'.join(lines)+'\n')
    index=Path('reports/README.md');text=index.read_text()
    if '19-beam4-abcde.md' not in text:
        text=text.replace('\n## 다음 실험','\n| [19. Beam 4 전체 A–E 평가](19-beam4-abcde.md) | B–E 10,232건, 새 A–E 반복 지연 1,800회 | 전체 품질·KV·전송·출력 일치·지연 및 95% CI | [원본](../runs/beam4-abcde/) |\n\n## 다음 실험');index.write_text(text)
    print('Full A–E tables and report complete')

if __name__=='__main__':main()
