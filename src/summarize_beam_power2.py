"""Summarize the beam 1/2/4/8 extension without mixing partial denominators."""
import argparse
import json
from pathlib import Path

import numpy as np
from beam_power2_eval import ROOT, PRIOR, NAMES, read, write, sha, now
from summarize_large_eval import metrics, paired, wilson, write_csv


def summarize(partial=False):
    manifest = read(ROOT/'reuse-manifest.json')
    paths = [(r['benchmark'], r['index'], r['width'], Path(r['path']), True) for r in manifest]
    for name in NAMES:
        for path in sorted((ROOT/'full'/name).glob('????-a-w[24].json')):
            paths.append((name, int(path.name[:4]), int(path.stem[-1]), path, False))
    records = []
    system = []
    for name, index, width, path, reused in paths:
        case = read(path)
        if 'evaluation' not in case:
            continue
        row = metrics(case, path)
        row.update(benchmark=name, reused=reused, source=str(path))
        system.append(row)
        e = case['evaluation']
        records.append(dict(benchmark=name, index=index, width=width, reused=reused,
            scorable=e['scorable'], correct=e['correct'], raw_correct=e['top1_correct'],
            oracle_correct=e['any_correct'], selected_candidate=e['selected_candidate'],
            group=str(case['task'].get('operand_count', case['task'].get('difficulty'))),
            prior_pilot_exposed=case['task'].get('prior_pilot_exposed',False),
            source=str(path)))
    counts = read(ROOT/'reuse-validation.json')['task_counts']
    expected = sum(counts.values())*4
    complete = len(records) == expected and (ROOT/'full-complete.json').exists()
    if not partial:
        assert complete, (len(records), expected)
        assert read(ROOT/'smoke-pass.json')['passed']
        for source in manifest:
            assert sha(source['path']) == source['sha256'], source['path']
            assert sha(Path(source['path']).with_suffix('.npz')) == source['trace_sha256']
        for source, digest in read(ROOT/'setup.json')['source_sha256'].items():
            assert sha(source) == digest, source
    quality = []
    memory = []
    paired_results = {}
    common_results = {}
    for name in NAMES:
        by = {w:{r['index']:r for r in records if r['benchmark']==name and r['width']==w} for w in (1,2,4,8)}
        common = set.intersection(*(set(rows) for rows in by.values()))
        scored_common = {i for i in common if all(by[w][i]['scorable'] for w in by)}
        common_results[name] = dict(completed_at_all_widths=len(common), scorable_at_all_widths=len(scored_common),
            correct_by_width={str(w):sum(bool(by[w][i]['correct']) for i in scored_common) for w in by})
        for width in (1,2,4,8):
            selected = list(by[width].values())
            for group in ['all', 'heldout', *sorted({r['group'] for r in selected})]:
                rows = [r for r in selected if group=='all' or group=='heldout' and not r['prior_pilot_exposed'] or group==r['group']]
                scored = [r for r in rows if r['scorable']]
                k = sum(bool(r['correct']) for r in scored)
                n = len(scored)
                quality.append(dict(benchmark=name,width=width,group=group,completed=len(rows),scorable=n,
                    correct=k,accuracy_pct=100*k/n if n else None,accuracy_ci_pct=wilson(k,n),
                    raw_correct=sum(bool(r['raw_correct']) for r in scored),
                    oracle_correct=sum(bool(r['oracle_correct']) for r in scored)))
            data = [r for r in system if r['benchmark']==name and r['width']==width]
            item = dict(benchmark=name,width=width,completed=len(data))
            for key in ['hot_reserved_bytes','kv_buffer_and_generation_peak_bytes','peak_kv_stored_bytes',
                        'peak_duplicate_prefix_bytes','h2d_bytes','duplicate_h2d_bytes','R2','R_all']:
                values = [r[key] for r in data if r.get(key) is not None]
                item['median_'+key] = float(np.median(values)) if values else None
            memory.append(item)
        for left,right in [(1,2),(2,4),(4,8),(1,4),(1,8)]:
            a = {i:r['correct'] for i,r in by[left].items() if r['scorable']}
            b = {i:r['correct'] for i,r in by[right].items() if r['scorable']}
            paired_results[f'{name}_{left}_to_{right}'] = paired(a,b,partial)
    result = dict(complete=complete and not partial,updated_at=now(),completed_jobs=len(records),expected_jobs=expected,
        new_jobs=sum(not r['reused'] for r in records),reused_jobs=sum(r['reused'] for r in records),
        quality=quality,quality_paired=paired_results,system=memory,common_subset=common_results,
        partial_comparison_policy='Partial per-width rates have different denominators; compare common_subset only',
        source_manifest='reuse-manifest.json',seed=42)
    write(ROOT/('summary-partial.json' if partial else 'summary.json'),result)
    tables = ROOT/'tables'
    tables.mkdir(exist_ok=True)
    write_csv(tables/'quality.csv',quality)
    write_csv(tables/'system.csv',memory)
    write_csv(tables/'per-question-quality.csv',records)
    write_csv(tables/'per-question-system.csv',system)
    if partial:
        print(f'PARTIAL {len(records)}/{expected}; new {result["new_jobs"]}',flush=True)
        return
    report = Path('reports/18-background-beam-1248.md')
    lines = ['# Countdown·BIRD Background: Beam 1·2·4·8', '',
        '[보고서 색인](README.md) · [선행 전체 평가](13-large-countdown-bird.md) · [통합 보고서](17-shared-kv-attention-research.md)', '',
        '## 설정과 재사용', '',
        'Qwen3-4B BF16, seed 42, 고정 8K 상한 입력, Quest 16토큰 페이지·K=64, 기존 A(private prefix/generation) 베이스라인이다. '
        'Countdown은 기존 1,024문항·최대 40 출력 토큰, BIRD는 기존 1,534문항·최대 192 출력 토큰을 그대로 사용했다. '
        'Beam 1·8의 5,116건은 원본 JSON과 페이지 trace를 수정하지 않고 재사용했다. Beam 2·4의 5,116건만 추가 실행했다. '
        '모델·데이터 revision, upstream commit, 소스·입력 해시, 패키지 버전, GPU·CUDA는 setup.json, packages.lock, gpu.txt에 보존했다.', '',
        'Countdown은 정확한 유리수 산술 검증 후 통과 후보 중 모델 점수 1위를 선택했다. BIRD는 고유 SQL의 실행 결과 투표와 모델 순위 동점 처리를 사용했다. '
        '정답은 후보 선택에 사용하지 않았다. BIRD 채점 대상 여부는 기존 beam 1·8과 동일하게 고정했고 기존에 실행 가능했던 gold SQL이 재실행에 실패하면 평가를 중단한다. '
        'BIRD 점수는 내부 unordered row-set 실행 동등성이며 공식 leaderboard 점수가 아니다.', '',
        '본 실행에 앞서 두 과제의 첫 문항에서 beam 1·8의 전체 후보 토큰·EOS·점수·선택 페이지 해시가 기존 결과와 정확히 일치함을 확인했다. '
        '같은 문항의 beam 2·4 smoke 원본은 본 평가에 재사용했다.', '',
        '## 정확도', '',
        '| 과제 | Beam | 채점 가능/완료 | 모델 1위 정답 | 최종 정답률 [95% CI] | 후보에 정답 |',
        '| --- | --- | --- | --- | --- | --- |']
    for q in quality:
        if q['group'] != 'all': continue
        lo,hi = q['accuracy_ci_pct']
        lines.append(f"| {q['benchmark']} | {q['width']} | {q['scorable']}/{q['completed']} | {q['raw_correct']} | {q['correct']}/{q['scorable']} = {q['accuracy_pct']:.2f}% [{lo:.2f}, {hi:.2f}] | {q['oracle_correct']} |")
    lines += ['', '정답률 구간은 Wilson 95% CI이다. 폭 간 차이는 같은 문항의 paired bootstrap 10,000회(seed 20261128)와 exact McNemar로 평가했다.', '']
    for key,value in paired_results.items():
        lo,hi = value['delta_ci_pp']
        lines.append(f"- {key}: Δ {value['delta_pp']:+.2f}%p, 95% CI [{lo:.2f}, {hi:.2f}], 새 정답 {value['gains']}, 새 오답 {value['losses']}, p={value['exact_mcnemar_p']:.6g}.")
    lines += ['', '## KV 메모리·중복·전송', '',
        '| 과제 | Beam | KV buffer+생성 피크 GiB | 중복 prefix 피크 GiB | H2D GiB/문항 | R₂ | R_all |',
        '| --- | --- | --- | --- | --- | --- | --- |']
    percent = lambda v: '—' if v is None else f'{100*v:.2f}%'
    for m in memory:
        lines.append(f"| {m['benchmark']} | {m['width']} | {m['median_kv_buffer_and_generation_peak_bytes']/2**30:.3f} | {m['median_peak_duplicate_prefix_bytes']/2**30:.3f} | {m['median_h2d_bytes']/2**30:.3f} | {percent(m['median_R2'])} | {percent(m['median_R_all'])} |")
    lines += ['', '각 값은 문항별 지표의 중앙값이다. KV 피크는 hot buffer 예약량과 생성 KV 저장 피크의 합이다. '
        'R₂는 같은 스텝에서 2개 이상 beam이 선택한 페이지의 중복 요청 비율, R_all은 모든 활성 beam이 선택한 페이지의 중복 요청 비율이다. '
        'H2D는 계측한 decode KV payload이며 전체 PCIe 전송량은 아니다. 이번 추가 평가는 품질·메모리·중복·전송 실험이고, 계측 실행의 wall time을 clean latency 비교에 사용하지 않는다.', '',
        '![Beam 품질과 KV 비용](../runs/background-beam-1248/figures/quality-memory.png)', '',
        '## 원본과 재현', '',
        '- [고정 설정](../configs/background-beam-1248.json) · [실행 환경](../runs/background-beam-1248/setup.json)',
        '- [추가 원본](../runs/background-beam-1248/full/) · [재사용 원본과 해시](../runs/background-beam-1248/reuse-manifest.json)',
        '- [집계](../runs/background-beam-1248/summary.json) · [문항별 CSV](../runs/background-beam-1248/tables/) · [재현 검증](../runs/background-beam-1248/smoke-pass.json)', '',
        '```bash', 'source configs/env.sh', 'bash src/run_beam_power2.sh', '```', '',
        '완료된 문항은 입력·설정이 같음을 확인하고 재사용한다. 기존 beam 1·8 원본을 변경하면 최종 검증이 실패한다.', '']
    report.write_text('\n'.join(lines))
    index = Path('reports/README.md')
    line = '| [18. Background beam 1·2·4·8](18-background-beam-1248.md) | Countdown 1,024·BIRD 1,534문항; A baseline | Beam 1·8 재사용, 2·4 추가 완료; 정확도·KV·중복·전송 비교 | [집계](../runs/background-beam-1248/summary.json) · [원본](../runs/background-beam-1248/) |'
    if '(18-background-beam-1248.md)' not in index.read_text():
        index.write_text(index.read_text().rstrip()+'\n\n'+line+'\n')
    print(f'COMPLETE {len(records)}/{expected}: {report}',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true')
    summarize(parser.parse_args().partial)
