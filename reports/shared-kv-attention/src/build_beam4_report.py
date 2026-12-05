"""Build the current integrated report from measured background and beam-four evaluation."""
import csv
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path('runs/beam4-abcde')
BACKGROUND=Path('runs/background-beam-1248')
OUT=Path('reports/17-shared-kv-attention-research.md')


def read(path):return json.loads(path.read_text())
def pct(value):return '—' if value is None else f'{100*value:.2f}%'
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,row))+' |' for row in rows]])


def main():
    bg=read(BACKGROUND/'summary.json');assert bg['complete']
    s=read(ROOT/'summary.json') if (ROOT/'summary.json').exists() else None
    complete=bool(s and s['complete'])
    if complete:
        assert s['completed_primary_cases']==12790 and s['latency_measured_runs']==1800
        assert read(ROOT/'smoke-pass.json')['passed']
    lines=['# Beam Search의 공유 KV 버퍼와 Attention 최적화','',
        'A는 Qwen3-4B에서 vLLM·Quest·HiSparse로 beam search를 실행하는 baseline이다. '
        'B·C는 입력·생성 KV를 공유하고, D·E는 공유 KV를 읽는 attention 계산을 바꾼다.', '',
        '**현재 주 비교 폭은 beam 4다.** Background는 beam 1·2·4·8의 전체 평가를 사용한다. '
        +('Beam 4 A–E 전체 품질·메모리·전송과 beam 1·2·4·8의 반복 지연 측정이 완료됐다.' if complete else
        'Beam 4 A–E 전체 품질·메모리·전송 및 beam 1·2·4·8의 반복 지연은 재측정 중이다. 아래 Background는 완료된 결과이며, Evaluation에는 확정된 측정만 게시한다.'), '',
        '[이전 beam 5 보고서 보관본](17-shared-kv-attention-research-beam5.md) · '
        '[현재 진행 상태](../runs/beam4-abcde/progress.json) · [고정 계획](../configs/beam4-abcde.json)', '',
        '## Background','', '### 연구 질문과 과제','',
        'Beam 폭을 넓힐 때의 품질 이득과 GPU KV 비용을 함께 측정한다. '
        '동일한 입력 KV 페이지가 여러 beam에 중복 저장·전송·읽히는 정도를 확인하고, 저장 공유와 attention 읽기 공유의 효과를 분리한다.', '',
        'Countdown은 주어진 수를 한 번씩 사용하는 식을 정확한 유리수 산술로 검증한 뒤 통과 후보 중 모델 점수 1위를 선택한다. '
        'BIRD는 실행 가능한 고유 SQL의 반환 행 집합으로 투표하고 동점은 모델 순위로 결정한다. 정답 라벨과 정답 SQL은 후보 선택에 사용하지 않는다. '
        'Sampling·temperature scaling·길이 정규화 없이 누적 log-prob token beam을 사용한다.', '',
        'Countdown은 1,024문항이고 BIRD는 1,534문항 중 기존 gold SQL 실행 가능 1,530문항을 채점한다. '
        'BIRD 점수는 내부 unordered row-set 실행 동등성이며 공식 leaderboard 점수가 아니다. '
        '[선행 과제 탐색](04-beam-longbench.md) · [Background 전체 결과와 재현](18-background-beam-1248.md)', '',
        '### Beam 폭별 품질','']
    quality={(r['benchmark'],r['width']):r for r in bg['quality'] if r['group']=='all'}
    rows=[]
    for name in ('countdown','bird'):
        cells=[name.upper()]
        for w in (1,2,4,8):
            r=quality[name,w];cells.append(f"{r['correct']}/{r['scorable']} ({r['accuracy_pct']:.2f}%)")
        rows.append(cells)
    lines+=[table(['과제','Beam 1','Beam 2','Beam 4','Beam 8'],rows),'',
        'Beam 1→4의 최종 정답률 변화는 Countdown +17.68%p, BIRD +4.05%p다. '
        'Beam 2부터도 품질 이득이 확인되므로 beam 4를 최소 유효 폭이나 전역 최적 폭으로 해석하지 않는다. '
        '주 비교는 품질 이득이 확인되는 beam 4로 고정하고, 1·2·8에서 확장 양상을 확인한다.', '',
        '![Beam 폭별 정확도와 KV 저장](../runs/background-beam-1248/figures/quality-memory.png)', '',
        '### KV 중복과 저장 비용','']
    rows=[]
    for r in bg['system']:
        if r['width']!=4:continue
        rows.append([r['benchmark'].upper(),f"{r['median_kv_buffer_and_generation_peak_bytes']/2**30:.3f}",
            f"{r['median_peak_duplicate_prefix_bytes']/2**30:.3f}",pct(r['median_R2']),pct(r['median_R_all'])])
    lines+=[table(['과제 (beam 4)','KV 버퍼+생성 피크 GiB','중복 prefix 피크 GiB','R₂','R₄'],rows),'',
        '표는 문항별 지표의 중앙값이다. R₂는 같은 스텝에서 둘 이상 beam이 선택한 페이지의 중복 요청 비율이고, '
        'R₄는 모든 활성 beam이 선택한 페이지의 중복 요청 비율이다. 동일 KV ID를 기준으로 집계한다. '
        '선택 중복은 실제 GPU 중복 점유 및 H2D 전송과 구분한다.', '',
        (ROOT/'method.md').read_text().rstrip(), '', '## Evaluation','', '### 환경과 재현 조건','',
        table(['항목','고정 조건'],[
            ['모델','Qwen3-4B BF16; revision `1cfa9a7208912126459214e8b04321603b3df60c`'],
            ['장비','RTX PRO 4000 Blackwell 24GB 1장; CUDA 13.0'],
            ['실행','vLLM 0.34.0; eager worker; upstream `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`'],
            ['입력·출력','입력 최대 8,192토큰; Countdown 최대 40·BIRD 최대 192 출력 토큰; EOS 허용'],
            ['Sparse','16토큰 페이지; query head당 과거 63페이지 + tail'],
            ['주 비교','Beam 4; 같은 2,558문항의 A–E 품질·메모리·전송'],
            ['지연 확장','Beam 1·2·4·8; 같은 층화 표본; 워밍업 1회·측정 3회'],
            ['Seed','생성 42; paired bootstrap 20261128, 10,000회']]), '',
        'A의 beam 4 원본 2,558건은 완료된 Background에서 재사용한다. B/C/D/E 10,232건은 새로 실행한다. '
        '고정 query 재생은 두 과제의 첫 문항, 첫 레이어의 첫 세 decode 스텝에서 C/D/E 출력을 비교한다. '
        'A는 3회 반복해 기존 후보·점수·페이지 경로 재현을 확인하고, B/C에는 A와 후보·EOS·선택 경로·점수의 완전 일치를 요구한다. '
        'D/E는 수치 오차와 후보·선택 답·페이지 경로의 차이를 별도로 기록한다.', '',
        '지연은 상세 메모리·중복·선택 해시 계측을 끄고 새로 측정한다. '
        '주 비교 표본은 과제별 24문항, beam 1·2·8은 과제·폭별 12문항이다. '
        'A–E 전체 1,800회와 워밍업 600회를 수행하고 문항·반복별 실행 순서를 순환한다. '
        '속도 비율은 문항별 3회 decode 시간 중앙값으로 계산한다. '
        '고정 query의 커널 시간과 전체 요청 decode 시간은 구분한다.', '']
    if not complete:
        lines+=['### Beam 4 측정 상태','',
            'A baseline의 전체 측정은 완료됐다. B–E 전체 평가와 반복 지연의 최종 결과는 실행·검증 후 이 문서에 자동 반영한다. '
            '이전 beam 5 결과는 위 보관본에서 확인할 수 있다.', '',
            '생성 중인 결과: [실행 폴더](../runs/beam4-abcde/) · [진행 상태](../runs/beam4-abcde/progress.json)', '']
    else:
        lines+=['### 최종 품질와 출력 일치','']
        rows=[]
        for q in s['quality']:
            if q['group']!='all':continue
            lo,hi=q['accuracy_ci_pct']
            rows.append([q['benchmark'],q['variant'].upper(),f"{q['correct']}/{q['scorable']}",f"{q['accuracy_pct']:.2f}% [{lo:.2f}, {hi:.2f}]",q['raw_correct'],q['oracle_correct']])
        lines += [table(['과제','구성','정답/채점 가능','정답률 [Wilson 95% CI]','모델 1위 정답','후보에 정답'],rows),'']
        comparisons=[]
        for r in s['quality_comparisons']:
            lo,hi=r['delta_ci_pp'];comparisons.append([r['benchmark'],r['left'].upper()+'→'+r['right'].upper(),f"{r['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]",f"{r['exact_mcnemar_p']:.4g}"])
        lines += [table(['과제','비교','정답률 변화 %p [paired 95% CI]','McNemar p'],comparisons),'',
            '품질 차이는 동일 문항의 paired 결과로 해석한다. 전체 후보 문자열의 일치와 정답 여부의 일치는 서로 다른 지표다.', '',
            '![Beam 4 A–E 정답률](../runs/beam4-abcde/figures/quality.png)', '',
            '### KV 저장·전송','']
        rows=[]
        for r in s['systems']:
            rows.append([r['benchmark'],r['variant'].upper(),f"{r['median_kv_buffer_and_generation_peak_bytes']/2**30:.3f}",f"{r['total_h2d_bytes']/2**30:.3f}",f"{r['median_generation_peak_bytes']/2**20:.2f}",f"{r['median_cuda_increment_peak_bytes']/2**30:.3f}"])
        lines += [table(['과제','구성','KV 버퍼+생성 피크 중앙값 GiB','전체 decode H2D GiB','생성 KV 피크 중앙값 MiB','요청 추가 피크 중앙값 GiB'],rows),'',
            'KV 버퍼 피크는 hot buffer 예약량과 생성 KV 저장 피크의 합이다. 전체 CUDA 추가 피크는 prefill을 포함한다. '
            'A는 beam별 과거 252페이지, B–E는 입력 prefix 최대 512페이지를 한 벌 예약하므로 고유 페이지 상주 범위가 다르다. '
            'H2D 절감에는 중복 제거와 재복사 감소가 함께 포함되며 동일 총 캐시 예산 실험은 아니다. '
            'H2D는 decode KV payload이고 전체 PCIe 트래픽은 아니다.', '',
            '![Beam 4 A–E KV와 H2D](../runs/beam4-abcde/figures/memory-transfer.png)', '',
            '### 반복 지연과 beam 확장','']
        rows=[]
        for r in s['latency']:
            if r['left']!='a':continue
            lo,hi=r['speedup_ci'];rows.append([r['benchmark'],r['width'],r['right'].upper(),f"{r['speedup_median']:.3f}× [{lo:.3f}, {hi:.3f}]",r['questions']])
        lines += [table(['과제','Beam','A 대비 구성','decode speedup [paired 95% CI]','문항'],rows),'',
            '1보다 크면 A보다 빠르다. 후보나 생성 길이가 다르면 전체 decode의 작업량도 달라진다. '
            'step p50·p95와 winner·active-beam tokens/s는 문항별 CSV에 제공한다.', '',
            '![Beam 1·2·4·8 지연 확장](../runs/beam4-abcde/figures/latency-scaling.png)', '',
            '### D/E 수치 검증과 후보 차이','']
        rows=[]
        for r in s['parity']:
            rows.append([r['benchmark'],r['variant'].upper(),r['count'],r['same_candidates_as_c'],r['same_top1_as_c'],r['same_selected_response_as_c'],r['same_active_page_path_as_c']])
        lines += [table(['과제','구성','문항','C와 전체 후보 일치','1위 일치','선택 답 일치','페이지 경로 일치'],rows),'']
        replay_rows=[]
        for name in ('countdown','bird'):
            for r in read(ROOT/'replay'/f'{name}-fixed-query.json')['fixed_query_replay']:
                for v in ('d','e'):
                    replay_rows.append([name,r['step'],v.upper(),f"{r[v]['max_abs_error']:.6g}",r[v]['passed'],f"{r[v]['extra_peak_bytes']/2**20:.2f}"])
        lines += [table(['과제','Decode step','구성','최대 절대 오차','allclose 통과','호출 추가 피크 MiB'],replay_rows),'',
            '고정 query에서 FP32로 변환해 atol=1e-3, rtol=1e-2를 적용했다. '
            '호출 추가 피크는 커널 검증의 지표이고 요청 전체 GPU 피크와 구분한다.', '',
            '![C 대비 D/E 후보와 답 일치](../runs/beam4-abcde/figures/output-parity.png)', '']
    lines+=['### 한계','',
        'Qwen3-4B·8K 입력·단일 GPU·한 요청씩 실행한 범위다. 서빙 동시 처리량이나 다른 모델·긴 생성으로의 일반화를 측정하지 않았다. '
        '생성 KV 공유는 모든 활성 beam의 공통 경로에서 완성된 페이지만 대상으로 한다. '
        'GPU DRAM hardware counter는 기존 환경의 권한 제약으로 측정하지 못했으며 논리적 KV 바이트로 대신하지 않는다.', '',
        '### 재현과 원본','',
        '```bash','source configs/env.sh','bash src/run_beam4.sh','```','',
        '- [Background 보고서](18-background-beam-1248.md) · [Background 원본](../runs/background-beam-1248/)',
        '- [Beam 4 계획](../configs/beam4-abcde.json) · [Beam 4 실행 폴더](../runs/beam4-abcde/)',
        '- [기존 beam 5 보관본](17-shared-kv-attention-research-beam5.md)', '']
    if complete:lines+=['- [A–E 상세 결과](19-beam4-abcde.md) · [통계 JSON](../runs/beam4-abcde/summary.json) · [CSV](../runs/beam4-abcde/tables/) · [재현 환경과 해시](../runs/beam4-abcde/setup.json)', '']
    text='\n'.join(lines)
    index=Path('reports/README.md')
    status='Beam 4 A–E 전체 평가 완료; 품질·KV·전송·지연' if complete else 'Background 1·2·4·8 완료; beam 4 A–E 재측정 중'
    entry='| [17. Shared KV·Attention 통합 연구 보고서](17-shared-kv-attention-research.md) | 주 비교 beam 4; Background·지연 1·2·4·8 | '+status+' | [현재 실행](../runs/beam4-abcde/) · [beam 5 보관본](17-shared-kv-attention-research-beam5.md) |'
    index.write_text('\n'.join(entry if line.startswith('| [17.') else line for line in index.read_text().splitlines())+'\n')
    OUT.write_text(text)
    (ROOT/'integrated-report.md').write_text(text)
    print('Current report replaced;', 'all measurements complete' if complete else 'background complete, beam4 evaluation pending')

if __name__=='__main__':main()
