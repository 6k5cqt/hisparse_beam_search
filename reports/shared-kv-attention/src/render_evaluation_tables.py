"""Preserve full Markdown evaluation and render compact booktabs-style tables."""
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from render_research_evaluation import paper_style

OUT = Path('runs/research-report/figures')
SPEC = [
    ('setup', 'Experimental setup',
     ['Component', 'Configuration'],
     'Beam width 5 for full evaluation; widths 1, 5 and 8 for the latency study.'),
    ('quality', 'Answer quality at beam width 5',
     ['Dataset', 'Method', 'Correct / n', 'Selected accuracy (%)\n[95% Wilson CI]', 'Rank-1\ncorrect', 'Oracle\ncorrect'],
     'A/B/C have identical quality. BIRD uses internal execution agreement; 4 gold queries are unscorable.'),
    ('paired-quality', 'Paired changes in answer quality',
     ['Dataset', 'Comparison', 'Gains / losses', 'Change (pp)\n[95% paired CI]', 'McNemar p'],
     '10,000 question-level bootstrap resamples. A and C have identical outputs; A-based comparisons also apply to C.'),
    ('sensitivity', 'Sensitivity to kernel-development examples',
     ['Dataset', 'Method', 'Correct / n', 'Accuracy (%)'],
     'Exclude question indices 0 and 1 from each dataset, which were used for D/E kernel development.'),
    ('systems', 'KV storage and host-to-device transfer',
     ['Dataset', 'Method', 'KV peak\n(GiB)', 'Effective KV\npeak (GiB)', 'Total KV H2D\n(GiB)', 'H2D reduction\nvs A (%)'],
     'KV peak is the median buffer-plus-generation peak; H2D is summed over full decode evaluation.'),
    ('request-peak', 'Whole-request incremental GPU allocation',
     ['Dataset', 'A', 'B', 'C', 'D', 'E'],
     'Median GiB above pre-request model allocation; includes prefill and decode.'),
    ('beam5-speedup', 'Paired decode speedup at beam width 5',
     ['Dataset', 'Method', 'Speedup vs A\n[95% paired CI]'],
     '24 paired questions per dataset; median of 3 measurements per method and question.'),
    ('kernel-speedup', 'Incremental kernel speedup by beam width',
     ['Dataset', 'Beam', 'D vs C\n[95% paired CI]', 'E vs C\n[95% paired CI]', 'E vs D\n[95% paired CI]'],
     'Widths 1 and 8: 12 paired questions per dataset; width 5: 24. Ratios are summarized independently.'),
    ('parity', 'Exact output agreement with C',
     ['Dataset', 'Method', 'n', 'All candidates', 'Model rank 1', 'Selected answer'],
     'Counts and percentages over full evaluation, including 4 BIRD items with unscorable gold SQL.'),
]


def draw_table(name, title, headers, rows, footer):
    paper_style()
    widths = [max(len(part) for part in h.splitlines()) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    widths = [w + 4 for w in widths]
    total = sum(widths)
    width = max(7.5, min(14, total * .093))
    height = 1.55 + .34 * len(rows)
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set(xlim=(0, total), ylim=(-1.6, len(rows)+2))
    ax.axis('off')
    ax.text(0,len(rows)+1.6,title,fontsize=13,weight='bold',va='bottom')
    edges = [0]
    for value in widths:
        edges.append(edges[-1]+value)
    ax.hlines(len(rows)+1.1,0,total,lw=1.2,color='black')
    for i,h in enumerate(headers):
        ax.text(edges[i]+.5,len(rows)+.62,h,fontsize=10,va='center')
    ax.hlines(len(rows)+.1,0,total,lw=.7,color='black')
    previous = None
    for index,row in enumerate(rows):
        y=len(rows)-index-.5
        if index and row[0]!=previous and row[0] in ('COUNTDOWN', 'BIRD'):
            ax.hlines(y+.5,0,total,lw=.35,color='.65')
        for col,value in enumerate(row):
            ax.text(edges[col]+.5,y,value,fontsize=11,va='center')
        previous=row[0]
    ax.hlines(0,0,total,lw=1.2,color='black')
    ax.text(0,-.65,footer,fontsize=9,va='top',wrap=True)
    fig.tight_layout(pad=.6)
    for ext in ('png','pdf','svg'):
        fig.savefig(OUT/f'table-{name}.{ext}',dpi=360,bbox_inches='tight')
    plt.close(fig)


def publish_tables(report):
    head, evaluation = report.split('## Evaluation\n', 1)
    raw = Path('reports/17-evaluation-tables.md')
    raw.write_text('# Full evaluation tables and original Markdown\n\n' + '## Evaluation\n' + evaluation)
    blocks = re.findall(r'(?m)^\|.*\|\n(?:^\|.*\|\n)+', evaluation)
    assert len(blocks)==len(SPEC),len(blocks)
    for index, (block, spec) in enumerate(zip(blocks,SPEC)):
        name,title,headers,footer=spec
        rows=[[cell.strip() for cell in line.strip().strip('|').split('|')]
              for line in block.strip().splitlines()[2:]]
        if index==0:
            rows=[
                ['Model','Qwen3-4B, BF16'],
                ['Hardware','1 x RTX PRO 4000 Blackwell, 24 GB; CUDA 13.0'],
                ['Runtime','vLLM 0.34.0; eager offline beam worker'],
                ['Sparse attention','16 tokens/page; 63 past pages + tail per query head'],
                ['Input / output cap','8,192 input tokens; 40 / 192 output tokens (Countdown / BIRD)'],
                ['Full evaluation','Countdown: 1,024; BIRD: 1,534 (1,530 scorable)'],
                ['Latency sampling','1 warm-up + 3 measurements; seed 42'],
            ]
        if index==1:
            rows=[row for row in rows if row[1] not in ('B','C')]
            if index==1:
                for row in rows:
                    if row[1]=='A':row[1]='A/B/C'
        if index==2:
            rows=[row for row in rows if not row[1].startswith('C')]
        if index==4:
            for row in rows:
                row[5]=row[5].replace('%','')
        if index==8:
            rows=[row[:6] for row in rows]
        # Accuracy units are carried by the column headings.
        if index in (1,3):
            for row in rows: row[3]=row[3].replace('%','')
        draw_table(name,title,headers,rows,footer)
        evaluation=evaluation.replace(block,f'![{title}](../runs/research-report/figures/table-{name}.png)\n\n',1)
    evaluation=evaluation.replace('### 임시 메모리와 요청 전체 피크',
        '![Distribution of generated KV sharing savings](../runs/large-countdown-bird-de/figures/generated-sharing-distribution.png)\n\n'
        '그림 9b. 동일 문항에서 B와 C의 생성 KV 피크 차이를 누적분포로 표시했다. 절감량 0인 문항도 포함하며, 생성 공유 발생률과 문항별 피크 절감의 중앙값을 구분한다.\n\n'
        '### 임시 메모리와 요청 전체 피크')
    evaluation=evaluation.replace('그림 8. 전체 문항에서 최종 선택 정답률과 Wilson 95% 신뢰구간.',
        '그림 8. 위쪽은 전체 문항의 최종 선택 정답률과 Wilson 95% 신뢰구간, 아래쪽은 동일 문항의 paired 정답률 변화와 bootstrap 95% 신뢰구간이다. p값은 exact McNemar 검정이다.')
    evaluation=evaluation.replace('그림 10. Beam 1·5·8의 paired decode speedup과 95% 신뢰구간.',
        '그림 10. 위쪽은 beam 1·5·8의 paired decode speedup과 95% 신뢰구간, 아래쪽은 beam 5의 문항별 speedup 누적분포다.')
    evaluation=evaluation.replace('### 환경·데이터·비교 절차',
        '[원본 마크다운 표와 전체 평가](17-evaluation-tables.md) · [표 이미지 생성 코드](../src/render_evaluation_tables.py)\n\n### 환경·데이터·비교 절차')
    return head+'## Evaluation\n'+evaluation
