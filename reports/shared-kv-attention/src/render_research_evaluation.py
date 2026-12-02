"""Publication figures from completed evaluations, with paired uncertainty and distributions."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('runs/large-countdown-bird-de')
OUT = ROOT / 'figures'
COLORS = dict(zip('abcde', ['#555555', '#4477AA', '#228833', '#CC6677', '#AA4499']))
TASKS = ('countdown', 'bird')


def paper_style():
    plt.rcParams.update({
        'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
        'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
        'axes.titleweight': 'normal', 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.linewidth': .7,
        'lines.linewidth': 1.4, 'xtick.direction': 'out', 'ytick.direction': 'out',
        'legend.frameon': False, 'legend.fontsize': 9,
        'figure.facecolor': 'white', 'axes.grid': False,
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
    })


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.tight_layout(pad=1.2, h_pad=2, w_pad=2)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=360, bbox_inches='tight')
    plt.close(fig)


def csv_rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def panel(ax, letter, title):
    ax.set_title(f'({letter}) {title}', loc='left', pad=10)
    ax.grid(axis='x', color='.90', lw=.5)
    ax.set_axisbelow(True)


def interval(ax, y, value, bounds, color, marker='o'):
    ax.errorbar(value, y, xerr=[[value-bounds[0]], [bounds[1]-value]],
                fmt=marker, color=color, ms=5, capsize=2.5, elinewidth=1)


def render_background():
    import render_large_eval
    from research_figure_style import apply, COLORS as method_colors, INK
    original_save = render_large_eval.save

    def save_background(figure, name):
        if name == 'quality-memory':
            for axis in figure.axes:
                axis.set_title(axis.get_title(), fontweight='bold', color=INK)
                axis.grid(False)
                if axis.get_legend() is not None:
                    axis.get_legend().set_frame_on(False)
            original_save(figure, name)
        else:
            plt.close(figure)

    apply()
    render_large_eval.COLORS = dict(zip('abc', method_colors))
    render_large_eval.save = save_background
    try:
        render_large_eval.main()
    finally:
        render_large_eval.save = original_save


def main():
    render_background()
    paper_style()
    s = json.loads((ROOT / 'summary.json').read_text())
    assert s['complete']
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8))
    for col, task in enumerate(TASKS):
        ax = axes[0, col]
        rows = [next(r for r in s['quality'] if r['benchmark']==task and
                     r['variant']==v and r['group']=='all') for v in 'abcde']
        for y, r in enumerate(rows):
            interval(ax, y, r['accuracy_pct'], r['accuracy_ci_pct'], COLORS[r['variant']])
            ax.text(49.3, y, f"{r['correct']}/{r['scorable']}", va='center', fontsize=9)
        ax.set(yticks=range(5), yticklabels=list('ABCDE'), xlabel='Selected accuracy (%)',
               xlim=(40, 53), ylim=(4.6, -.6))
        panel(ax, 'ab'[col], task.upper() + f"  (n = {rows[0]['scorable']:,})")
        ax = axes[1, col]
        comparisons = [next(r for r in s['quality_comparisons'] if
                        r['benchmark']==task and r['left']==left and r['right']==right)
                       for left, right in (('a','d'), ('a','e'), ('d','e'))]
        for y, r in enumerate(comparisons):
            interval(ax, y, r['delta_pp'], r['delta_ci_pp'], COLORS[r['right']])
            ax.text(1.37, y, f"p = {r['exact_mcnemar_p']:.3f}", va='center', fontsize=9)
        ax.axvline(0, ls='--', color='.5', lw=.8)
        ax.set(yticks=range(3), yticklabels=['D − A', 'E − A', 'E − D'],
               xlabel='Paired accuracy change (percentage points)', xlim=(-1.25, 2.15),
               ylim=(2.6,-.6))
        panel(ax, 'cd'[col], 'Paired changes; 95% bootstrap CI')
    save(fig, 'quality-abcde')

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for row, task in enumerate(TASKS):
        records = [next(r for r in s['systems'] if r['benchmark']==task and r['variant']==v) for v in 'abcde']
        for col, (key, label) in enumerate((
            ('median_kv_buffer_and_generation_peak_bytes','Median KV storage peak (GiB)'),
            ('total_h2d_bytes','Total decode KV H2D (TiB)'))):
            ax = axes[row, col]
            values = np.array([r[key] for r in records]) / (2**30 if col==0 else 2**40)
            bars = ax.bar(list('ABCDE'), values, width=.6,
                          color=[COLORS[v] for v in 'abcde'], alpha=.8)
            ax.bar_label(bars, labels=[f'{v:.3f}' for v in values], padding=3, fontsize=9)
            ax.set(ylabel=label, ylim=(0, max(values)*1.28))
            ax.text(.97,.95,f"B vs A: {100*(1-values[1]/values[0]):.1f}% reduction",
                    transform=ax.transAxes,ha='right',va='top',fontsize=9)
            ax.grid(axis='y', color='.9', lw=.5)
            ax.set_axisbelow(True)
            ax.set_title(f"({'abcd'[row*2+col]}) {task.upper()}",loc='left')
    save(fig, 'memory-transfer-abcde')

    times = defaultdict(list)
    for r in csv_rows(ROOT / 'tables/latency.csv'):
        times[(r['benchmark'], int(r['width']), int(r['index']), r['variant'])].append(float(r['decode_seconds']))
    medians = {key: np.median(values) for key,values in times.items()}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8))
    for col, task in enumerate(TASKS):
        ax = axes[0,col]
        for v in 'bcde':
            rows = [next(r for r in s['latency'] if r['benchmark']==task and
                         r['width']==w and r['left']=='a' and r['right']==v) for w in (1,5,8)]
            vals=np.array([r['speedup_median'] for r in rows])
            ci=np.array([r['speedup_ci'] for r in rows])
            ax.errorbar((1,5,8),vals,yerr=[vals-ci[:,0],ci[:,1]-vals],
                        fmt='o-',label=v.upper(),color=COLORS[v],capsize=3,ms=4)
        ax.axhline(1,ls='--',color='.5',lw=.8)
        ax.set(xlabel='Beam width',ylabel='Paired decode speedup vs A',
               xticks=(1,5,8),ylim=(.4,3.3))
        ax.legend(ncol=4,loc='upper left',columnspacing=1)
        panel(ax,'ab'[col],task.upper())
        ax=axes[1,col]
        ids=sorted(k[2] for k in medians if k[0]==task and k[1]==5 and k[3]=='a')
        assert len(ids)==24
        for v in 'bcde':
            ratios=np.sort([medians[(task,5,i,'a')]/medians[(task,5,i,v)] for i in ids])
            ax.step(ratios,np.arange(1,len(ratios)+1)/len(ratios),where='post',color=COLORS[v],label=v.upper())
        ax.axvline(1,ls='--',color='.5',lw=.8)
        ax.set(xlabel='Per-question decode speedup vs A',ylabel='Empirical cumulative probability',ylim=(0,1.03))
        panel(ax,'cd'[col],'Beam 5 distribution (24 paired questions)')
    save(fig,'latency-scaling-abcde')

    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    metrics=[('same_candidates_as_c','All candidates'),('same_top1_as_c','Model rank 1'),
             ('same_selected_response_as_c','Selected answer')]
    for col,task in enumerate(TASKS):
        ax=axes[col]
        for v,offset,marker in (('d',-.10,'o'),('e',.10,'s')):
            r=next(r for r in s['parity'] if r['benchmark']==task and r['variant']==v)
            vals=[100*r[key]/r['count'] for key,label in metrics]
            ax.plot(vals,np.arange(3)+offset,marker,ms=6,color=COLORS[v],label=v.upper())
            for value,y in zip(vals,np.arange(3)+offset):
                ax.annotate(f'{value:.2f}',(value,y),xytext=(5,0),textcoords='offset points',va='center',fontsize=8)
        ax.set(yticks=range(3),yticklabels=[label for key,label in metrics],
               xlabel='Exact match with C (%)',xlim=(0,110),ylim=(2.5,-.5))
        panel(ax,'ab'[col],task.upper())
        ax.legend(loc='lower left',ncol=2)
    save(fig,'output-parity-abcde')

    system=csv_rows(Path('runs/large-countdown-bird/tables/per-question-system.csv'))
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for col,task in enumerate(TASKS):
        b={int(r['index']):r for r in system if r['benchmark']==task and r['variant']=='b' and int(r['width'])==5}
        c={int(r['index']):r for r in system if r['benchmark']==task and r['variant']=='c' and int(r['width'])==5}
        assert b.keys()==c.keys()
        savings=np.sort([(float(b[i]['peak_generation_bytes'])-float(c[i]['peak_generation_bytes']))/2**20 for i in b])
        axes[col].step(savings,np.arange(1,len(savings)+1)/len(savings),where='post',color=COLORS['c'])
        share=np.mean([float(c[i]['max_shared_generated_pages'])>0 for i in c])*100
        axes[col].text(.97,.17,f'Sharing observed: {share:.2f}%\nMedian saving: {np.median(savings):.2f} MiB',
                       transform=axes[col].transAxes,ha='right',fontsize=10)
        axes[col].set(xlabel='Paired B − C generated-KV peak (MiB)',ylabel='Empirical cumulative probability',ylim=(0,1.03))
        panel(axes[col],'ab'[col],task.upper()+f'  (n = {len(savings):,})')
    save(fig,'generated-sharing-distribution')
    print('Rendered five publication figures with paired uncertainty and question-level distributions')


if __name__=='__main__':
    main()
