"""Export measured width-four A-E results as standalone PNG/PDF/SVG figures."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('runs/beam4-abcde')
COLORS=['#525866','#277da8','#31a378','#db8b2b','#9364b4']

def save(fig,name):
    folder=ROOT/'figures';folder.mkdir(exist_ok=True)
    for ext in ('png','pdf','svg'):fig.savefig(folder/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

def main():
    s=json.loads((ROOT/'summary.json').read_text());assert s['complete']
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,name in zip(axes,('countdown','bird')):
        rows=[next(r for r in s['quality'] if r['benchmark']==name and r['variant']==v and r['group']=='all') for v in 'abcde']
        vals=[r['accuracy_pct'] for r in rows]
        errors=[[r['accuracy_pct']-r['accuracy_ci_pct'][0] for r in rows],[r['accuracy_ci_pct'][1]-r['accuracy_pct'] for r in rows]]
        ax.bar(list('ABCDE'),vals,color=COLORS,yerr=errors,capsize=3)
        ax.set(title=name.upper()+' — beam 4',ylabel='Final accuracy (%)')
        ax.grid(axis='y',alpha=.2)
    save(fig,'quality')
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for col,name in enumerate(('countdown','bird')):
        rows=[next(r for r in s['systems'] if r['benchmark']==name and r['variant']==v) for v in 'abcde']
        axes[0,col].bar(list('ABCDE'),[r['median_kv_buffer_and_generation_peak_bytes']/2**30 for r in rows],color=COLORS)
        axes[0,col].set(title=name.upper()+' — beam 4',ylabel='Median KV peak (GiB)')
        axes[1,col].bar(list('ABCDE'),[r['total_h2d_bytes']/2**30 for r in rows],color=COLORS)
        axes[1,col].set(ylabel='Total decode KV H2D (GiB)')
    save(fig,'memory-transfer')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,name in zip(axes,('countdown','bird')):
        for v,color in zip('bcde',COLORS[1:]):
            rows=sorted((r for r in s['latency'] if r['benchmark']==name and r['left']=='a' and r['right']==v),key=lambda r:r['width'])
            ys=[r['speedup_median'] for r in rows]
            err=[[r['speedup_median']-r['speedup_ci'][0] for r in rows],[r['speedup_ci'][1]-r['speedup_median'] for r in rows]]
            ax.errorbar([r['width'] for r in rows],ys,yerr=err,marker='o',capsize=3,label=v.upper(),color=color)
        ax.axhline(1,color='grey',ls='--');ax.set(title=name.upper(),xlabel='Beam width',ylabel='Decode speedup vs A',xticks=[1,2,4,8]);ax.legend();ax.grid(alpha=.2)
    save(fig,'latency-scaling')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    labels=['All candidates','Rank one','Selected answer','Page path']
    keys=['same_candidates_as_c','same_top1_as_c','same_selected_response_as_c','same_active_page_path_as_c']
    for ax,name in zip(axes,('countdown','bird')):
        for j,v in enumerate('de'):
            r=next(r for r in s['parity'] if r['benchmark']==name and r['variant']==v)
            ax.bar([x+(j-.5)*.35 for x in range(4)],[100*r[k]/r['count'] for k in keys],width=.35,label=v.upper(),color=COLORS[3+j])
        ax.set(title=name.upper()+' — beam 4',ylabel='Exact agreement with C (%)',ylim=(0,105),xticks=range(4),xticklabels=labels);ax.tick_params(axis='x',labelrotation=20);ax.legend()
    save(fig,'output-parity')
    print('12 measured figure artifacts generated')

if __name__=='__main__':main()
