"""Export standalone beam-quality and KV-memory figures."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('runs/background-beam-1248')
s=json.loads((root/'summary.json').read_text())
assert s['complete']
fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,layout='constrained')
for col,name in enumerate(('countdown','bird')):
    q=sorted((r for r in s['quality'] if r['benchmark']==name and r['group']=='all'),key=lambda r:r['width'])
    m=sorted((r for r in s['system'] if r['benchmark']==name),key=lambda r:r['width'])
    xs=[r['width'] for r in q]; ys=[r['accuracy_pct'] for r in q]
    errors=[[r['accuracy_pct']-r['accuracy_ci_pct'][0] for r in q],[r['accuracy_ci_pct'][1]-r['accuracy_pct'] for r in q]]
    axes[0,col].errorbar(xs,ys,yerr=errors,marker='o',capsize=4,label='Verifier / SQL voting')
    axes[0,col].plot(xs,[100*r['raw_correct']/r['scorable'] for r in q],marker='s',ls='--',label='Model rank one')
    axes[0,col].set(title=name.upper(),ylabel='Accuracy (%)')
    axes[0,col].legend(fontsize=8)
    axes[1,col].plot(xs,[r['median_kv_buffer_and_generation_peak_bytes']/2**30 for r in m],marker='o',label='KV buffer + generation')
    axes[1,col].plot(xs,[r['median_peak_duplicate_prefix_bytes']/2**30 for r in m],marker='s',label='Duplicate prefix KV')
    axes[1,col].set(xlabel='Beam width',ylabel='Median per-question peak (GiB)',xticks=xs)
    axes[1,col].legend(fontsize=8)
for ax in axes.flat:ax.grid(alpha=.25)
fig.suptitle('Frozen Countdown / BIRD baseline: beam widths 1, 2, 4, 8')
folder=root/'figures';folder.mkdir(exist_ok=True)
for ext in ('png','pdf','svg'):fig.savefig(folder/f'quality-memory.{ext}',dpi=180)
print(folder)
