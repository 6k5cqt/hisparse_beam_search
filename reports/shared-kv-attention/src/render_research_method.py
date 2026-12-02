"""Publication diagrams explaining shared buffers and D/E attention kernels."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_figure_style import apply, panels
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle

OUT=Path('runs/research-report/figures')
INK='#192126';BLUE='#427aa3';GREEN='#27846d';ORANGE='#c4773b';PURPLE='#80629f';GRAY='#657482'

def canvas(width=12,height=6):
    fig,ax=plt.subplots(figsize=(width,height));ax.set(xlim=(0,12),ylim=(0,6));ax.axis('off');return fig,ax

def box(ax,x,y,w,h,text,color=BLUE,size=11,fill=None):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.10',linewidth=1.6,edgecolor=INK,facecolor=fill or to_rgba(color,.15)))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,color=INK,linespacing=1.4)

def arrow(ax,x,y,xx,yy,text=None,color=GRAY):
    ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=14,color=color,linewidth=1.4))
    if text:ax.text((x+xx)/2,(y+yy)/2+.12,text,ha='center',va='bottom',fontsize=9,color=INK)

def title(ax,text):ax.text(.1,5.8,text,fontsize=17,weight='bold',color=INK)
def note(ax,text):ax.text(.15,.12,text,fontsize=10,color=GRAY,va='bottom')
def save(fig,name,layout=True):
    OUT.mkdir(parents=True,exist_ok=True)
    panels(fig)
    if layout:
        fig.tight_layout(pad=1.5)
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'{name}.{ext}',dpi=240,bbox_inches='tight')
    plt.close(fig)

def overview():
    fig = plt.figure(figsize=(16, 8))
    grid = fig.add_gridspec(2, 3, height_ratios=(.62, 1), hspace=.24)
    tree = fig.add_subplot(grid[0, :])
    tree.set(xlim=(0, 12), ylim=(0, 3.3))
    tree.axis('off')
    tree.text(.2, 2.95, 'Common Beam-Search Snapshot', fontsize=18,
              weight='bold', color=INK)
    box(tree, 1.15, 1.0, 2.4, .85, 'Input prefix', BLUE, 13, '#d9ebff')
    tree.plot([3.6, 5, 7], [1.425]*3, color=INK, linewidth=2)
    tree.plot([5, 7], [1.425]*2, color='#c5efdf', linewidth=16,
              solid_capstyle='round', zorder=0)
    for x in (5, 7):
        tree.plot(x, 1.425, 'o', ms=11, mfc='white', mec=INK, mew=1.5)
    tree.plot([5, 5.85], [1.425, 2.25], '--', color=GRAY)
    tree.text(5.9, 2.18, '×', fontsize=22, color=GRAY)
    tree.text(6, .72, 'Common generated path', ha='center', fontsize=12, color=GREEN)
    for lane, y in enumerate((2.2, 1.425, .65)):
        tree.plot([7, 9.15], [1.425, y], color=INK, linewidth=1.6)
        tree.plot(9.15, y, 'o', ms=11, mfc='white', mec=INK, mew=1.5)
        tree.text(9.5, y, f'beam {lane+1}', va='center', fontsize=12)
    for stage in range(3):
        ax = fig.add_subplot(grid[1, stage])
        ax.set(xlim=(-.4, 6), ylim=(-.5, 5.4))
        ax.axis('off')
        ax.text(-.2, 4.95, ['A  Baseline', 'B  Shared Input KV',
                           'C  Shared Generated KV'][stage],
                fontsize=17, weight='bold', color=INK)
        ax.text(-.2, 4.5, ['Per-beam input and generated KV',
                          'Shared input; per-beam generated KV',
                          'Share completed common-path pages'][stage],
                fontsize=10, color=INK)
        ax.text(-.2,3.9,'Physical GPU KV Pages',fontsize=12,weight='bold',color=INK)
        for x,label in ((.7,'Input page'),(2.6,'Common full page'),(4.6,'Tail page')):
            ax.text(x,3.45,label,ha='center',fontsize=9,color=INK)
        for lane,y in enumerate((2.55,1.65,.75)):
            py=1.65 if stage>=1 else y
            gy=1.65 if stage>=2 else y
            ax.plot([1.42,1.87],[py,gy],color=GRAY,zorder=0)
            ax.plot([3.33,3.87],[gy,y],color=GRAY,zorder=0)
            box(ax,3.9,y-.26,1.4,.52,f'beam {lane+1}',ORANGE,10,'#ffe2bd')
        for x,shared,color,label in ((0,stage>=1,BLUE,'Input KV'),(1.9,stage>=2,GREEN,'Generated\nKV')):
            for y in ([1.65] if shared else (2.55,1.65,.75)):
                box(ax,x,y-.26,1.4,.52,'Shared' if shared else label,color,9,
                    '#d9ebff' if x==0 else '#c5efdf')
        ax.text(-.2,-.1,['Input: 3   |   Common: 3   |   Tail: 3',
                         'Input: 1   |   Common: 3   |   Tail: 3',
                         'Input: 1   |   Common: 1   |   Tail: 3'][stage],fontsize=11,color=INK)
    fig.text(.5, -.015,
             'Same beam paths in A, B and C. Each lower box is one GPU page; only completed generated pages can be shared.',
             ha='center', fontsize=11, color=GRAY)
    save(fig, 'method-overview', layout=False)

def shared_buffer():
    fig,ax=canvas();title(ax,'B — merge prefix requests before CPU-to-GPU transfer')
    selections=[('Beam 1','p1, p3'),('Beam 2','p1, p2'),('Beam 3','p1, p4')]
    for i,(name,ids) in enumerate(selections):
        y=4.5-i*1.2;box(ax,.25,y,2.3,.8,name+' selects\n'+ids,BLUE)
        arrow(ax,2.6,y+.4,4,3.7)
    box(ax,4.05,3.15,2.5,1.1,'Union per layer\nand KV head\n{p1, p2, p3, p4}',GREEN)
    box(ax,7.6,4.45,3.8,.65,'Pinned CPU KV source',GRAY)
    box(ax,7.6,2.65,3.8,1.0,'One GPU hot buffer\np1 | p2 | p3 | p4',GREEN)
    arrow(ax,6.6,3.7,7.55,3.15)
    arrow(ax,9.5,4.4,9.5,3.7,'Transfer misses once')
    box(ax,7.6,.9,3.8,.9,'Logical-to-physical address map\nAll beams reference the same slots',BLUE)
    arrow(ax,9.5,2.6,9.5,1.85)
    note(ax,'The union applies to storage / transfer. Each query keeps its own selected-page mask.')
    save(fig,'method-shared-buffer')

def generated_sharing():
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    for state, ax in enumerate(axes):
        ax.set(xlim=(0,12), ylim=(0,4))
        ax.axis('off')
        ax.text(.25,3.4, ['First split survives', 'One path survives, then forks again'][state],
                fontsize=18,weight='bold',color=INK)
        box(ax,.5,1.1,3.6,1.3,'Input prefix\nShared GPU Buffer',BLUE,15,'#d9ebff')
        ax.plot([4.15,4.7],[1.75,1.75],color=INK,lw=2)
        if state==0:
            paths=[(4.7,1.75,7,2.6),(4.7,1.75,7,.9)]
            for x,y,xx,yy in paths:
                ax.plot([x,xx],[y,yy],color=INK,lw=2)
                ax.plot(xx,yy,'o',ms=13,mfc='white',mec=INK,mew=2)
                for delta in (-.3,.3):
                    ax.plot([xx,9.7],[yy,yy+delta],color=INK,lw=2)
                    ax.plot(9.7,yy+delta,'o',ms=13,mfc='white',mec=INK,mew=2)
            ax.text(5.2,.15,'Shared region ends at the input prefix.',fontsize=11,color=INK)
        else:
            ax.plot([4.7,7.7],[1.75,1.75],lw=24,color='#b8e9d8',solid_capstyle='round',zorder=0)
            ax.plot([4.7,7.7],[1.75,1.75],lw=2,color=INK)
            for x in (4.7,5.7,6.7,7.7):
                ax.plot(x,1.75,'o',ms=13,mfc='white',mec=INK,mew=2)
            ax.plot([4.7,5.7],[1.75,2.8],'--',color=GRAY,lw=1.5)
            ax.text(5.7,2.75,'×',fontsize=24,color=GRAY)
            for y in (.9,1.75,2.6):
                ax.plot([7.7,10],[1.75,y],color=INK,lw=2)
                ax.plot(10,y,'o',ms=13,mfc='white',mec=INK,mew=2)
            ax.text(4.5,.45,'Shared buffer extension',fontsize=13,weight='bold',color=GREEN)
            ax.text(4.5,.08,'Promote only completed pages; keep tail pages private.',fontsize=10,color=INK)
        ax.plot(4.7,1.75,'o',ms=13,mfc='white',mec=INK,mew=2)
    save(fig,'method-generated-sharing')

def attention():
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.3))
    names = ['C — Gathered K/V Input', 'D — Direct Read from\nShared GPU Buffer', 'E — Grouped Attention for\nK/V Tile Reuse']
    labels = [('gather P', 'gather R'), ('read P','read R'), ('P','R')]
    for stage, ax in enumerate(axes):
        ax.set(xlim=(-.9, 2.5), ylim=(-1, 3.45))
        ax.axis('off')
        ax.text(-.8,3.05,names[stage],fontsize=13,weight='bold',color=INK)
        for col, label in enumerate(labels[stage]):
            ax.text(col+.47,2.62,label,ha='center',fontsize=11,color=INK)
        for row, mask in enumerate([(1,0),(1,1),(1,0)]):
            y = 1.75-row*.72
            ax.text(-.16,y+.25,f'q{row+1}',ha='right',va='center')
            for col, active in enumerate(mask):
                ax.add_patch(Rectangle((col,y),.94,.53,facecolor=('#c9e5fc' if col==0 else '#a7e7cd') if active else '#f4f5f6',edgecolor='white'))
                ax.text(col+.47,y+.26,('P' if col==0 else 'R') if active else '–',ha='center',va='center')
            if stage==1:
                ax.add_patch(Rectangle((-.04,y-.035),2.02,.60,fill=False,edgecolor=ORANGE,linewidth=2))
        if stage==2:
            ax.add_patch(Rectangle((-.04,.26),2.02,2.1,fill=False,edgecolor=PURPLE,linewidth=2))
        ax.text(-.8,-.65,['P appears in three query inputs','One program per query / chunk','One program reuses P across rows'][stage],fontsize=10,color=INK)
    fig.suptitle('Attention over Shared GPU Pages',fontsize=17,weight='bold')
    fig.text(.5,-.015,'P and R: input KV pages   •   q1–q3: queries sharing one KV head   •   Outline: one GPU program',ha='center',fontsize=11)
    save(fig,'method-attention-kernel')

def softmax():
    fig,ax=canvas();title(ax,'D/E — merge prefix and generated attention correctly')
    box(ax,.25,3.8,3.1,.9,'Selected prefix pages\nSplit into 32-page chunks',BLUE)
    box(ax,.25,1.65,3.1,.9,'Generated history + tail\nOwn selected-page mask',ORANGE)
    box(ax,4.35,3.8,2.5,.9,'Prefix outputs Oᵢ\nLog-normalizers Lᵢ',BLUE)
    box(ax,4.35,1.65,2.5,.9,'Generated output Oɢ\nLog-normalizer Lɢ',ORANGE)
    arrow(ax,3.4,4.25,4.3,4.25);arrow(ax,3.4,2.1,4.3,2.1)
    box(ax,8.0,2.65,3.55,1.5,'L = logsumexp(L₁, …, Lɢ)\n\nO = Σᵢ exp(Lᵢ − L) Oᵢ',GREEN,12)
    arrow(ax,6.9,4.25,7.95,3.6);arrow(ax,6.9,2.1,7.95,3.1)
    note(ax,'The log-normalizers account for probability mass across all selected regions. BF16 arithmetic can change beam ranks.')
    save(fig,'method-softmax-merge')

def workspace():
    fig,ax=canvas();title(ax,'Bound temporary memory in selection and address resolution')
    ax.text(3,5.1,'INITIAL D/E',ha='center',fontsize=13,weight='bold',color=GRAY)
    ax.text(9,5.1,'COMPACT D/E',ha='center',fontsize=13,weight='bold',color=BLUE)
    box(ax,.3,3.4,5.3,1.1,'Page scoring workspace\nAll pages × query heads × head dimension\nFull gathered min/max statistics',GRAY)
    box(ax,6.4,3.4,5.3,1.1,'Score 64 pages at a time\nKeep small per-page score arrays\nPreserve reduction order + stable sorting',BLUE)
    arrow(ax,5.65,3.95,6.35,3.95)
    box(ax,.3,1.55,5.3,1.1,'Logical-to-physical map\n→ per-query token addresses\n→ reconstructed physical map',GRAY)
    box(ax,6.4,1.55,5.3,1.1,'Logical-to-physical map\n→ attention kernel directly\nGenerated mask built per page',BLUE)
    arrow(ax,5.65,2.1,6.35,2.1)
    box(ax,1.5,.5,9,.55,'Fixed real-query pilot shows extra peak about 130 MiB → 15–16 MiB',GREEN,11)
    note(ax,'Whole-call extra peak is measured separately from stored KV and request peak including prefill.')
    save(fig,'method-workspace')

def main():
    apply()
    for draw in (overview,shared_buffer,generated_sharing,attention,softmax,workspace):draw()

if __name__=='__main__':main()
