"""Publication diagrams explaining shared buffers and D/E attention kernels."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle

OUT=Path('runs/research-report/figures')
INK='#17243b';BLUE='#2563eb';GREEN='#059669';ORANGE='#ea580c';PURPLE='#9333ea';GRAY='#64748b'

def canvas(width=12,height=6):
    fig,ax=plt.subplots(figsize=(width,height));ax.set(xlim=(0,12),ylim=(0,6));ax.axis('off');return fig,ax

def box(ax,x,y,w,h,text,color=BLUE,size=11,fill=None):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.10',linewidth=1.3,edgecolor=color,facecolor=fill or '#f8fafc'))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,color=INK,linespacing=1.4)

def arrow(ax,x,y,xx,yy,text=None,color=GRAY):
    ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=14,color=color,linewidth=1.4))
    if text:ax.text((x+xx)/2,(y+yy)/2+.12,text,ha='center',va='bottom',fontsize=9,color=INK)

def title(ax,text):ax.text(.1,5.8,text,fontsize=17,weight='bold',color=INK)
def note(ax,text):ax.text(.15,.12,text,fontsize=10,color=GRAY,va='bottom')
def save(fig,name):
    OUT.mkdir(parents=True,exist_ok=True)
    fig.tight_layout(pad=.8)
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'{name}.{ext}',dpi=240,bbox_inches='tight')
    plt.close(fig)

def overview():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    stages = [('A   Baseline', 'Private prefix and history'),
              ('B   Shared prefix', 'One copy of the input page'),
              ('C   Shared history', 'One copy of the completed stem')]
    for stage, (ax, (name, subtitle)) in enumerate(zip(axes, stages)):
        ax.set(xlim=(-.6, 3), ylim=(-.9, 3.8))
        ax.axis('off')
        ax.text(-.5, 3.55, name, fontsize=17, weight='bold', color=INK)
        ax.text(-.5, 3.14, subtitle, fontsize=11, color=GRAY)
        for lane in range(3):
            prefix = 1 if stage >= 1 else lane
            stem = 1 if stage == 2 else lane
            ax.plot([0, 1.15, 2.35], [prefix, stem, lane], color=GRAY, zorder=1)
        for x, tag, color, shared in [(0,'P','#c9e5fc',stage>=1),
                                      (1.15,'G','#a7e7cd',stage==2),
                                      (2.35,'T','#ffe1bb',False)]:
            for lane in ([1] if shared else range(3)):
                label = tag if tag != 'T' else f'T{3-lane}'
                box(ax,x-.27,lane-.2,.54,.4,label,INK,11,color)
        ax.text(-.5,-.73, ['9 physical slots','7 physical slots','5 physical slots'][stage],
                color=INK, weight='bold', fontsize=12)
    fig.suptitle('One snapshot after pruning  •  Three live beams', fontsize=15)
    save(fig,'method-overview')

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
    fig, ax = plt.subplots(figsize=(10, 6.8))
    ax.imshow(plt.imread('assets/shared-buffer-extension.png'))
    ax.axis('off')
    save(fig,'method-generated-sharing')

def attention():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1))
    names = ['C   Gather into SDPA input', 'D   Direct page access', 'E   Grouped query tile']
    labels = [('gather P', 'gather R'), ('read P','read R'), ('P','R')]
    for stage, ax in enumerate(axes):
        ax.set(xlim=(-.9, 2.5), ylim=(-1, 3.45))
        ax.axis('off')
        ax.text(-.8,3.16,names[stage],fontsize=14,weight='bold',color=INK)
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
    fig.suptitle('Selected prefix pages for three queries on one KV head',fontsize=15)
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
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
    for draw in (overview,shared_buffer,generated_sharing,attention,softmax,workspace):draw()

if __name__=='__main__':main()
