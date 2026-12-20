"""Render the comparison only from final measured results: python chart.py full_metrics.json comparison_chart.png."""
import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Historical references: Results/comparison_all_methods.md, blocks 1 and 2.
MURANET = {'door':91.2,'window':92.2}
CUBICASA = {'wall':72.2,'door':52.0,'window':65.4,'railing':22.9}
SERIES = ['CubiCasa only', 'Natural (8.8% AntPlan)', '75:25 (25% AntPlan)', 'CubiCasa5K (2019)', 'MuraNet†', 'xmarva']
COLORS = ['#3374BD','#007D70','#744CB3','#547935','#AC406E','#A35E08']
INK = '#152841'
MUTED = '#465B73'
CLASSES = ['wall','door','window','railing','linkage_point']


def panel(ax, title, keys, series):
    ax.set_title(title,loc='left',color=INK,fontsize=15,weight='bold',pad=14)
    ax.set_xlim(-.55,len(keys)-.45)
    ax.set_ylim(0,106)
    ax.set_axisbelow(True)
    ax.set_yticks(range(0,101,25))
    ax.tick_params(axis='y',length=0,labelsize=11,colors=MUTED)
    ax.tick_params(axis='x',length=0,labelsize=12,colors=INK,pad=7)
    ax.set_xticks(range(len(keys)),['Junction' if k=='linkage_point' else k.capitalize() if k in CLASSES else k for k in keys])
    ax.grid(axis='y',color='#E1E7ED',linewidth=.85)
    for side in ['left','right','top']:
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#C8D3DF')
    for i,k in enumerate(keys):
        entries = [(s,values[k]) for s,values in series.items() if k in values]
        width = min(.32, .88 / len(entries))
        for j,(s,value) in enumerate(entries):
            x = i+(j-(len(entries)-1)/2)*width
            assert 0 <= value <= 100
            ax.bar(x,value,width=width*.89,color=COLORS[s],linewidth=0)
            # Put the labels inside crowded clusters, always on their own bar.
            compact = len(series) > 3 or len(keys) == 5
            ax.text(x,value-2.2 if compact else value+2.1,f'{value:.1f}',ha='center',
                    va='top' if compact else 'bottom',color='white' if compact else INK,
                    rotation=90 if compact else 0,fontsize=10.7,weight='bold')


def draw(data, path):
    models = [data['release'],data['natural'],data['joint75']]
    assert all(m['training']['epochs']==60 and m['training']['primary_images']==252000 for m in models[1:])
    assert all(r['ant']['plans']==100 and r['cubi']['plans']==400 and r['cubi']['pixel_proxy']['plans']==400 for r in models)
    mpl.rcParams.update({'font.family':'DejaVu Sans','figure.facecolor':'white','axes.facecolor':'white'})
    fig, axes = plt.subplots(2,2,figsize=(15,10.5),dpi=180)
    fig.subplots_adjust(left=.05,right=.985,top=.785,bottom=.145,wspace=.13,hspace=.45)
    fig.text(.049,.943,'RT-DETR-L   /   Training on CubiCasa and AntPlan',fontsize=22,weight='bold',color=INK)
    fig.text(.05,.902,'RT-DETR-L runs: COCO initialization  ·  252,000 primary draws each  ·  1024 × 1024 inputs  ·  Higher is better (%)',fontsize=13,color=MUTED)
    fig.legend(handles=[Patch(facecolor=color,label=name) for name,color in zip(SERIES,COLORS)],
               loc='center left',bbox_to_anchor=(.042,.856),ncol=6,frameon=False,fontsize=11.3,labelcolor=INK,
               handlelength=1.25,handletextpad=.45,columnspacing=1.25)
    a = {i:m['cubi']['AP50_by_class'] for i,m in enumerate(models)}
    a.update({4:MURANET,5:{'wall':29.0}})
    panel(axes[0,0], 'CubiCasa  ·  Box AP50', CLASSES[:4], a)
    b = {i:m['cubi']['pixel_proxy']['mask_iou'] for i,m in enumerate(models)}
    b.update({3:CUBICASA,4:{'wall':78.4},5:{'wall':27.2}})
    panel(axes[0,1], 'CubiCasa  ·  Pixel IoU‡', CLASSES[:4], b)
    panel(axes[1,0], 'AntPlan  ·  Box AP50', CLASSES, {i:m['ant']['AP50_by_class'] for i,m in enumerate(models)})
    metrics = [('CubiCasa','cubi','AP50'),('CubiCasa','cubi','AP'),('AntPlan','ant','AP50'),('AntPlan','ant','AP')]
    groups = {i:{f'{label}\n{key}':m[domain][key] for label,domain,key in metrics} for i,m in enumerate(models)}
    panel(axes[1,1], 'All five classes  ·  Mean box AP', list(groups[0]), groups)
    fig.text(.05,.063,'CubiCasa: 400 test plans   ·   AntPlan: 100 held out   ·   AP averages IoU 0.50–0.95   ·   Missing bars: not reported or not applicable.',fontsize=11.2,color=MUTED)
    fig.text(.05,.029,'† MuraNet: published results on a different split.    ‡ RT-DETR-L and xmarva: rasterized boxes, not segmentation predictions.',fontsize=11.2,color=MUTED)
    fig.savefig(path,dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    draw(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
