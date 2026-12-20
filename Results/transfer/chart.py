"""Render the release vs natural comparison: python chart.py full_metrics.json ../comparison_chart.png."""
import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Historical references: Results/comparison_all_methods.md, blocks 1 and 2.
MURANET = {'door': 91.2, 'window': 92.2}
CUBICASA = {'wall': 72.2, 'door': 52.0, 'window': 65.4, 'railing': 22.9}
SERIES = ['RT-DETR-L (CubiCasa)', 'RT-DETR-L (natural mix)', 'CubiCasa5K 2019', 'MuraNet 2023†', 'xmarva Cascade R-CNN']
COLORS = ['#2a78d6', '#008375', '#008300', '#e87ba4', '#eda100']
INK, MUTED, PAPER = '#1a1a19', '#6f6e66', '#fcfcfb'
CLASSES = ['wall', 'door', 'window', 'railing', 'linkage_point']


def panel(ax, title, keys, series):
    ax.set_title(title, loc='left', color=INK, fontsize=14, pad=14)
    ax.set_xlim(-.53, len(keys)-.47)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e8e7e2', linewidth=.85)
    ax.tick_params(axis='y', length=0, labelsize=11, colors=MUTED)
    ax.tick_params(axis='x', length=0, labelsize=12, colors=INK, pad=6)
    ax.set_xticks(range(len(keys)), ['junction' if k == 'linkage_point' else k for k in keys])
    for side in ['left', 'right', 'top']:
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#e8e7e2')
    for i, key in enumerate(keys):
        entries = [(s, scores[key]) for s, scores in series.items() if key in scores]
        width = min(.29 if len(keys) == 5 else .235, .92 / len(entries))
        previous = None
        for j, (s, value) in enumerate(entries):
            x = i + (j - (len(entries) - 1) / 2) * width
            ax.bar(x, value, width=.86 * width, color=COLORS[s], edgecolor=PAPER, linewidth=.6)
            # Stagger only adjacent values that would touch in the densest groups.
            y = value + 1.3
            if previous is not None and width < .2 and abs(y - previous) < 6:
                y = previous + 6.5
            ax.text(x, y, f'{value:.1f}', ha='center', va='bottom', color=INK, fontsize=10.3)
            previous = y


def draw(data, path):
    models = [data['release'], data['natural']]
    assert data['natural']['training']['primary_images'] == 252000
    assert all(m['ant']['plans'] == 100 and m['cubi']['plans'] == m['cubi']['pixel_proxy']['plans'] == 400 for m in models)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=180, facecolor=PAPER)
    fig.subplots_adjust(left=.045, right=.99, top=.945, bottom=.159, wspace=.13, hspace=.39)
    for ax in axes.flat:
        ax.set_facecolor(PAPER)

    a = {i: m['cubi']['AP50_by_class'] for i, m in enumerate(models)}
    a.update({3: MURANET, 4: {'wall': 29.0}})
    panel(axes[0, 0], 'A – CubiCasa5K test · COCO box AP50 (%)', CLASSES[:4], a)
    b = {i: m['cubi']['pixel_proxy']['mask_iou'] for i, m in enumerate(models)}
    b.update({2: CUBICASA, 3: {'wall': 78.4}, 4: {'wall': 27.2}})
    panel(axes[0, 1], 'B – CubiCasa5K test · pixel IoU (%)‡', CLASSES[:4], b)
    c = {i: m['ant']['AP50_by_class'] for i, m in enumerate(models)}
    panel(axes[1, 0], 'C – AntPlan test · COCO box AP50 (%)', CLASSES, c)
    d = {i: {f'{name}\n{metric}': m[domain][metric] for name, domain in [('CubiCasa', 'cubi'), ('AntPlan', 'ant')]
             for metric in ('AP50', 'AP')} for i, m in enumerate(models)}
    panel(axes[1, 1], 'D – Five-class mean · COCO box scores (%)', list(d[0]), d)

    fig.legend(handles=[Patch(facecolor=color, label=name) for name, color in zip(SERIES, COLORS)],
               loc='center', bbox_to_anchor=(.51, .085), ncol=5, frameon=False, fontsize=11.5,
               labelcolor=INK, handlelength=2, handleheight=.85, handletextpad=.6, columnspacing=1.7)
    fig.text(.5, .043, 'Natural mix: 4,200 CubiCasa + 405 AntPlan training plans.    Test: 400 CubiCasa and 100 AntPlan plans.    AP averages IoU 0.50–0.95.',
             ha='center', fontsize=10, color=MUTED)
    fig.text(.5, .019, '† MuraNet: published on a different split.    ‡ RT-DETR-L and xmarva: rasterized boxes, not segmentation.    Missing bars: not applicable or not reported.',
             ha='center', fontsize=10, color=MUTED)
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    draw(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
