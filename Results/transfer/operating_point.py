"""Compute micro precision and recall at the public prediction threshold; no tuning.
Run: python operating_point.py pilot01/release pilot01/pooled ...
"""
import contextlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def summary(counter):
    tp,fp,fn = [counter[x] for x in ('matches','extra','missed')]
    return {**counter, 'precision':100*tp/max(1,tp+fp), 'recall':100*tp/max(1,tp+fn),
            'F1':200*tp/max(1,2*tp+fp+fn)}


def analyze(root, name):
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO(str(root/f'{name}_gt.json'))
        dets=[d for d in json.loads((root/f'{name}_pred.json').read_bytes()) if d['score'] > .25]
        ev=COCOeval(gt,gt.loadRes(dets),'bbox')
        ev.params.maxDets=[300]
        ev.params.areaRng=[ev.params.areaRng[0]]
        ev.params.iouThrs=np.array([.5])
        ev.evaluate()
    cats={c['id']:c['name'] for c in gt.dataset['categories']}
    by_class={n:Counter() for n in cats.values()}
    by_file={img['file_name']:Counter() for img in gt.dataset['images']}
    total=Counter()
    for rec in ev.evalImgs:
        if rec is None:
            continue
        assert not rec['dtIgnore'].any() and not rec['gtIgnore'].any()
        tp=int((rec['dtMatches'][0] > 0).sum())
        counts={'matches':tp, 'extra':len(rec['dtIds'])-tp, 'missed':len(rec['gtIds'])-tp}
        by_class[cats[rec['category_id']]].update(counts)
        by_file[gt.imgs[rec['image_id']]['file_name']].update(counts)
        total.update(counts)
    assert total['extra']+total['matches']==len(dets)
    assert total['missed']+total['matches']==len(gt.anns)
    return {'micro':summary(total), 'classes':{k:summary(v) for k,v in by_class.items()},
            'plans':{k:summary(v) for k,v in by_file.items()}}


for folder in map(Path,sys.argv[1:]):
    scores={n:analyze(folder,n) for n in ('ant','cubi')}
    print(folder.name, {n:res['micro'] for n,res in scores.items()})
    (folder/'operating_point.json').write_text(json.dumps(scores,indent=2))
