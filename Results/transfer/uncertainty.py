"""Paired AntPlan-100 uncertainty, from saved COCO matches. Run: python uncertainty.py pilot01.

Resample whole plans with replacement, not boxes. Compute AP again at each draw.
The confidence intervals describe plan variation, not variation over training seeds.
"""
import contextlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def read_matches(folder, truth):
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(folder/'ant_gt.json'))
        assert gt.dataset == truth
        dt = gt.loadRes(str(folder/'ant_pred.json'))
        ev = COCOeval(gt, dt, 'bbox')
        ev.params.areaRng = [ev.params.areaRng[0]]
        ev.params.maxDets = [100]
        ev.evaluate()
    count = len(truth['images'])
    matches = []
    for offset in range(0, len(ev.evalImgs), count):
        rows = ev.evalImgs[offset:offset+count]
        scores = np.concatenate([r['dtScores'] for r in rows if r is not None])
        idx = np.argsort(-scores, kind='stable')
        owners = np.repeat(np.arange(count), [len(r['dtScores']) if r else 0 for r in rows])[idx]
        hits = np.concatenate([r['dtMatches'] > 0 for r in rows if r is not None], axis=1)[:,idx]
        assert all(not r['dtIgnore'].any() and not r['gtIgnore'].any() for r in rows if r is not None)
        target = np.array([len(r['gtIds']) if r else 0 for r in rows])
        # Match pycocotools' stable sorting of tied detections even if the same plan is sampled twice.
        adjacent = (np.diff(scores[idx]) == 0) & (np.diff(owners) == 0)
        ties = np.nonzero(adjacent & np.any(hits[:,1:] != hits[:,:-1], axis=0))[0]
        matches.append((target, owners, np.ascontiguousarray(hits, dtype=np.int32), ties.size))
    return matches


def precision(matches, weights):
    # Repetition is equivalent to integer plan weights. For repeated TP blocks the last point
    # has the greatest precision, and repeated false positives cannot raise the envelope.
    out = []
    for target, owners, hit, _ in matches:
        total = weights @ target
        if total == 0:
            continue
        w = weights[owners]
        keep = w > 0
        denom = np.cumsum(w[keep], dtype=np.int32)
        tp = np.cumsum((hit * w)[:,keep], axis=1, dtype=np.int32)
        prec = tp / (denom[None,:] + np.spacing(1))
        rev = prec[:,::-1]
        np.maximum.accumulate(rev, axis=1, out=rev)
        recall = tp / total
        cut = np.stack([np.searchsorted(level, RECALL) for level in recall])
        at = np.take_along_axis(np.pad(prec, ((0,0),(0,1))), cut, axis=1)
        out.append(at.mean(axis=1))
    matrix = np.array(out) * 100
    return np.array([matrix.mean(), matrix[:,0].mean()])


RECALL = np.linspace(0,1,101)
NAMES = ('release','cubi','ant','pooled','balanced')


def main(folder):
    truth = json.loads((folder/'release'/'ant_gt.json').read_bytes())
    assert len(truth['images']) == 100 and len(truth['annotations']) == 6344
    ids = [int(i['file_name'].split('_')[-1].split('.')[0]) for i in truth['images']]
    assert len(set(ids)) == len(ids)
    draws = np.random.default_rng(2027).multinomial(100, np.full(100, .01), size=1000).astype(np.int32)
    weights = np.ones(100, dtype=np.int32)
    sensitivity = np.array([int(i not in {161,269}) for i in ids],dtype=np.int32)
    samples = {}
    records = {}
    for arm in NAMES:
        data = folder/arm
        report = json.loads((data/'report.json').read_bytes())
        matches = read_matches(data, truth)
        point = precision(matches, weights)
        np.testing.assert_allclose(point,[report['ant'][k] for k in ('AP','AP50')],atol=1e-8)
        np.testing.assert_allclose(precision(matches, np.asarray([i!=269 for i in ids], dtype=np.int32)),
                                   [report['ant_sensitivity'][k] for k in ('AP','AP50')],atol=1e-8)
        samples[arm] = np.stack([precision(matches,w) for w in draws])
        records[arm] = {'ant_AP_AP50':point.tolist(),'ant98_AP_AP50':precision(matches, sensitivity).tolist(),
                        'tied_scores_same_plan_different_tp':sum(m[-1] for m in matches)}
        print(arm,records[arm],flush=True)
    pairs = {}
    for name in NAMES:
        for ref in ('release','cubi','ant'):
            if ref == name:
                continue
            low, high = np.percentile(samples[name]-samples[ref],[2.5,97.5],axis=0)
            delta = np.subtract(records[name]['ant_AP_AP50'],records[ref]['ant_AP_AP50'])
            pairs[f'{name}-{ref}'] = {k:[float(estimate),float(lo),float(hi)] for k,estimate,lo,hi in zip(['AP','AP50'],delta,low,high)}
    (folder/'uncertainty.json').write_text(json.dumps({'seed':2027,'n':len(draws),'arms':records,'contrasts':pairs},indent=2))
    np.savez_compressed(folder/'bootstrap.npz',weights=draws,**samples)
    print(json.dumps({key:v for key,v in pairs.items() if key.endswith('-release') or key.endswith('-cubi')},indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
