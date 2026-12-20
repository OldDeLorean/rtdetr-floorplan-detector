"""Run after training: python compare.py /path/to/pilot01/release natural.

Requires the transfer pilot's uncertainty.py on PYTHONPATH. Both folders must
contain the original predictions, operating-point counts and matching test IDs.
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from uncertainty import precision, read_matches


def read(path):
    return json.loads(path.read_bytes())


def summary(folder):
    bbox = read(folder / 'report.json')
    op = read(folder / 'operating_point.json')
    pixels = read(Path(f'{folder.name}_pixels.json'))
    assert pixels['plans'] == 400 and pixels['confidence'] == .25
    for cls, (i, target, pred) in pixels['counts'].items():
        assert 0 < i <= min(target, pred)
        assert abs(100*i/(target+pred-i) - pixels['mask_iou'][cls]) < 1e-9
    for key, n in [('ant',100), ('cubi',400)]:
        assert bbox[key]['plans'] == n
        for k in ['AP','AP50']:
            series = bbox[key][k+'_by_class']
            assert len(series)==5 and abs(np.mean(list(series.values())) - bbox[key][k]) < 1e-8
        m = op[key]['micro']
        assert abs(200*m['matches'] / (2*m['matches'] + m['extra'] + m['missed']) - m['F1']) < 1e-8
        bbox[key]['at_025'] = {k:op[key][k] for k in ('micro','classes')}
    bbox['cubi']['pixel_proxy'] = pixels
    return bbox


def paired(release, natural, domain, results):
    first, second = release / f'{domain}_gt.json', natural / f'{domain}_gt.json'
    assert first.read_bytes() == second.read_bytes()
    truth = read(first)
    n = len(truth['images'])
    assert (n,len(truth['annotations'])) == {'ant':(100,6344),'cubi':(400,25968)}[domain]
    counts = np.ones(n, dtype=np.int32)
    draws = np.random.default_rng(2027).multinomial(n, np.full(n,1/n), size=1000).astype(np.int32)
    exclude = {'floorplan_269.png','floorplan_161.png'} if domain=='ant' else {'high_quality_5836_F1_scaled.png'}
    reduced = np.array([im['file_name'] not in exclude for im in truth['images']], dtype=np.int32)
    assert reduced.sum() == n-len(exclude)
    samples, points, subset = [], [], []
    for arm, folder in [('release',release),('natural',natural)]:
        # The original matcher expects the AntPlan filenames; its COCO logic is domain independent.
        with TemporaryDirectory() as temp:
            for suffix in ['pred','gt']:
                (Path(temp)/f'ant_{suffix}.json').symlink_to((folder/f'{domain}_{suffix}.json').resolve())
            matches = read_matches(Path(temp), truth)
        assert not any(item[-1] for item in matches), 'mixed hit/miss tie within one plan'
        point = precision(matches,counts)
        np.testing.assert_allclose(point,[results[arm][domain][k] for k in ['AP','AP50']],atol=1e-8,rtol=0)
        points.append(point)
        subset.append(precision(matches,reduced))
        samples.append(np.array([precision(matches,w) for w in draws]))
    low,high = np.percentile(samples[1]-samples[0],[2.5,97.5],axis=0)
    contrast = {metric:dict(delta=d,low=l,high=h,delta_excluding_overlaps=v) for metric,d,l,h,v in
                zip(['AP','AP50'],points[1]-points[0],low,high,subset[1]-subset[0])}
    np.savez_compressed(f'{domain}_paired.npz',weights=draws,release=samples[0],natural=samples[1])
    print(domain,contrast,flush=True)
    return contrast


if __name__=='__main__':
    base, joint = map(Path, sys.argv[1:])
    training = read(joint/'training.json')
    assert training['epochs']==60 and training['primary_images']==252000==training['cubi']+training['ant']
    result = dict(training=training, release=summary(base), natural=summary(joint))
    result['natural_minus_release'] = {k:paired(base,joint,k,result) for k in ['ant','cubi']}
    Path('full_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
