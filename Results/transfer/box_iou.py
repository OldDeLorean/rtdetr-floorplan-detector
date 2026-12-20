"""Box-mask proxy vs CubiCasa House raster labels (F1_scaled); no GPU or retraining.

Use floortrans/loaders/{house,svg_utils}.py from CubiCasa/CubiCasa5k commit
c34440266665a11f4484eb06cd2e4b7d72ad76c1 on PYTHONPATH. Provide model.svg
files named like the GT's images but with the .svg extension. Run, for example:
python box_iou.py --svg svg_test --cache masks pilot01/release natural
"""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from floortrans.loaders.house import House

# Labels within the two independent CubiCasa planes, in detection class order.
CLASSES = ('wall', 'door', 'window', 'railing')
MAP = ((0, 2), (1, 2), (1, 1), (0, 8))


def parse(job):
    svg, dest, h, w = job
    house = House(str(svg), h, w)
    # Losslessly pack the independent room and icon IDs into one grayscale PNG.
    assert house.walls.max() < 16 and house.icons.max() < 16
    packed = house.walls | (house.icons << 4)
    assert cv2.imwrite(str(dest), packed)
    return dest.name


def evaluate(folder, images, cache):
    detections = defaultdict(list)
    for pred in json.loads((folder / 'cubi_pred.json').read_text()):
        if pred['score'] >= .25 and 1 <= pred['category_id'] <= 4:
            detections[pred['image_id']].append(pred)
    totals = np.zeros((4, 3), dtype=np.int64)
    for im in images:
        h, w = im['height'], im['width']
        bits = cv2.imread(str(cache / im['file_name']), cv2.IMREAD_GRAYSCALE)
        assert bits.shape == (h, w)
        truth = (bits & 15, bits >> 4)
        raster = np.zeros((2, h, w), np.uint8)
        # For collisions on the same plane, the higher confidence prediction wins.
        for p in sorted(detections[im['id']], key=lambda rec: rec['score']):
            layer, label = MAP[p['category_id'] - 1]
            x, y, bw, bh = p['bbox']
            x1, y1, x2, y2 = map(round, (x, y, x+bw, y+bh))
            raster[layer, max(0,y1):min(h,y2), max(0,x1):min(w,x2)] = label
        for i, (layer, label) in enumerate(MAP):
            target, pred = truth[layer] == label, raster[layer] == label
            totals[i] += (np.count_nonzero(target & pred), np.count_nonzero(target), np.count_nonzero(pred))
    overlap, gt_area, pred_area = totals.T
    iou = 100 * overlap / (gt_area + pred_area - overlap)
    recall = 100 * overlap / gt_area
    result = dict(plans=len(images), confidence=.25, mask_iou=dict(zip(CLASSES, iou.tolist())),
                  pixel_recall=dict(zip(CLASSES, recall.tolist())), counts=dict(zip(CLASSES,totals.tolist())))
    print(folder.name, result, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--svg', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('folders', nargs='+', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    images = json.loads((args.folders[0]/'cubi_gt.json').read_text())['images']
    assert len(images) == len({i['file_name'] for i in images}) == 400
    args.cache.mkdir(exist_ok=True)
    jobs = [(args.svg / Path(im['file_name']).with_suffix('.svg'), args.cache / im['file_name'],
             im['height'], im['width']) for im in images if not (args.cache / im['file_name']).exists()]
    if jobs:
        with ProcessPoolExecutor(4) as pool:
            for n, _ in enumerate(pool.map(parse, jobs), 1):
                if n % 100 == 0:
                    print(f'{n}/{len(jobs)} reference masks cached', flush=True)
    for folder in args.folders:
        assert json.loads((folder/'cubi_gt.json').read_text())['images'] == images
        result = evaluate(folder, images, args.cache)
        Path(f'{folder.name}_pixels.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
