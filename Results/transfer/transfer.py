"""Run one fixed-budget structural detection pilot arm, without test-time model selection.

CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=2 python transfer.py --data inputs --out run1 \
    --weights detector/weights/rtdetr_l_autoresearch_60ep.pt --arm release pooled

Requires Ultralytics 8.4.14, PyTorch 2.6, OpenCV, PyYAML, pycocotools, Pillow, SciPy.
Inputs: Hugging Face OldDelorean/AntPlan (adccdb74) in inputs/AntPlan, and the
same five-class YOLO export as the released detector in inputs/cubicasa5k_yolo.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from torch.utils.data import DataLoader
from ultralytics import RTDETR
import yaml

CLASSES = ['wall', 'door', 'window', 'railing', 'linkage_point']
# Public AntPlan structural detection v1 validation IDs, reserved as test here.
HELDOUT = {3,5,7,8,12,22,27,35,38,42,46,51,54,60,75,78,89,90,93,94,95,96,101,107,110,121,128,130,140,142,144,145,146,152,154,155,161,165,170,171,176,178,180,181,188,199,202,208,209,210,214,216,225,232,243,246,247,248,251,255,259,263,264,265,269,270,280,288,299,316,317,320,321,325,344,353,360,373,376,382,383,384,393,400,410,418,423,427,428,448,450,454,461,466,470,473,486,496,499,505}
ARMS = ('release', 'pooled', 'balanced', 'ant', 'cubi')
BATCH, STEPS, SIZE = 12, 384, 1024
SEED = 0


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset(root):
    ant, cubi = root / 'AntPlan', root / 'cubicasa5k_yolo'
    for config in [ant / 'data_structure.yaml', cubi / 'data.yaml']:
        assert yaml.safe_load(config.read_text())['names'] == CLASSES
    assert len(HELDOUT) == 100 and HELDOUT <= set(range(1, 506))
    groups = {}
    for name in ('train', 'test'):
        groups['ant_' + name] = [(ant / 'images' / f'floorplan_{i}.png',
                                 ant / 'labels' / 'structure' / f'floorplan_{i}.txt')
                                for i in range(1, 506) if (i in HELDOUT) == (name == 'test')]
        groups['cubi_' + name] = [(p, cubi / 'labels' / name / (p.stem + '.txt'))
                                 for p in sorted((cubi / 'images' / name).glob('*.png'))]
    for name, n in [('ant_test', 100), ('ant_train', 405), ('cubi_test', 400), ('cubi_train', 4200)]:
        assert len(groups[name]) == n and all(p.is_file() and label.is_file() for p, label in groups[name])
    return groups


def labels(path):
    boxes = np.loadtxt(path, dtype=np.float32, ndmin=2)
    assert boxes.shape[1] == 5 and np.isfinite(boxes).all() and (boxes[:, 3:] > 0).all(), path
    assert np.isin(boxes[:, 0], range(5)).all(), path
    # YOLO labels are rounded to six decimals. Clip edge boxes before flips.
    half = boxes[:, 3:5] * 0.5
    lo, hi = np.maximum(boxes[:, 1:3] - half, 0), np.minimum(boxes[:, 1:3] + half, 1)
    assert (hi > lo).all(), path
    boxes[:, 1:3], boxes[:, 3:5] = (lo + hi) / 2, hi - lo
    return boxes


def order(arm, groups):
    rng = np.random.default_rng(SEED)
    ant, cubi = groups['ant_train'], groups['cubi_train']
    n = BATCH * STEPS

    def sample(pool, count):
        draws = []
        while len(draws) < count:
            draws.extend(pool[i] for i in rng.permutation(len(pool))[:count - len(draws)])
        return draws

    if arm == 'balanced':
        return [v for pair in zip(sample(ant, n // 2), sample(cubi, n // 2)) for v in pair]
    return sample({'ant': ant, 'cubi': cubi, 'pooled': cubi + ant}[arm], n)


class TrainSamples:
    def __init__(self, items):
        self.items = items
        self.flips = np.random.default_rng(SEED + 1).random((len(items), 2)) < 0.5

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image, ann = self.items[index]
        px = cv2.resize(cv2.imread(str(image)), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        boxes = labels(ann)
        flip_x, flip_y = self.flips[index]
        if flip_x:
            px = px[:, ::-1]
            boxes[:, 1] = 1 - boxes[:, 1]
        if flip_y:
            px = px[::-1]
            boxes[:, 2] = 1 - boxes[:, 2]
        return px[:, :, ::-1], boxes


def collate(rows):
    pixels, boxes = zip(*rows)
    packed = torch.from_numpy(np.concatenate(boxes))
    return {'img': torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2),
            'batch_idx': torch.from_numpy(np.repeat(np.arange(len(rows)), list(map(len, boxes)))),
            'cls': packed[:, 0].long(), 'bboxes': packed[:, 1:]}


def train(weights, groups, arm, dest):
    draws = order(arm, groups)
    assert len(draws) == BATCH * STEPS
    assert set(draws).isdisjoint(groups['ant_test'] + groups['cubi_test'])
    counts = Counter('ant' if p.stem.startswith('floorplan_') else 'cubi' for p, _ in draws)
    print(arm, 'draws:', counts, 'unique:', len(set(draws)), flush=True)
    (dest / 'draws.txt').write_text(''.join(p.name + '\n' for p, _ in draws))
    loader = DataLoader(TrainSamples(draws), batch_size=BATCH, num_workers=5, pin_memory=True,
                        collate_fn=collate, multiprocessing_context='fork')
    net = RTDETR(str(weights)).model.float()
    assert list(net.names.values()) == CLASSES
    # Released checkpoint is stripped/frozen. Restore gradients and rebuild the loss on this device.
    net.requires_grad_(True).to('cuda').train()
    net.criterion = net.init_criterion()
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-5, weight_decay=5e-4, fused=True)
    start = time.monotonic()
    losses = []
    for step, batch in enumerate(loader, 1):
        warm = min(1., step / 20)
        angle = math.pi * max(step - 20, 0) / (STEPS - 20)
        optimizer.param_groups[0]['lr'] = 3e-5 * warm * (0.55 + 0.45 * math.cos(angle))
        optimizer.zero_grad(set_to_none=True)
        batch['img'] = batch['img'].to('cuda', non_blocking=True).float().div_(255.)
        # Keep batch_idx on CPU: the native loss counts the per-plan targets on the host.
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, _ = net(batch)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1., error_if_nonfinite=True)
        optimizer.step()
        losses.append((step, float(loss.detach()), float(grad), optimizer.param_groups[0]['lr']))
        if step in (1, 10) or step % 48 == 0:
            print(f'{arm} {step}/{STEPS}: loss {losses[-1][1]:.3f}, {time.monotonic()-start:.1f}s, peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB', flush=True)
    assert len(losses) == STEPS and np.isfinite(losses).all()
    np.savetxt(dest / 'training.csv', losses, header='update,loss,gradient_norm,learning_rate', delimiter=',', comments='')
    # Match the storage precision of the public detector. Never pick a checkpoint using held-out AP.
    target = dest / 'final.pt'
    net.eval().requires_grad_(False).cpu().half()
    del net.criterion
    torch.save({'model': net, 'train_args': {'task': 'detect', 'imgsz': SIZE, 'data': arm, 'seed': SEED},
                'updates': STEPS, 'version': '8.4.14'}, target)
    return target


def ground_truth(items):
    images, anns = [], []
    for i, (image, ann) in enumerate(items, 1):
        with Image.open(image) as f:
            w, h = f.size
        images.append({'id': i, 'file_name': image.name, 'width': w, 'height': h})
        for c, cx, cy, bw, bh in labels(ann).astype(float):
            bbox = [(cx - bw/2) * w, (cy - bh/2) * h, bw*w, bh*h]
            anns.append({'id': len(anns) + 1, 'image_id': i, 'category_id': int(c) + 1, 'bbox': bbox,
                         'area': bbox[2] * bbox[3], 'iscrowd': 0})
    return {'images': images, 'annotations': anns, 'categories': [{'id': i+1, 'name': n} for i,n in enumerate(CLASSES)]}


def score(gt, predictions, omit=()):
    with redirect_stdout(io.StringIO()):
        data = COCO()
        data.dataset = gt
        data.createIndex()
        pred = data.loadRes([row.copy() for row in predictions])
        ev = COCOeval(data, pred, 'bbox')
        ev.params.imgIds = [im['id'] for im in gt['images'] if im['file_name'] not in omit]
        ev.evaluate()
        ev.accumulate()
    p = ev.eval['precision'][:, :, :, 0, -1]
    assert np.isfinite(p).all() and (p >= 0).all(), 'one or more classes not represented'
    def per_class(slice_):
        return dict(zip(CLASSES, map(float, 100 * slice_.mean((0, 1)))))
    return {'plans': len(ev.params.imgIds), 'AP50': float(p[0].mean() * 100), 'AP75': float(p[5].mean() * 100),
            'AP': float(p.mean() * 100), 'AP50_by_class': per_class(p[:1]), 'AP_by_class': per_class(p)}


def validate(weights, groups, dest):
    model = RTDETR(str(weights))
    assert list(model.names.values()) == CLASSES
    report = {}
    for domain, exclusion in [('ant', 'floorplan_269.png'), ('cubi', 'high_quality_5836_F1_scaled.png')]:
        items = groups[domain + '_test']
        gt = ground_truth(items)
        predictions = []
        with ThreadPoolExecutor(4) as pool:
            for begin in range(0, len(items), 8):
                arrays = list(pool.map(cv2.imread, [str(p) for p,_ in items[begin:begin+8]]))
                results = model.predict(arrays, conf=.001, iou=.5, max_det=300, imgsz=SIZE, verbose=False,
                                        device='cuda:' + os.environ['CUDA_VISIBLE_DEVICES'], half=False)
                assert len(results) == len(arrays)
                for i,res in enumerate(results, begin + 1):
                    im = gt['images'][i-1]
                    assert res.orig_shape == (im['height'], im['width'])
                    for x1,y1,x2,y2,s,c in res.boxes.data.cpu().numpy().tolist():
                        predictions.append({'image_id': i, 'category_id': int(c)+1,
                                            'bbox': [x1,y1,x2-x1,y2-y1], 'score': s})
        (dest / (domain + '_gt.json')).write_text(json.dumps(gt, allow_nan=False))
        (dest / (domain + '_pred.json')).write_text(json.dumps(predictions, allow_nan=False))
        report[domain] = score(gt, predictions)
        report[domain + '_sensitivity'] = score(gt, predictions, [exclusion])
        print(dest.name, domain, json.dumps(report[domain]), flush=True)
    (dest / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS, nargs='+', default=list(ARMS))
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'].isdigit() and torch.cuda.device_count() == 1
    print('GPU:', torch.cuda.get_device_name(0), 'release:', digest(args.weights), flush=True)
    cv2.setNumThreads(1)
    groups = dataset(args.data)
    for arm in args.arm:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        dest = args.out / arm
        dest.mkdir(parents=True, exist_ok=False)
        path = args.weights if arm == 'release' else train(args.weights, groups, arm, dest)
        validate(path, groups, dest)
        print('DONE', arm, digest(path), flush=True)


if __name__ == '__main__':
    main()
