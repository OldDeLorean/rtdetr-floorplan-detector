"""Joint training from COCO with a 60 x 4200 primary-image budget.

In a fresh folder with official rtdetr-l.pt and yolo26n.pt (AMP probe), run
CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=2 python natural.py --data /path/to/inputs.
Add --mix joint75 for 75:25 sampling. Use Ultralytics 8.4.14 as in the pilot.
After training, repeat with --evaluate to score the last checkpoint.
"""
import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import ultralytics
import yaml
from torch.utils.data import RandomSampler, Sampler
from ultralytics.data.build import InfiniteDataLoader, seed_worker
from ultralytics.models.rtdetr.train import RTDETRTrainer

from transfer import CLASSES, HELDOUT, RTDETR, dataset, digest, validate

COCO_SHA = '6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f'
EPOCHS, PER_EPOCH, BATCH = 60, 4200, 16
ROOT = Path.cwd()


def save(name, data):
    (ROOT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def stage(data, mix):
    groups = dataset(data)
    cubi = data / 'cubicasa5k_yolo'
    val = [(f, cubi / 'labels/val' / (f.stem + '.txt')) for f in sorted((cubi / 'images/val').glob('*.png'))]
    assert len(val) == 400 and all(p.is_file() for _, p in val)
    train = groups['cubi_train'] + groups['ant_train']
    test = groups['ant_test'] + groups['cubi_test']
    assert len(set(train + val + test)) == len(train) + len(val) + len(test)
    view = ROOT / 'view'
    view.mkdir()
    for split, pairs in [('train', train), ('val', val)]:
        for kind in ['images', 'labels']:
            (view / kind / split).mkdir(parents=True)
        for image, label in pairs:
            (view / 'images' / split / image.name).symlink_to(image)
            (view / 'labels' / split / label.name).symlink_to(label)
    config = view / 'data.yaml'
    config.write_text(yaml.safe_dump(dict(path=str(view),train='images/train',val='images/val',names=CLASSES)))
    save('split.json', {**{k: [x.name for x, _ in v] for k, v in groups.items()}, 'cubi_val': [x.name for x, _ in val],
                        'ant_holdout_ids':sorted(HELDOUT), 'COCO_sha256':COCO_SHA, 'seed':0,
                        'primary_images_per_epoch':PER_EPOCH, 'epochs':EPOCHS, 'batch':BATCH, 'mix':mix})
    print('SPLIT verified: 4200 + 405 train, 400 separate validation, 100 + 400 test', flush=True)
    return config


class JointSampler(Sampler):
    """75:25 primary images, no duplicate plan within a batch, even across passes."""
    def __init__(self, paths, seed):
        self.rng = random.Random(seed)
        self.ant, self.cubi = [], []
        for i, path in enumerate(paths):
            pool = self.ant if Path(path).name.startswith('floorplan_') else self.cubi
            pool.append(i)
        assert len(self.ant) == 405 and len(self.cubi) == 4200

    def __len__(self):
        return PER_EPOCH

    def __iter__(self):
        rand = self.rng
        cubi = rand.sample(self.cubi, 3150)
        ant = []
        for start in range(0, len(cubi), 12):
            group = cubi[start:start+12]
            size = len(group) // 3
            if len(ant) < size:
                # The 405-plan boundary can fall inside a batch. Do not repeat
                # leftover plans at the start of the next shuffled pass.
                remaining = [i for i in self.ant if i not in ant]
                first = rand.sample(remaining, size-len(ant))
                rest = [i for i in self.ant if i not in first]
                rand.shuffle(rest)
                ant = rest + first + ant
            group.extend(ant[-size:])
            del ant[-size:]
            rand.shuffle(group)
            yield from group


def check_epoch(names, mix):
    assert len(names) == PER_EPOCH
    if mix == 'natural':
        assert len(set(names)) == PER_EPOCH
    else:
        for i in range(0, len(names), BATCH):
            batch = names[i:i+BATCH]
            assert len(set(batch)) == len(batch)
            assert sum(f.startswith('floorplan_') for f in batch) * 4 == len(batch)
        assert len(set(names)) == 3150 + 405
    assert not set(names).intersection(f'floorplan_{i}.png' for i in HELDOUT)


class NaturalTrainer(RTDETRTrainer):
    mix = 'natural'

    def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode='train'):
        if mode != 'train':
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        assert rank == -1 and batch_size == BATCH
        training = self.build_dataset(dataset_path, mode, batch_size)
        assert len(training) == 4605, 'unreadable or filtered training images'
        rng = torch.Generator().manual_seed(self.args.seed)
        if self.mix == 'natural':
            sampler = RandomSampler(training, replacement=False, num_samples=PER_EPOCH, generator=rng)
        else:
            sampler = JointSampler(training.im_files, self.args.seed)
        return InfiniteDataLoader(training, batch_size=batch_size, sampler=sampler,
                                  num_workers=self.args.workers, prefetch_factor=4, pin_memory=True,
                                  worker_init_fn=seed_worker, generator=rng, collate_fn=training.collate_fn)

    def preprocess_batch(self, batch):
        self.primary.extend(Path(f).name for f in batch['im_file'])
        return super().preprocess_batch(batch)


class Joint75Trainer(NaturalTrainer):
    mix = 'joint75'


def init_training(t):
    assert len(t.train_loader) == math.ceil(PER_EPOCH / BATCH) and len(t.test_loader.dataset) == 400
    assert list(t.model.names.values()) == CLASSES and isinstance(t.optimizer, torch.optim.AdamW)
    assert t.amp and t.batch_size == BATCH and t.epochs == EPOCHS
    t.real_steps = 0
    t.primary = []
    t.started = time.monotonic()
    def step_completed(opt, args, kwargs):
        t.real_steps += 1
        if t.real_steps in (3, 25, 50) or t.real_steps % 250 == 0:
            loss = float(t.loss.detach())
            assert math.isfinite(loss)
            msg = dict(epoch=t.epoch+1, optimizer_steps=t.real_steps, batch_loss=loss, lr=opt.param_groups[0]['lr'],
                       primary_images=t.epoch*PER_EPOCH+len(t.primary), elapsed_s=round(time.monotonic()-t.started,1),
                       peak_gib=round(torch.cuda.max_memory_allocated()/2**30,2))
            with open('updates.jsonl', 'a') as log:
                log.write(json.dumps(msg, allow_nan=False) + '\n')
            print('UPDATE', json.dumps(msg), flush=True)
    t.optimizer.register_step_post_hook(step_completed)


def end_epoch(t):
    check_epoch(t.primary, t.mix)
    ant = sum(f.startswith('floorplan_') for f in t.primary)
    with open('draws.jsonl', 'a') as out:
        out.write(json.dumps(dict(epoch=t.epoch+1, ant=ant, cubi=PER_EPOCH-ant, steps=t.real_steps,
                                  images=t.primary)) + '\n')
    print(f'EPOCH {t.epoch+1} primary: {ant} AntPlan, {PER_EPOCH-ant} CubiCasa; {t.real_steps} updates', flush=True)
    t.primary.clear()


def train(data, mix):
    weights = ROOT / 'rtdetr-l.pt'
    assert digest(weights) == COCO_SHA and ultralytics.__version__ == '8.4.14'
    model = RTDETR(str(weights))
    assert len(model.names) == 80 and not (ROOT / 'fit').exists()
    cfg = stage(data, mix)
    trainer = NaturalTrainer if mix == 'natural' else Joint75Trainer
    model.add_callback('on_train_start', init_training)
    model.add_callback('on_train_epoch_end', end_epoch)
    model.train(trainer=trainer, data=str(cfg), project=str(ROOT), name='fit',
                epochs=EPOCHS, imgsz=1024, batch=BATCH, nbs=64, workers=6,
                device=os.environ['CUDA_VISIBLE_DEVICES'], optimizer='auto', seed=0,
                patience=0, warmup_epochs=1.0, cos_lr=True, lrf=0.1,
                weight_decay=0.0005, mosaic=1.0, close_mosaic=10, flipud=0.5, fliplr=0.5,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.2, translate=0.1, scale=0.5,
                plots=False, save_period=10, amp=True, deterministic=True)


def evaluate(data, mix):
    with open('fit/results.csv') as stream:
        epochs = list(csv.DictReader(stream))
    assert [int(row['epoch']) for row in epochs] == list(range(1, EPOCHS+1))
    assert all(math.isfinite(float(x)) for row in epochs for x in row.values())
    manifest = json.loads(Path('split.json').read_text())
    assert manifest['mix'] == mix
    groups = dataset(data)
    for name, pairs in groups.items():
        assert [p.name for p, _ in pairs] == manifest[name]
    allowed = set(manifest['cubi_train'] + manifest['ant_train'])
    seen = set()
    ant_total = 0
    with open('draws.jsonl') as log:
        for n, line in enumerate(log, 1):
            rec = json.loads(line)
            names = set(rec['images'])
            check_epoch(rec['images'], mix)
            assert n == rec['epoch'] and names <= allowed
            assert rec['ant'] == sum(f.startswith('floorplan_') for f in rec['images'])
            ant_total += rec['ant']
            seen.update(names)
    assert n == EPOCHS and seen == allowed
    last = Path('fit/weights/last.pt')
    dest = Path(mix)
    dest.mkdir()
    save(dest / 'training.json', dict(primary_images=n*PER_EPOCH, ant=ant_total, cubi=n*PER_EPOCH-ant_total,
                                       optimizer_steps=rec['steps'], epochs=n, last_sha256=digest(last)))
    validate(last, groups, dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--mix', choices=('natural','joint75'), default='natural')
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'].isdigit() and torch.cuda.device_count() == 1
    print('DEVICE', torch.cuda.get_device_name(0), flush=True)
    (evaluate if args.evaluate else train)(args.data.resolve(), args.mix)
