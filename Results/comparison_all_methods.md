# CubiCasa5K structural elements — all four methods, unified metrics

The updated chart compares RT-DETR-L training recipes on AntPlan and
CubiCasa5K. The reference methods cover different tasks. MuraNet reports
a custom split; the other CubiCasa measurements use the official 400 test plans.
Head-to-head details per method: [vs_cubicasa5k.md](vs_cubicasa5k.md) ·
[vs_muranet.md](vs_muranet.md) · [vs_xmarva.md](vs_xmarva.md).

![comparison chart](comparison_chart.png)

## Full training from COCO

Blue, teal and purple are independent 60-epoch RT-DETR-L runs starting
from COCO, not the short fine-tuning experiments. All use the
[same test sets and class definitions](transfer/). The natural run drew
229,754 CubiCasa and 22,246 AntPlan primary images, uniformly sampling
4,200 of the 4,605 training plans each epoch. The 75:25 run drew 189,000
CubiCasa and 63,000 AntPlan primary images. Each full batch contained
12 CubiCasa and 4 AntPlan plans, with 6 and 2 in the last half-batch.
Both joint runs finished 3,998 optimizer updates. Augmentation can add
mosaic tiles; the budget counts primary images only. We used the 400
CubiCasa validation plans separately and scored the final EMA of each
joint run, not the checkpoint with the best test performance.

**AP changes in points (95% paired plan-bootstrap intervals):**

| Comparison | AntPlan-100 | CubiCasa-400 |
|---|---:|---:|
| Natural − release | +7.29 [+5.31, +9.30] | −0.22 [−0.63, +0.22] |
| 75:25 − release | +5.68 [+3.65, +8.05] | −0.72 [−1.16, −0.31] |
| 75:25 − natural | −1.60 [−2.86, −0.19] | −0.51 [−0.89, −0.14] |

These intervals describe variation across test plans, not training seeds.
They use unrounded scores. The largest natural-mixture gains over the
release on AntPlan were for junctions (+12.18 AP) and railings (+11.28 AP).

[Full metrics](transfer/full_metrics.json) · [Training](transfer/natural.py)
· [Pixel evaluation](transfer/box_iou.py) · [Paired intervals](transfer/compare.py)
· [Render chart](transfer/chart.py)

- Box AP uses the same five-class, YOLO-derived references and COCO scorer
  for all three runs. Four shared classes appear in the CubiCasa class panel;
  the mean includes junctions. AntPlan uses detector-assisted annotations.
- The 95% intervals resample whole plans in pairs 1,000 times (seed 2027).
  Excluding AntPlan 161 and 269, which have similar shells in training,
  changes the natural gain from +7.29 to +7.27 AP. Dropping the known
  CubiCasa train/test duplicate changes the difference from −0.22 to −0.20.
- Pixel IoU uses the original [CubiCasa5K](https://doi.org/10.5281/zenodo.2613548)
  test SVGs parsed by [House](https://github.com/CubiCasa/CubiCasa5k/blob/c34440266665a11f4484eb06cd2e4b7d72ad76c1/floortrans/loaders/house.py)
  at F1_scaled size. Each RT-DETR-L model uses the same 0.25 threshold,
  rounded half-open rectangles and separate room and icon planes. Higher
  confidence wins overlapping pixels on a plane. IoU pools pixels across
  all 400 plans. This is a box proxy, not segmentation.
- The original report below used polygon-derived boxes and a separate
  rasterizer. The chart uses all three runs rescored together rather than
  taking the release values from that report. For example, release
  railing IoU is 35.7 in the chart versus 34.5 in the historical table.
  The other methods' numbers are unchanged.

## Original CubiCasa comparison (2026-07-18)

No single metric is natively reported by all four works, so the unified view
has two blocks, each computed identically for every method that can produce it
("—" = not applicable / not published).

## Block 1 — pixel IoU (%), the segmentation-style view

| class   | **Ours** (box-raster ‡) | CubiCasa5K (measured seg) | MuraNet (paper seg †) | xmarva (box-raster ‡) |
|---------|--------------------------|---------------------------|------------------------|------------------------|
| wall    | 76.9                     | 72.2                      | **78.4**               | 27.2                   |
| door    | **66.4**                 | 52.0                      | —                      | —                      |
| window  | **74.1**                 | 65.4                      | —                      | —                      |
| railing | **34.5**                 | 22.9                      | —                      | —                      |

## Block 2 — standard COCO bbox AP50 (%), the detection view

| class   | **Ours** (measured) | CubiCasa5K | MuraNet (paper †, 1536²) | xmarva (measured) |
|---------|---------------------|------------|---------------------------|--------------------|
| wall    | **82.3**            | —          | —                         | 29.0               |
| door    | 89.8                | —          | **91.2**                  | —                  |
| window  | 89.3                | —          | **92.2**                  | —                  |
| railing | **55.0**            | —          | —                         | —                  |
| door/window AP@[.5:.95] mean | **59.9** | — | 53.8                 | —                  |

† paper numbers (MuraNet released no code/weights; input 1536² vs our 1024²).
‡ axis-aligned predicted boxes rasterized as masks — an optimistic proxy for
thin/diagonal objects, **not** true segmentation IoU.
CubiCasa5K's column in Block 1 is *measured* by us with their released model,
their own eval code and TTA (reproduces their paper within ~1.5 pt/class).

## Our full model card (canonical polygon-GT protocol, strictest of all)

Our own 5-class numbers under the canonical evaluator (axis-aligned box
predictions vs **polygon** GT, Shapely IoU — measured ≈ 0.1–0.15 *stricter*
than the COCO bbox AP above; the two AP columns are not comparable to Block 2):

| class | AP@0.5 | AP@0.75 |
|---|---|---|
| wall | 0.733 | 0.475 |
| door | 0.848 | 0.609 |
| window | 0.855 | 0.651 |
| railing | 0.470 | 0.192 |
| linkage_point | 0.566 | 0.237 |
| **mAP (5-class)** | 0.694 | **0.433** |

No reference method models railing detection or linkage points at all —
breadth is ours alone.

## Which checkpoint is "Ours"

`weights/rtdetr_l_autoresearch_60ep.pt` — the autoresearch-best schedule
(warmup=1, lrf=0.1, cos_lr, flipud=0.5; optimizer auto→AdamW lr 0.00111)
retrained for a full 60 epochs on 2026-07-18. **Chosen over the former 60ep
baseline on 2026-07-18** because the priority classes decide: it wins
wall/door/window at both AP@0.5 and AP@0.75 on the canonical protocol
(wall AP75 +4.1, door AP75 +6.8) and wins **every** class under the COCO
protocol. Its only regression is polygon-GT railing (−2.5 AP50, the
rarest/noisiest class), which alone turns the 5-class canonical mAP@0.5 into
a −0.0013 "tie" (0.6941 vs 0.6954); the val curve was saturated after ep≈50,
so longer training was not warranted.

## Verdicts, one line each

- **vs CubiCasa5K (2019):** we beat their segmentation model *in their own
  metric* on all four classes (+4.7 wall, +14.4 door, +8.7 window, +11.6
  railing IoU pts vs their measured numbers), with the box≠mask proxy caveat.
- **vs MuraNet (2023):** they report +2.1 door/window AP50 — but on a custom
  split (possibly validation), with a 1000-epoch budget, unverifiable, and
  within the measured ±2 pt split-noise floor; we lead the stricter
  AP@[.5:.95] by **+6.1 pt** (far outside that floor) and tie their YOLOv3
  baseline at AP50 (89.6). Wall: their true seg-IoU 78.4 ≈ our proxy 77.5.
- **vs xmarva:** under a fully identical protocol we lead wall detection
  82.3 vs 29.0 AP50 (their released checkpoint is room-focused — 88.7 room
  AP50 on their own GT — a class we don't model).
- **Breadth & size:** only our model covers all five structural classes in
  one detector — 32.8 M params in a 66 MB FP16 inference checkpoint,
  **2.7× fewer params than xmarva's Cascade R-CNN** (88.3 M / 353 MB FP32
  weights; their released 712 MB file is half optimizer state). CubiCasa5K's
  hourglass is smaller (17.4 M) but segmentation-only — and we beat it in its
  own metric. MuraNet released no weights.

## Caveat discipline (read before quoting any row)

1. Polygon-GT AP (our canonical protocol) is ~0.1–0.15 stricter than bbox-GT
   COCO AP — never mix the two in one column; this file never does.
2. Box-raster IoU (‡) over-credits axis-aligned thin objects and over-covers
   diagonal ones; it is a proxy on both sides of Block 1 where marked.
3. Input resolution differs: ours 1024², MuraNet 1536², CubiCasa5K original
   size + TTA, xmarva 1333×800. The resolution difference does not explain
   MuraNet's AP50 lead (verified by a 1536² retrain — see `vs_muranet.md`).
4. MuraNet rows are unverifiable paper numbers — **and measured on a custom
   4000/500/500 split, not the official test set** (possibly their validation
   set; their paper's figures are all "Validation …" and the tables don't
   name the split; they also train 1000 epochs vs our 60). Split choice alone
   moves per-class AP50 by ~±2 pt (measured with our model, official
   val vs test), i.e. MuraNet's +2.1 AP50 margin sits inside the
   comparability noise. Every non-MuraNet number in this folder was measured
   by us.
5. Erratum: CubiCasa5K paper icon columns are frequently misquoted; correct
   test IoU is window 66.8 / door 53.6 (69.2 is Closet). Verified from the
   arXiv source and reproduced by measurement.
