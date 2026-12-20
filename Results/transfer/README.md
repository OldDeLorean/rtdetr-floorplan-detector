# Reproduce the AntPlan detector comparisons

[Comparison table](../../README.md#does-adding-antplan-help) · [Per-class results, split IDs and confidence intervals](metrics.json)

The [full-budget comparison](../comparison_all_methods.md#full-training-from-coco)
starts from COCO and uses the entire training schedule. The separate pilot
asks how to spend a fixed number of additional updates starting with the
released CubiCasa-trained checkpoint. All experiments use one seed. None
replaces the repository checkpoint.

## Inputs

1. Use the [lossless AntPlan release](https://huggingface.co/datasets/OldDelorean/AntPlan/tree/adccdb74485f183c1cb377310faff664aaf3915e) at revision `adccdb74485f183c1cb377310faff664aaf3915e`. Place `data_structure.yaml`, `images/` and `labels/structure/` under `inputs/AntPlan/`. Use the clean PNGs, **not** the annotated overlays, rendered SVGs or recompressed JPEGs. The holdout corresponds to the validation IDs in [Roboflow structure v1](https://universe.roboflow.com/olddelorean/antplan-architectural-structure-detection-iclr-2027/dataset/1). It is not the Architect-Ant room-generation split. Plan 218 has structure labels and is included.
2. Place the same five-class [CubiCasa5K YOLO conversion used for training](../../README.md#retrain--evaluate-yourself) under `inputs/cubicasa5k_yolo/`, with `data.yaml`, `images/{train,test}/` and `labels/{train,test}/`. This conversion is not bundled. For this pilot, both datasets use axis-aligned YOLO boxes in the order `wall, door, window, railing, linkage_point`. The original polygon benchmark is separate. Never assume category IDs in a different export have this order.
3. Use the repository's `weights/rtdetr_l_autoresearch_60ep.pt` (SHA-256 in `metrics.json`). The baseline had COCO initialization followed by 60 epochs on CubiCasa5K. The AntPlan-only row **also starts from that baseline**.

## Full training from COCO

Add the CubiCasa validation files under `images/val` and `labels/val` in the
CubiCasa conversion. Use the environment below, including the same Ultralytics
version. For each run create a fresh working directory and place the official
[RT-DETR-L weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/rtdetr-l.pt)
and [AMP probe](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt)
in it. From the repository root, set `code` and `data` before changing into
that directory. Run once with `mix=natural`, then in a separate directory
with `mix=joint75`. Use an available GPU.

```bash
code=$PWD/Results/transfer
data=$PWD/inputs
mix=natural
cd "runs/$mix"
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python "$code/natural.py" --data "$data" --mix "$mix"
python "$code/natural.py" --data "$data" --mix "$mix" --evaluate
python "$code/operating_point.py" "$mix"
```

`fit/weights/last.pt` is the evaluated checkpoint. `draws.jsonl` records
every primary draw and `split.json` the allowed files. The natural sampler
draws without replacement within a budget epoch. The 75:25 sampler cycles
through shuffled AntPlan draws and avoids repeated plans within a batch.
The same optimizer, learning-rate schedule, augmentation and six workers
are used in both runs. Mosaic closes for the final ten epochs.

To regenerate the chart from [published scores](full_metrics.json), run
`python chart.py full_metrics.json ../comparison_chart.png` in this directory.
To regenerate scores, first run the release-only evaluation below. From a
new analysis directory, use the three result folders named `release`,
`natural` and `joint75` as inputs to `box_iou.py` and then `compare.py` in
that order. The former needs the original CubiCasa test SVGs and pinned
`House` parser described in its docstring; we used a separate CPU environment
with NumPy 1.26.4, SciPy 1.10.1, scikit-image 0.24.0, svgpathtools 1.6.1 and
OpenCV 4.10.0.84. The latter uses the pilot environment. The two scripts
write intermediate pixel summaries and `full_metrics.json` in the working
directory.

## Short fine-tuning pilot

From the repository root, in a Python 3.10 environment with CUDA-enabled PyTorch 2.6.0 and torchvision 0.21.0. The pilot used one 80 GB A100. Choose an available physical GPU and a new output directory. The scripts refuse to overwrite a training arm.

```bash
pip install ultralytics==8.4.14 numpy==2.2.6 scipy==1.15.3 pycocotools==2.0.11 opencv-python==4.12.0.88
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
out=runs/transfer-01
python Results/transfer/transfer.py --data inputs --out "$out" --weights weights/rtdetr_l_autoresearch_60ep.pt
python Results/transfer/operating_point.py "$out"/release "$out"/cubi "$out"/pooled "$out"/balanced "$out"/ant
python Results/transfer/uncertainty.py "$out"
```

`transfer.py` writes the training draw order, losses, final weights, ground truth, raw predictions and COCO metrics for each arm as applicable. To score only the original detector, append `--arm release` to the first Python command and pass just its output directory to `operating_point.py`. The uncertainty calculation requires all five arms.

## Training and evaluation

- Seed 0, 384 AdamW updates of 12 images, all layers trainable, BF16 autocast, learning rate 0.00003 after a 20-step linear warmup, then cosine decay to 0.000003. Weight decay 0.0005, gradient norm cap 1. Inputs stretch to 1024 × 1024 with independent horizontal and vertical flips at probability 0.5. No mosaic, checkpoint selection, confidence tuning or early stopping. We stored the final weights in FP16 and evaluated in FP32.
- Each continuation sees 4,608 draws. Pooled training visits the 4,200 CubiCasa and 405 AntPlan training images once, then draws three further CubiCasa images. Balanced training uses 2,304 draws from each source, cycling through shuffled AntPlan plans; it sees only 2,304 distinct CubiCasa training files. The two single-source controls cycle through their own shuffled training splits. Draw counts are not unique-image counts.
- COCO box AP uses a 0.001 prediction floor, up to 300 queries, the standard 100 detections per image per class for AP, and five equally weighted classes. F1 uses all predictions passing `predict.py`'s 0.25 confidence cutoff, matched once per class and image at IoU ≥ 0.50. We pool TP, FP and FN over the dataset. A box unmatched to the reference is not necessarily a real-world error if a reference label is missing.
- The matched contrast is against continued CubiCasa-only training. The balanced model improved AntPlan AP in all five classes, most for junctions (+10.67) and railings (+9.43). At the default confidence it also produced 2,556 unmatched junction predictions versus 1,057 in the control. AP and fixed-threshold usability therefore give different rankings.
- Confidence intervals use 1,000 paired whole-plan bootstrap resamples of AntPlan-100, seed 2027. AP is recomputed from the per-image COCO matches. The three numbers for each contrast in `metrics.json` are the estimate and 2.5th and 97.5th percentiles, in points. This measures uncertainty from the sampled plans, not variation across training runs.

## Holdout checks

All 100 AntPlan plans (6,344 structural boxes) were excluded from the updates. No byte-identical image crossed from either training set into AntPlan-100. The split is by drawing, not by building: a visual similarity screen found related shells across splits (269 vs 189/185 and 161 vs 162). Removing test plans 269 and 161 changes the balanced-vs-control AP difference from +6.89 to +6.87. This sensitivity check is not a guarantee of building independence.

The local CubiCasa conversion contains a byte-identical image and label pair across the original train/test split: `colorful_6296_F1_scaled` and `high_quality_5836_F1_scaled`. We kept the standard 400-image test for comparison. Excluding that test image changes each row's CubiCasa AP by less than 0.09 points. The public baseline was already trained on the original split.

[AntPlan's structural annotation process](https://huggingface.co/datasets/OldDelorean/AntPlan) used proposals from a related CubiCasa-trained RT-DETR-X. These results measure agreement with the available reference boxes, not independent verification of the physical structure or a result from the ICLR paper.
