# Training Mista

## Setup

* Data: MegaDepth training scenes (scene-info `.npz` index + `MegaDepth_v1`
  images and depths), 832x832 letterboxed input, correspondence supervision
  from depth and pose.
* Hardware used for the paper: a single NVIDIA A100 (80 GB), batch size 8.
* Optimiser: AdamW, weight decay 0.01. No learning-rate warmup.

## Learning-rate schedule

Stages 1-2: initial LR 5e-4, held **constant** for the first 200K iterations,
then multiplied by 0.95 every 10K iterations.

Stage 3: LR 3e-5, multiplied by 0.95 every 5K iterations.

Implemented in `src/optimizers/__init__.py`; all constants live in
`src/config/default.py`.

## Three-stage curriculum

| Stage | Iterations | Trainable | Loss |
|---|---|---|---|
| `dense` | 0-300K | coarse/dense pathway | coarse directional dense loss |
| `joint` | 300K-800K | all modules | dense + fine + sub-pixel |
| `fine_only` | 800K-1M | fine branch + sub-pixel heads | sub-pixel wing losses |

Procedure: set `TRAIN_STAGE` in `src/config/default.py`, point `RESUME_FROM`
in `train.py` at the previous stage's checkpoint, and run `python train.py`.

Notes:

* In `dense`, the fine losses are not computed; the coarse pathway stabilises
  before any fine-level gradient touches it. The fine branch and the
  sub-pixel heads are frozen in this stage.
* In `joint`, the losses are weighted coarse 1.0 and fine 0.25, with the two
  wing-supervised sub-pixel terms at 1.0 each.
* In `fine_only`, the dense pathway is frozen (frozen BatchNorm modules are
  kept in eval mode so their running statistics stop updating) and the fine
  cascade and both sub-pixel heads are updated under the wing objectives.
  This final stage alone improves MegaDepth AUC@5 by 2.0 points.

## Supervision details

* Coarse: directional exact-cell positives from grid-center reprojection
  (A->B from A centers, B->A independently from B centers), row-softmax NLL,
  no neighbourhood tolerance, bounded hard-example weighting (gamma=2,
  clipped to [0.25, 4], detached, mean-normalised).
* Fine: window-local row-softmax over a 24 px (12x12-cell) stride-2 window
  placed uniformly at random around each GT target cell.
* Sub-pixel: teacher anchors jittered by up to one stride-2 cell per axis;
  wing loss (w=2 px, eps=0.5); a 0.25-weighted term at the predicted anchor
  when the target lies within 3.5 px per axis; correlation head and auxiliary
  raw-descriptor head trained in parallel with equal weight.
