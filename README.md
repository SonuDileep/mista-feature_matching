# Mista: Fast and Lightweight Semi-Dense Local Feature Matching

**Sonu Dileep**, Colorado State University

WACV 2027 Workshops (CALIPOSE)

<p align="center"><img src="assets/teaser.jpg" width="60%"></p>

## Overview

Mista is a coarse-to-fine semi-dense matcher that performs all self- and cross-attention at 1/64 of the input resolution, in a compact bottleneck where global interaction between the two images costs almost nothing. Global context at high resolution is provided by Fourier token mixing, which gives every feature a global receptive field without pairwise token comparison. An anchored refinement module brings the matches to sub-pixel accuracy.

Mista has 4.9M parameters and runs in 32.0 ms per 832×832 image pair on an RTX 4090. It is trained on MegaDepth only and evaluated zero-shot on ScanNet.

## Results

Relative pose estimation (AUC). Runtime for one 832×832 pair on an RTX 4090, fp32.

| Benchmark | AUC@5° | AUC@10° | AUC@20° |
|---|---|---|---|
| MegaDepth-1500 | 62.4 | 75.9 | 85.4 |
| ScanNet-1500 (zero-shot) | 21.4 | 39.5 | 55.5 |

Homography estimation on HPatches (corner-error AUC).

| @3px | @5px | @10px |
|---|---|---|
| 67.3 | 76.7 | 85.9 |

| Params (M) | Time (ms) |
|---|---|
| 4.9 | 32.0 |

## Installation

```bash
pip install -r requirements.txt
```

## Pretrained weights

Download `mista.pth` from the [Releases page](https://github.com/SonuDileep/mista-feature_matching/releases) and place it at `weights/mista.pth`. The same MegaDepth-trained checkpoint is used for all benchmarks.

## Demo

Set `IMG_A_PATH` and `IMG_B_PATH` at the top of `demo/demo_single_pair.py` to two images of the same scene, then run from the repository root:

```bash
python demo/demo_single_pair.py
```

The matches are drawn to `demo_matches.jpg`.

## Data

* **MegaDepth**: the `MegaDepth_v1` release, the LoFTR training scene-info `.npz` files, and the `megadepth_test_1500` index.
* **ScanNet-1500**: the SuperGlue `scannet_test_pairs_with_gt.txt` and the 1500-pair frame bundle.

Set the dataset locations at the top of `train.py` and `test.py`.

## Evaluation

Set `DATASET` (`"megadepth"` or `"scannet"`) and the dataset paths at the top of `test.py`, then run:

```bash
python test.py
```

Pose is estimated in the original image frame at a 0.5 px inlier threshold, with LO-RANSAC on MegaDepth-1500 and RANSAC on ScanNet-1500. The scripts in `scripts/reproduce_test/` run the same command. This repository includes the evaluation code for the two pose benchmarks.

## Training

Training has three stages (`dense`, `joint`, `fine_only`). Set `TRAIN_STAGE` in `src/config/default.py`, point `RESUME_FROM` in `train.py` at the checkpoint of the previous stage, and run `python train.py` for each stage. The full settings are in [docs/TRAINING.md](docs/TRAINING.md).

## Repository layout

```
train.py / test.py         entry points (all options are set at the top of each file)
src/config/default.py      input size, strides, loss weights, training schedule
src/mista/model.py         the network
src/mista/blocks.py        spectral mixing block and attention
src/mista/matching.py      inference-time matching (coarse, fine, sub-pixel)
src/losses/                coarse and fine training losses
src/datasets/              MegaDepth pair dataset and ground-truth generation
src/optimizers/            AdamW and the learning-rate schedule
src/utils/metrics.py       pose error, AUC, pose solvers
demo/demo_single_pair.py   match one pair and draw the correspondences
```

## Citation

```bibtex
@inproceedings{dileep2027mista,
  title     = {Mista: Fast and Lightweight Semi-Dense Local Feature Matching},
  author    = {Dileep, Sonu},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) Workshops},
  year      = {2027}
}
```
