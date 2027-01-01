#!/bin/bash
# MegaDepth training. Run the three stages in order, setting TRAIN_STAGE in
# src/config/default.py ("dense" -> "joint" -> "fine_only") and RESUME_FROM in
# train.py to the previous stage's checkpoint. See docs/TRAINING.md.
cd "$(dirname "$0")/../.."
python train.py
