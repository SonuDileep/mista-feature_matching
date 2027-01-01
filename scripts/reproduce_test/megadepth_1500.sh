#!/bin/bash
# MegaDepth-1500 pose AUC (LO-RANSAC, 0.5 px, original frame).
# Set DATASET="megadepth" and the dataset paths at the top of test.py first.
cd "$(dirname "$0")/../.."
python test.py
