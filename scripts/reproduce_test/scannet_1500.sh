#!/bin/bash
# ScanNet-1500 zero-shot pose AUC (RANSAC, 0.5 px, original frame).
# Set DATASET="scannet" and the dataset paths at the top of test.py first.
cd "$(dirname "$0")/../.."
python test.py
