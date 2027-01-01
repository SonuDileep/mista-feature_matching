"""Match one image pair with Mista and save a visualization.

Usage: edit the paths below, then `python demo/demo_single_pair.py` from the
repository root.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
import torch

from src.config.default import (DENSE_STRIDES, FINE_CONFIG, SUBPIX_PATCH,
                                SUBPIX_R_PX)
from src.mista.model import Mista
from test import predict_matches   # noqa: E402  (reuses the eval chain)

# ----------------------------------------------------------------------
IMG_A_PATH   = "assets/pair_A.jpg"
IMG_B_PATH   = "assets/pair_B.jpg"
WEIGHTS_PATH = "weights/mista.pth"
OUT_PATH     = "demo_matches.jpg"
MAX_DRAW     = 500
# ----------------------------------------------------------------------


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(
            f"{WEIGHTS_PATH} not found. Download mista.pth from the Releases "
            "page of the repository (see weights/README.md).")
    model = Mista(sizeD=True, window_sizes=DENSE_STRIDES,
                  fine_config=FINE_CONFIG,
                  subpix_patch=SUBPIX_PATCH, subpix_r_px=SUBPIX_R_PX)
    sd = torch.load(WEIGHTS_PATH, map_location=device)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()

    rawA, rawB = cv2.imread(IMG_A_PATH), cv2.imread(IMG_B_PATH)
    if rawA is None or rawB is None:
        raise FileNotFoundError(
            f"Could not read {IMG_A_PATH if rawA is None else IMG_B_PATH}. "
            "Set IMG_A_PATH and IMG_B_PATH at the top of this file to two "
            "images of the same scene.")
    imgA = cv2.cvtColor(rawA, cv2.COLOR_BGR2RGB)
    imgB = cv2.cvtColor(rawB, cv2.COLOR_BGR2RGB)
    ptsA, ptsB = predict_matches(model, imgA, imgB, device)
    print(f"{len(ptsA)} matches")

    hA, wA = imgA.shape[:2]
    hB, wB = imgB.shape[:2]
    canvas = np.zeros((max(hA, hB), wA + wB, 3), np.uint8)
    canvas[:hA, :wA] = imgA
    canvas[:hB, wA:wA + wB] = imgB
    idx = np.random.permutation(len(ptsA))[:MAX_DRAW]
    for a, b in zip(ptsA[idx], ptsB[idx]):
        pa = (int(round(a[0])), int(round(a[1])))
        pb = (int(round(b[0])) + wA, int(round(b[1])))
        cv2.line(canvas, pa, pb, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.imwrite(OUT_PATH, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    print(f"saved {OUT_PATH}")


if __name__ == "__main__":
    main()
