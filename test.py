"""MegaDepth-1500 / ScanNet-1500 relative pose evaluation for Mista.

Protocol (matches the paper and the LoFTR / E-LoFTR / JamMa / SURE setup):
  * MegaDepth-1500: original-resolution images and intrinsics; the model's
    832x832 letterbox is inverted before the solve; LO-RANSAC at 0.5 px.
  * ScanNet-1500 (zero-shot): 640x480 frames placed native-scale (pad only,
    centered) on the 832 canvas; RANSAC at 0.5 px. Intrinsics referencing the
    native 1296x968 color frame are auto-rescaled.
  * Pose error = max(angular rotation error, angular translation error),
    summarised as AUC at 5/10/20 degrees.

RANSAC and the pose error are computed in the ORIGINAL image frame at a
0.5 px inlier threshold -- the table-comparable protocol.

All matching knobs (temperatures, mutual tolerance, confidence gate, fine
mode, sub-pixel mode) come from `src.mista.matching.INFERENCE_MATCH_CFG`,
the same configuration the runtime benchmark measures, so the accuracy and
timing numbers cannot silently diverge.

All values are hardcoded below by design; edit and run `python test.py`.
"""

import os
import re

import cv2
import numpy as np
import torch

from src.config.default import (IMG_SIZE, MATCH_STRIDE, DENSE_STRIDES,
                                FINE_CONFIG, SUBPIX_PATCH, SUBPIX_R_PX)
from src.datasets.megadepth import MegaDepthMatch
from src.mista import matching as M
from src.mista.model import Mista
from src.utils.metrics import pose_error, pose_auc, solve_pose

# ----------------------------------------------------------------------
# Run configuration (edit here)
# ----------------------------------------------------------------------
DATASET      = "megadepth"    # "megadepth" | "scannet"
WEIGHTS_PATH = "weights/mista.pth"
LIMIT_N      = None           # int -> evaluate only the first N pairs
PRINT_EVERY  = 50             # running-AUC print frequency (pairs)

# --- MegaDepth-1500 (LoFTR index: {bucket}.npz + megadepth_test_1500.txt) ---
MEGADEPTH_ROOT = "/path/to/MegaDepth_v1"
MEGADEPTH_IDX  = "/path/to/megadepth_test_1500_index"
MEGADEPTH_LIST = "megadepth_test_1500.txt"

# --- ScanNet-1500 (SuperGlue pairs txt + frame bundle) ---
SCANNET_PAIRS  = "/path/to/scannet/scannet_test_pairs_with_gt.txt"
SCANNET_ROOT   = "/path/to/scannet/scannet_test_1500"

# LO-RANSAC for MegaDepth, plain RANSAC for ScanNet (published protocol).
RANSAC_MODES = ["lo"] if DATASET == "megadepth" else ["ransac"]

EVAL_W, EVAL_H = 640, 480     # published ScanNet eval resolution

# ---- matching knobs: single source of truth = the model's inference config ----
_CFG      = M.INFERENCE_MATCH_CFG
FINE_MODE = _CFG["FINE_MODE"]
DS_TAU    = _CFG["DS_TAU"]
MUTUAL_TOL = _CFG["MUTUAL_TOL"]
CONF_THR  = _CFG["CONF_THR"]
CONF_MODE = _CFG["CONF_MODE"]
FINE_TAU  = _CFG["FINE_TAU"]
FINE_WIN_PX = _CFG["FINE_WIN_PX"]
SUBPIX_MODE = _CFG["SUBPIX_MODE"]
SELECT_SCORE = _CFG["SELECT_SCORE"]
SELECT_CONF_THR = _CFG["SELECT_CONF_THR"]
PAD_EPS   = _CFG["PAD_EPS"]

dense_full_grid_match = (M.dense_full_grid_match_single
                         if M.COARSE_SINGLE_SOFTMAX
                         else M.dense_full_grid_match)

# ----------------------------------------------------------------------
# pairs loading
# ----------------------------------------------------------------------
_SCENE_RE = re.compile(r"scene\d{4}_\d{2}")


def _remap_name(name):
    """'scans_test/scene0707_00/frame-000105.color.jpg' (any prefix) -> local
    path pieces (scene, 'sceneXXXX_XX/color/105.jpg'). Scene found by PATTERN,
    not path position -- txt copies differ in prefix."""
    parts = name.split("/")
    scenes = [p for p in parts if _SCENE_RE.fullmatch(p)]
    if len(scenes) != 1:
        raise RuntimeError(f"cannot identify scene component in {name!r}")
    scene = scenes[0]
    fn = parts[-1]
    m = re.match(r"frame-(\d+)\.color\.(jpg|png)", fn)
    fid = int(m.group(1)) if m else int(fn.split(".")[0])
    return scene, os.path.join(scene, "color", f"{fid}.jpg")


def load_pairs_scannet(pairs_txt, bundle_root):
    pairs = []
    with open(pairs_txt) as f:
        for ln, line in enumerate(f):
            tok = line.split()
            if len(tok) < 38:
                continue
            _, pA = _remap_name(tok[0])
            _, pB = _remap_name(tok[1])
            K0 = np.array(tok[4:13], np.float64).reshape(3, 3)
            K1 = np.array(tok[13:22], np.float64).reshape(3, 3)
            T = np.array(tok[22:38], np.float64).reshape(4, 4)
            fa = os.path.join(bundle_root, pA)
            fb = os.path.join(bundle_root, pB)
            if not (os.path.exists(fa) and os.path.exists(fb)):
                raise FileNotFoundError(
                    f"pairs line {ln}: {fa if not os.path.exists(fa) else fb} "
                    f"missing in bundle -- eval requires every listed frame")
            pairs.append((fa, fb, K0, K1, T))
    if len(pairs) != 1500:
        print(f"[pairs] WARNING: {len(pairs)} pairs parsed (expected 1500)")
    return pairs


def load_pairs_megadepth(idx_dir, list_name, megadepth_root):
    """MegaDepth-1500: LoFTR's self-contained index. Each {bucket}.npz carries
    image_paths / intrinsics / poses (world-to-cam) / pair_infos; the txt lists
    the buckets. GT relative pose T_0to1 = T1 @ inv(T0). Pairs are returned in
    (bucket, pair_infos) order -- the published, deterministic sequence.
    Images are used at ORIGINAL resolution with their ORIGINAL K (the model's
    letterbox is inverted before the solve), so no K rescaling is needed."""
    list_file = os.path.join(idx_dir, list_name)
    with open(list_file) as f:
        buckets = sorted(ln.strip() for ln in f if ln.strip())
    pairs = []
    for bucket in buckets:
        npz = os.path.join(idx_dir, f"{bucket}.npz")
        d = np.load(npz, allow_pickle=True)
        ipaths = d["image_paths"]; intr = d["intrinsics"]; poses = d["poses"]
        for info in d["pair_infos"]:
            (i0, i1) = info[0]
            fa = MegaDepthMatch._resolve_image_path(str(ipaths[i0]), megadepth_root)
            fb = MegaDepthMatch._resolve_image_path(str(ipaths[i1]), megadepth_root)
            if fa is None or fb is None:
                raise FileNotFoundError(
                    f"{bucket}: cannot resolve {ipaths[i0]} / {ipaths[i1]} "
                    f"under {megadepth_root}")
            K0 = np.asarray(intr[i0], np.float64).reshape(3, 3)
            K1 = np.asarray(intr[i1], np.float64).reshape(3, 3)
            T0 = np.asarray(poses[i0], np.float64).reshape(4, 4)
            T1 = np.asarray(poses[i1], np.float64).reshape(4, 4)
            pairs.append((fa, fb, K0, K1, T1 @ np.linalg.inv(T0)))
    if len(pairs) != 1500:
        print(f"[pairs] WARNING: MegaDepth parsed {len(pairs)} pairs (expected 1500)")
    return pairs


def _scale_K_to(K, w_img, h_img):
    """The ScanNet txt K may reference the native 1296x968 color frame. Detect
    from cx and rescale to the loaded resolution."""
    cx = K[0, 2]
    ref_w = 1296.0 if cx > w_img else float(w_img)
    ref_h = 968.0 if cx > w_img else float(h_img)
    if ref_w == w_img:
        return K
    K = K.copy()
    K[0, :] *= w_img / ref_w
    K[1, :] *= h_img / ref_h
    return K


# ----------------------------------------------------------------------
# model-side: batch build + match + inverse pad map
# ----------------------------------------------------------------------
def _place_pad(img, canvas, allow_upscale=None):
    """EXACTLY the datagen's _letterbox_image semantics when allow_upscale is
    True (MegaDepth: small images are UPSCALED to fill, INTER_LINEAR; large
    images downscaled, INTER_AREA). ScanNet pads native without upscale ->
    allow_upscale False there. Returns (canvas_img, (sx, sy), left, top) with
    EXACT per-axis realized scales: orig_x = (canvas_x - left) / sx."""
    if allow_upscale is None:
        allow_upscale = (DATASET == "megadepth")
    h0, w0 = img.shape[:2]
    scale = min(canvas / float(h0), canvas / float(w0))
    if not allow_upscale:
        scale = min(1.0, scale)
    if scale != 1.0:
        nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        img = cv2.resize(img, (nw, nh), interpolation=interp)
    h, w = img.shape[:2]
    sx = w / float(w0); sy = h / float(h0)
    top = (canvas - h) // 2; left = (canvas - w) // 2
    out = np.zeros((canvas, canvas, 3), img.dtype)
    out[top:top+h, left:left+w] = img
    return out, (sx, sy), left, top


def build_batch(imgA, imgB, device):
    """Two RGB frames -> the model's input dict."""
    A, (sxA, syA), leftA, topA = _place_pad(imgA, IMG_SIZE)
    B, (sxB, syB), leftB, topB = _place_pad(imgB, IMG_SIZE)
    fr = np.stack([np.transpose(A, (2, 0, 1)), np.transpose(B, (2, 0, 1))], 0)
    fr = torch.from_numpy(fr.astype(np.float32) / 255.0)[None]      # (1,2,3,H,W)
    d = {"inputData1": fr.to(device)}
    for s in (int(_s) for _s in DENSE_STRIDES):
        Q = (IMG_SIZE // s) ** 2
        cells = torch.arange(Q, dtype=torch.long)[None]
        ones = torch.ones(1, Q, 1)
        d[f"center_A_query_{s}"] = cells.to(device)
        d[f"center_B_query_{s}"] = cells.clone().to(device)
        d[f"coord_A_query_{s}"] = torch.full((1, Q, 1, 2), 0.5).to(device)
        d[f"coord_B_query_{s}"] = torch.full((1, Q, 1, 2), 0.5).to(device)
        for k in ("labels_AB", "labels_BA", "labels_0"):
            d[f"{k}_{s}"] = ones.clone().to(device)
    return d, (sxA, syA, leftA, topA), (sxB, syB, leftB, topB)


def predict_matches(model, imgA, imgB, device):
    """-> (ptsA, ptsB) in ORIGINAL image px. Chain (all on GPU):
    full-grid coarse softmax -> tolerant mutual -> conf gate -> fine
    row-softmax selection (FINE_MODE="select") -> anchored sub-pixel head."""
    batch, (sxA, syA, lA, tA), (sxB, syB, lB, tB) = \
        build_batch(imgA, imgB, device)
    wA_o, hA_o = imgA.shape[1], imgA.shape[0]
    wB_o, hB_o = imgB.shape[1], imgB.shape[0]
    with torch.no_grad():
        out = model(batch)
    s = int(MATCH_STRIDE)
    Hf = Wf = IMG_SIZE // s
    C = out[f"desc_A_{s}"].shape[-1]
    descA = out[f"desc_A_{s}"][0].reshape(-1, C)          # stays on device
    descB = out[f"desc_B_{s}"][0].reshape(-1, C)
    fr = batch["inputData1"][0]
    vA = (fr[0].reshape(3, Hf, s, Wf, s).amax(dim=(0, 2, 4)) > PAD_EPS).reshape(-1)
    vB = (fr[1].reshape(3, Hf, s, Wf, s).amax(dim=(0, 2, 4)) > PAD_EPS).reshape(-1)
    mAB_t, mBA_t, sAB_t, _ = dense_full_grid_match(
        descA, descB, tau=DS_TAU, normalize=True,
        Hf=Hf, Wf=Wf, tol=1, valid_A=vA, valid_B=vB)

    # ---- vectorized coarse survivor selection (mutual + conf) ----
    mAB = mAB_t.cpu().numpy(); mBA = mBA_t.cpu().numpy(); sAB = sAB_t.cpu().numpy()
    a_all = np.arange(mAB.shape[0])
    b_all = mAB
    valid = b_all >= 0
    ra = np.full_like(b_all, -1); ra[valid] = mBA[b_all[valid]]
    cyc = valid & (ra >= 0)
    cyc &= (np.abs(ra // Wf - a_all // Wf) <= MUTUAL_TOL) & \
           (np.abs(ra % Wf - a_all % Wf) <= MUTUAL_TOL)
    if CONF_THR is not None:
        if CONF_MODE == "tol_mass":
            idx = np.nonzero(cyc)[0]
            if len(idx):
                conf = M._tol_mass_conf_m(descA, descB, idx, b_all[idx],
                                          Hf, Wf, MUTUAL_TOL, DS_TAU).cpu().numpy()
                cyc[idx] = conf >= CONF_THR
        else:
            cyc &= np.isfinite(sAB) & (sAB >= CONF_THR)
    a_s = a_all[cyc]; b_s = b_all[cyc]                     # coarse survivors

    fs = int(FINE_CONFIG[0]["stride"]) if FINE_CONFIG else None
    fine_ok = (FINE_MODE != "off" and fs is not None and
               f"desc_A_{fs}" in out and len(a_s) > 0)

    if fine_ok and FINE_MODE == "select":
        # All 4x4 stride-2 cells inside the A stride-8 cell each perform the
        # TRAINED row-softmax over the 12x12 B window and get one B argmax;
        # the A row with the strongest row score is chosen; the sub-pixel head
        # regresses only the B endpoint. No column normalizer, no dual-softmax.
        fc = FINE_CONFIG[0]
        Cf = out[f"desc_A_{fs}"].shape[-1]
        dAf = out[f"desc_A_{fs}"][0].reshape(-1, Cf)
        dBf = out[f"desc_B_{fs}"][0].reshape(-1, Cf)
        Wff = IMG_SIZE // fs
        wc = int((FINE_WIN_PX or fc["win_px"]) // fs)
        ratio = MATCH_STRIDE // fs
        _head = getattr(model, "fine_subpix_head", None)
        if SUBPIX_MODE == "head" and _head is None:
            raise RuntimeError("SUBPIX_MODE='head' but the checkpoint has no "
                               "fine_subpix_head")
        selA, selB, sconf, keep_t, xyA_t, xyB_t = M.fine_row_select_window_match(
            dAf, dBf,
            torch.as_tensor(a_s, device=dAf.device),
            torch.as_tensor(b_s, device=dAf.device),
            Wf, Wff, Wff, ratio, wc,
            tau=FINE_TAU, normalize=True,
            score_mode=SELECT_SCORE, conf_thr=SELECT_CONF_THR,
            subpixel=SUBPIX_MODE, head=_head, stride=fs,
            patch=int(SUBPIX_PATCH))
        kn = keep_t.cpu().numpy()
        ptsA_c = xyA_t.cpu().numpy().astype(np.float64)[kn]
        ptsB_c = xyB_t.cpu().numpy().astype(np.float64)[kn]
        pax = (ptsA_c[:, 0] - lA) / sxA; pay = (ptsA_c[:, 1] - tA) / syA
        pbx = (ptsB_c[:, 0] - lB) / sxB; pby = (ptsB_c[:, 1] - tB) / syB
    else:
        # coarse cell centers -> original px
        pax = ((a_s % Wf + 0.5) * s - lA) / sxA
        pay = ((a_s // Wf + 0.5) * s - tA) / syA
        pbx = ((b_s % Wf + 0.5) * s - lB) / sxB
        pby = ((b_s // Wf + 0.5) * s - tB) / syB

    inb = ((pax >= 0) & (pax < wA_o) & (pay >= 0) & (pay < hA_o) &
           (pbx >= 0) & (pbx < wB_o) & (pby >= 0) & (pby < hB_o))
    ptsA = np.stack([pax[inb], pay[inb]], 1).astype(np.float64)
    ptsB = np.stack([pbx[inb], pby[inb]], 1).astype(np.float64)
    return ptsA, ptsB


# ----------------------------------------------------------------------
# evaluation loop
# ----------------------------------------------------------------------
def run_eval(model, device):
    if DATASET == "megadepth":
        pairs = load_pairs_megadepth(MEGADEPTH_IDX, MEGADEPTH_LIST, MEGADEPTH_ROOT)
    else:
        pairs = load_pairs_scannet(SCANNET_PAIRS, SCANNET_ROOT)
    if LIMIT_N:
        pairs = pairs[:LIMIT_N]
    print(f"[pairs] {DATASET}: {len(pairs)} pairs; ransac={RANSAC_MODES} "
          f"(0.5px, original frame) conf={CONF_THR} tol={MUTUAL_TOL} "
          f"fine={FINE_MODE} subpix={SUBPIX_MODE}", flush=True)

    errors = {m: [] for m in RANSAC_MODES}
    n_inliers = {m: [] for m in RANSAC_MODES}
    n_match = []
    k_scaled_note = False
    import time
    t0 = time.time()
    for i, (fa, fb, K0, K1, T) in enumerate(pairs):
        imgA = cv2.cvtColor(cv2.imread(fa), cv2.COLOR_BGR2RGB)
        imgB = cv2.cvtColor(cv2.imread(fb), cv2.COLOR_BGR2RGB)
        K0e, K1e = K0, K1
        if DATASET == "scannet":
            if imgA.shape[:2] != (EVAL_H, EVAL_W):
                imgA = cv2.resize(imgA, (EVAL_W, EVAL_H), interpolation=cv2.INTER_AREA)
            if imgB.shape[:2] != (EVAL_H, EVAL_W):
                imgB = cv2.resize(imgB, (EVAL_W, EVAL_H), interpolation=cv2.INTER_AREA)
            K0e = _scale_K_to(K0, EVAL_W, EVAL_H)
            K1e = _scale_K_to(K1, EVAL_W, EVAL_H)
            if not k_scaled_note and not np.allclose(K0e, K0):
                print("[K] txt intrinsics reference native 1296x968 -> rescaled to 640x480")
                k_scaled_note = True

        pA, pB = predict_matches(model, imgA, imgB, device)
        n_match.append(len(pA))

        skw = dict(size0=(imgA.shape[1], imgA.shape[0]),
                   size1=(imgB.shape[1], imgB.shape[0]))
        for mode in RANSAC_MODES:
            p = solve_pose(pA, pB, K0e, K1e, mode=mode, **skw)
            errors[mode].append(180.0 if p is None else pose_error(p[0], p[1], T))
            n_inliers[mode].append(0 if p is None or p[2] is None
                                   else int(np.count_nonzero(p[2])))

        if (i + 1) % PRINT_EVERY == 0 or (i + 1) == len(pairs):
            auc_s = "  ".join(
                f"{m}:{pose_auc(errors[m])[5]*100:.2f}/"
                f"{pose_auc(errors[m])[10]*100:.2f}/"
                f"{pose_auc(errors[m])[20]*100:.2f}" for m in RANSAC_MODES)
            rate = (i + 1) / max(time.time() - t0, 1e-9)
            eta = (len(pairs) - i - 1) / max(rate, 1e-9)
            print(f"[{i+1}/{len(pairs)}] AUC@5/10/20 {auc_s} "
                  f"m={len(pA)} | {rate:.2f} pair/s ETA {eta/60:.0f}min",
                  flush=True)

    print(f"\n================ {DATASET}-1500 ================")
    for mode in RANSAC_MODES:
        auc = pose_auc(errors[mode])
        inl = np.asarray(n_inliers[mode], dtype=np.float64)
        print(f"---- {mode} ----")
        print(f"AUC@5  = {auc[5]*100:.2f}")
        print(f"AUC@10 = {auc[10]*100:.2f}")
        print(f"AUC@20 = {auc[20]*100:.2f}")
        print(f"failed solves = {sum(1 for e in errors[mode] if e >= 180)}")
        print(f"mean RANSAC inliers/pair = {inl.mean():.2f}")
    print(f"mean matches/pair = {np.mean(n_match):.0f}")


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = Mista(sizeD=True, window_sizes=DENSE_STRIDES, fine_config=FINE_CONFIG,
                  subpix_patch=SUBPIX_PATCH, subpix_r_px=SUBPIX_R_PX)
    sd = torch.load(WEIGHTS_PATH, map_location=device)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    head_missing = [k for k in missing if "fine_subpix_head" in k]
    if SUBPIX_MODE == "head" and head_missing:
        raise RuntimeError(
            "SUBPIX_MODE='head' but the checkpoint carries no head weights "
            f"({len(head_missing)} head keys missing).")
    if unexpected:
        print(f"[ckpt] {len(unexpected)} unexpected keys ignored", flush=True)
    model.to(device).eval()
    run_eval(model, device)


if __name__ == "__main__":
    main()
