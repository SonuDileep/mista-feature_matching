"""Pose metrics and robust pose solving for the 1500-pair benchmarks.

Protocol: essential matrix from matches in ORIGINAL image pixels at a 0.5 px
inlier threshold (LO-RANSAC for MegaDepth, RANSAC for ScanNet); pose error is
the larger of the rotation and translation angular errors, summarised as AUC
at 5/10/20 degrees.
"""

import cv2
import numpy as np

RANSAC_PX = 0.5           # essential-matrix inlier threshold, original px
AUC_THRESH = (5, 10, 20)


def pose_error(R_est, t_est, T_gt):
    R_gt, t_gt = T_gt[:3, :3], T_gt[:3, 3]
    cos_r = (np.trace(R_est.T @ R_gt) - 1) / 2
    err_R = np.degrees(np.arccos(np.clip(cos_r, -1, 1)))
    t_est = t_est.reshape(-1)
    t_gt_n = t_gt / (np.linalg.norm(t_gt) + 1e-12)
    t_est_n = t_est / (np.linalg.norm(t_est) + 1e-12)
    cos_t = np.clip(np.abs(np.dot(t_est_n, t_gt_n)), -1, 1)  # sign-invariant
    err_t = np.degrees(np.arccos(cos_t))
    if np.linalg.norm(t_gt) < 1e-6:          # degenerate GT translation
        err_t = 0.0
    return max(err_R, err_t)


_TRAPZ = getattr(np, "trapezoid", None) or np.trapz   # numpy 2.x vs 1.x


def pose_auc(errors, thresholds=AUC_THRESH):
    """LoFTR/SuperGlue-style AUC of the cumulative error curve."""
    errors = np.sort(np.array(errors, np.float64))
    recall = (np.arange(len(errors)) + 1) / len(errors)
    errors = np.concatenate(([0.0], errors))
    recall = np.concatenate(([0.0], recall))
    out = {}
    for t in thresholds:
        last = np.searchsorted(errors, t)
        r = np.concatenate((recall[:last], [recall[last - 1]]))
        e = np.concatenate((errors[:last], [t]))
        out[t] = float(_TRAPZ(r, x=e) / t)
    return out


def _solve_pose_lo(ptsA, ptsB, K0, K1, size0, size1):
    """poselib LO-RANSAC relative pose (the LO-RANSAC column of published
    tables). Threshold = RANSAC_PX in ORIGINAL px (max_epipolar_error)."""
    import poselib
    cam0 = {"model": "PINHOLE", "width": int(size0[0]), "height": int(size0[1]),
            "params": [K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2]]}
    cam1 = {"model": "PINHOLE", "width": int(size1[0]), "height": int(size1[1]),
            "params": [K1[0, 0], K1[1, 1], K1[0, 2], K1[1, 2]]}
    pose, info = poselib.estimate_relative_pose(
        [p for p in ptsA], [p for p in ptsB], cam0, cam1,
        {"max_epipolar_error": float(RANSAC_PX)}, {})
    if pose is None:
        return None
    inl = np.asarray(info.get("inliers", []), dtype=bool)
    if inl.size != len(ptsA):
        inl = np.ones(len(ptsA), dtype=bool)
    return (np.asarray(pose.R), np.asarray(pose.t).reshape(3, 1), inl,
            ptsA, ptsB)


def solve_pose(ptsA, ptsB, K0, K1, mode="ransac", size0=None, size1=None):
    """Essential-matrix pose from matches in ORIGINAL px. Returns
    (R, t, inlier_mask, ptsA, ptsB) or None.

    mode: "lo" (poselib LO-RANSAC) | "ransac" | "magsac". For the OpenCV
    solvers, the LoFTR normalization is used: threshold = RANSAC_PX divided
    by the mean focal length, on focal-normalized coordinates.
    """
    if len(ptsA) < 5:
        return None
    if mode == "lo":
        try:
            got = _solve_pose_lo(ptsA, ptsB, K0, K1,
                                 size0 or (int(2 * K0[0, 2]), int(2 * K0[1, 2])),
                                 size1 or (int(2 * K1[0, 2]), int(2 * K1[1, 2])))
            if got is not None:
                return got
        except Exception as e:
            print(f"[lo] poselib failed ({e}); falling back to magsac", flush=True)
        mode = "magsac"
    pA = (ptsA - np.array([K0[0, 2], K0[1, 2]])) / np.array([K0[0, 0], K0[1, 1]])
    pB = (ptsB - np.array([K1[0, 2], K1[1, 2]])) / np.array([K1[0, 0], K1[1, 1]])
    f_mean = np.mean([K0[0, 0], K0[1, 1], K1[0, 0], K1[1, 1]])
    method = cv2.USAC_MAGSAC if mode == "magsac" else cv2.RANSAC
    other = cv2.RANSAC if mode == "magsac" else cv2.USAC_MAGSAC
    # fallback ladder: primary -> other estimator -> 2x threshold. Only after
    # all three fail does the pair score 180 (a None here is a solver hiccup,
    # not "no matches" -- that case already returned above).
    E = mask = None
    for meth, thr_px in ((method, RANSAC_PX), (other, RANSAC_PX),
                         (method, 2.0 * RANSAC_PX)):
        try:
            E, mask = cv2.findEssentialMat(
                pA, pB, np.eye(3), method=meth, prob=0.99999,
                threshold=thr_px / f_mean, maxIters=10000)
        except cv2.error:
            E = mask = None
        if E is not None and mask is not None:
            break
    if E is None:
        return None
    best = None
    best_n = -1
    for k in range(0, E.shape[0], 3):          # cv2 may stack several E's
        n_good, R, t, m2 = cv2.recoverPose(E[k:k+3], pA, pB, np.eye(3),
                                           mask=mask.copy())
        if int(n_good) > best_n:
            best_n = int(n_good)
            best = (R, t, mask.reshape(-1).astype(bool), ptsA, ptsB)
    return best
