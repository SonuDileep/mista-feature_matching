"""
dense_gt.py -- COARSE dense-matching ground truth for the H/S token grid.

Option B: reproject every FINAL-frame grid-cell CENTER through the geometry and
keep the MUTUAL-nearest-neighbour cell assignment (a one-to-one partial
permutation). This is the LoFTR-style coarse GT, built at cell centers (exact),
not by binning sampled points.

The covisible-point machinery in MegaDepthMatch already encodes letterbox + aug.
Here we only need, per side, the (scale, pad_left, pad_top, rotation_M) that
process() used, plus the original depth maps / intrinsics / poses. We INVERT the
A-side transform to get each A-cell center back to an original-A pixel, look up
its depth, reproject A->B (original px), then FORWARD-map to a final-B cell. The
same is done B->A. A pair (a,b) is a positive iff fwd[a]=b AND bwd[b]=a.

Returns flat cell indices (cy*Wf+cx) for the matched pairs, padded to gt_max
with -1. Decode of a cell index back to a pixel is the cell center:
    cx = idx %  Wf ;  cy = idx // Wf ;  px = (cx+0.5)*S , (cy+0.5)*S
"""
import numpy as np
import cv2


def _fwd_map(p_orig, sx, sy, left, top, M):
    """original-image px -> final aug-padded px (letterbox then rotation).

    PER-AXIS scale: cv2.resize realizes sx = new_w/w, sy = new_h/h, which are
    NOT the isotropic min(Ht/h, Wt/w) used to pick the box. Using the scalar
    here put a systematic, position-linear 0.3-1.75 px bias into every GT pair
    whose two images have different aspect ratios."""
    p = p_orig.astype(np.float64).copy()
    p[:, 0] = p[:, 0] * sx + left
    p[:, 1] = p[:, 1] * sy + top
    if M is not None:
        ones = np.ones((p.shape[0], 1))
        p = (M @ np.hstack([p, ones]).T).T
    return p


def _inv_map(p_fin, sx, sy, left, top, M):
    """final aug-padded px -> original-image px (invert rotation then letterbox).
    Exact inverse of _fwd_map, per-axis."""
    p = p_fin.astype(np.float64).copy()
    if M is not None:
        Minv = cv2.invertAffineTransform(M)
        ones = np.ones((p.shape[0], 1))
        p = (Minv @ np.hstack([p, ones]).T).T
    p[:, 0] = (p[:, 0] - left) / sx
    p[:, 1] = (p[:, 1] - top) / sy
    return p


def _cell_to_cell(sx_s, sy_s, left_s, top_s, M_s,       # SOURCE side final-frame transform
                  sx_d, sy_d, left_d, top_d, M_d,       # DEST side final-frame transform
                  depth_s, depth_d, K_s, K_d, T_s, T_d,
                  Hf, Wf, S,
                  reproject_fn, min_depth, depth_consistency_thresh):
    """For every SOURCE cell, return its landing DEST cell (-1 where invalid).

    reproject_fn is MegaDepthMatch._reproject_points (kept injectable so this
    file has no import cycle with the datagen).

    Returns (out, out_xy):
        out    (N,)   flat DEST cell index, -1 where invalid.
        out_xy (N,2)  CONTINUOUS DEST landing (x, y) in final-frame px -- the
                      exact dst_fin BEFORE the floor that makes the cell index.
                      NaN where out == -1. This is the sub-pixel GT the cell
                      index quantizes away."""
    hS, wS = depth_s.shape
    # SOURCE cell centers in the SOURCE final frame
    cy, cx = np.meshgrid(np.arange(Hf), np.arange(Wf), indexing="ij")
    fin = np.stack([(cx.ravel() + 0.5) * S, (cy.ravel() + 0.5) * S], axis=1)  # (Hf*Wf,2)
    N = fin.shape[0]
    out = np.full(N, -1, dtype=np.int64)
    out_xy = np.full((N, 2), np.nan, dtype=np.float64)

    # invert SOURCE transform -> original SOURCE px
    orig = _inv_map(fin, sx_s, sy_s, left_s, top_s, M_s)
    ox, oy = orig[:, 0], orig[:, 1]

    # keep only cells whose center lands inside the SOURCE image with valid depth
    ix = np.round(ox).astype(np.int64)
    iy = np.round(oy).astype(np.int64)
    inb = (ix >= 0) & (ix < wS) & (iy >= 0) & (iy < hS)
    if not np.any(inb):
        return out, out_xy
    d = np.zeros(N, dtype=np.float64)
    d[inb] = depth_s[iy[inb], ix[inb]].astype(np.float64)
    good = inb & (d > min_depth)
    if not np.any(good):
        return out, out_xy

    gi = np.where(good)[0]
    p_dx, p_dy, st = reproject_fn(
        ox[gi], oy[gi], d[gi], depth_d, K_s, K_d, T_s, T_d,
        min_depth=min_depth, depth_consistency_thresh=depth_consistency_thresh)
    cov = st == 2                                   # covisible (in-front, in-bounds, depth agrees)
    if not np.any(cov):
        return out, out_xy

    gi = gi[cov]
    dst_orig = np.stack([p_dx[cov], p_dy[cov]], axis=1)
    dst_fin = _fwd_map(dst_orig, sx_d, sy_d, left_d, top_d, M_d)  # original-DEST px -> final-DEST px

    dcx = np.floor(dst_fin[:, 0] / S).astype(np.int64)
    dcy = np.floor(dst_fin[:, 1] / S).astype(np.int64)
    inside = (dcx >= 0) & (dcx < Wf) & (dcy >= 0) & (dcy < Hf)
    gi = gi[inside]
    out[gi] = dcy[inside] * Wf + dcx[inside]
    out_xy[gi] = dst_fin[inside]                    # continuous px, pre-floor
    return out, out_xy


def build_dense_grid_gt(
        sideA, sideB, depth0, depth1, K0, K1, T0, T1,
        Hf, Wf, S, reproject_fn,
        gt_max=4096, min_depth=1e-3, depth_consistency_thresh=0.1, rng=None):
    """
    sideA / sideB : dict(sx=, sy=, left=, top=, M=) -- the per-side final-frame
                    transform process() applied (M is the 2x3 rotation matrix,
                    or None when apply_aug is False).
    Returns a dict (all index arrays (gt_max,) int64, -1 padded):
        MUTUAL (old contract -- pairs that survive BOTH directions):
            gt_a, gt_b, n_mutual
        DIRECTIONAL A->B (every A cell with a valid B landing; NOT intersected):
            gt_ab_a, gt_ab_b, n_ab
        DIRECTIONAL B->A (every B cell with a valid A landing; from B's OWN
        centers/depth -- an A cell here need NOT be the A cell that produced the
        forward pair, which is the whole point):
            gt_ba_a, gt_ba_b, n_ba
    The per-direction depth/cycle validity is already enforced inside
    _cell_to_cell via reproject_fn's status==2, so directional lists are
    geometrically vetted without the mutual round-trip filter.
    """
    if rng is None:
        rng = np.random

    # forward A-cell -> B-cell
    fwd, fwd_xy = _cell_to_cell(
        sideA["sx"], sideA["sy"], sideA["left"], sideA["top"], sideA["M"],
        sideB["sx"], sideB["sy"], sideB["left"], sideB["top"], sideB["M"],
        depth0, depth1, K0, K1, T0, T1, Hf, Wf, S,
        reproject_fn, min_depth, depth_consistency_thresh)
    # backward B-cell -> A-cell
    bwd, bwd_xy = _cell_to_cell(
        sideB["sx"], sideB["sy"], sideB["left"], sideB["top"], sideB["M"],
        sideA["sx"], sideA["sy"], sideA["left"], sideA["top"], sideA["M"],
        depth1, depth0, K1, K0, T1, T0, Hf, Wf, S,
        reproject_fn, min_depth, depth_consistency_thresh)

    def _pack(a_arr, b_arr, xy_arr=None):
        """subsample to gt_max (random, ONE permutation shared by every array)
        + pad to (gt_max,) with -1 (indices) / 0.0 (xy; mask by index >= 0)."""
        n = a_arr.shape[0]
        if n > gt_max:
            sel = rng.permutation(n)[:gt_max]
            a_arr, b_arr = a_arr[sel], b_arr[sel]
            if xy_arr is not None:
                xy_arr = xy_arr[sel]
            n = gt_max
        pa = np.full(gt_max, -1, dtype=np.int64)
        pb = np.full(gt_max, -1, dtype=np.int64)
        pa[:n] = a_arr
        pb[:n] = b_arr
        if xy_arr is None:
            return pa, pb, n
        pxy = np.zeros((gt_max, 2), dtype=np.float32)
        pxy[:n] = xy_arr.astype(np.float32)
        return pa, pb, pxy, n

    # ---- MUTUAL (old): pairs that survive BOTH directions -------------------
    a_cells = np.where(fwd >= 0)[0]                 # A cells with a forward landing
    b_of_a = fwd[a_cells]                           # their B partner
    mutual = bwd[b_of_a] == a_cells                 # B partner maps back to THIS A cell
    gt_a, gt_b, n_mutual = _pack(a_cells[mutual], b_of_a[mutual])

    # ---- DIRECTIONAL A->B: ALL valid A landings (no mutual filter) ----------
    # gt_ab_xy = the CONTINUOUS B-frame landing (x, y) px of each pair -- the
    # sub-pixel truth the flat cell index in gt_ab_b floors away.
    gt_ab_a, gt_ab_b, gt_ab_xy, n_ab = _pack(a_cells, b_of_a, fwd_xy[a_cells])

    # ---- DIRECTIONAL B->A: ALL valid B landings, from B's OWN centers -------
    # gt_ba_xy = the CONTINUOUS A-frame landing of each pair (target side is A).
    b_cells = np.where(bwd >= 0)[0]                 # B cells with a backward landing
    a_of_b = bwd[b_cells]                           # their A partner (need NOT match fwd)
    gt_ba_b, gt_ba_a, gt_ba_xy, n_ba = _pack(b_cells, a_of_b, bwd_xy[b_cells])

    return {
        "gt_a": gt_a, "gt_b": gt_b, "n_mutual": n_mutual,
        "gt_ab_a": gt_ab_a, "gt_ab_b": gt_ab_b, "gt_ab_xy": gt_ab_xy, "n_ab": n_ab,
        "gt_ba_a": gt_ba_a, "gt_ba_b": gt_ba_b, "gt_ba_xy": gt_ba_xy, "n_ba": n_ba,
    }


# =====================================================================
# self-test: identity cameras + planar constant depth.  A-cell must map
# to the SAME B-cell, so the mutual GT is the diagonal of the covisible
# (non-padding) region.
# =====================================================================
if __name__ == "__main__":
    def _reproject_points(sx, sy, sd, depth1, K0, K1, T0, T1,
                          min_depth=1e-3, depth_consistency_thresh=0.1):
        # minimal stand-in copy of MegaDepthMatch._reproject_points
        h1, w1 = depth1.shape
        N = len(sx); ones = np.ones_like(sx)
        K0i = np.linalg.inv(K0)
        rays = K0i @ np.stack([sx, sy, ones], 0)
        Pc0 = rays * sd[None, :]
        Pw = np.linalg.inv(T0) @ np.vstack([Pc0, ones[None, :]])
        Pc1 = T1 @ Pw
        z1 = Pc1[2]
        zsafe = np.where(np.abs(z1) > 1e-12, z1, 1e-12)
        ph = K1 @ Pc1[:3]
        px, py = ph[0] / zsafe, ph[1] / zsafe
        inb = (px >= 0) & (px < w1) & (py >= 0) & (py < h1) & (z1 > min_depth)
        st = np.ones(N, dtype=np.int32)
        idx = np.where(inb)[0]
        if len(idx):
            ix = np.clip(np.round(px[idx]).astype(int), 0, w1 - 1)
            iy = np.clip(np.round(py[idx]).astype(int), 0, h1 - 1)
            d1 = depth1[iy, ix].astype(np.float64)
            agree = np.abs(d1 - z1[idx]) / np.maximum(z1[idx], 1e-12) <= depth_consistency_thresh
            s = np.ones(len(idx), np.int32); s[(d1 >= min_depth) & agree] = 2
            s[d1 < min_depth] = 0
            st[idx] = s
        return px, py, st

    H = W = 256; S = 8; Hf, Wf = H // S, W // S
    f = 250.0
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], float)
    T = np.eye(4)
    depth = np.full((H, W), 5.0, np.float32)
    # no letterbox padding (square image already), no rotation
    sideA = dict(sx=1.0, sy=1.0, left=0, top=0, M=None)
    sideB = dict(sx=1.0, sy=1.0, left=0, top=0, M=None)

    gt = build_dense_grid_gt(
        sideA, sideB, depth, depth, K, K, T, T, Hf, Wf, S, _reproject_points,
        gt_max=4096)
    n = gt["n_mutual"]; a = gt["gt_a"][:n]; b = gt["gt_b"][:n]
    print(f"identity case: {n} mutual pairs (grid has {Hf*Wf} cells)")
    print(f"all on diagonal (a==b)? {bool(np.all(a == b))}")
    print(f"one-to-one on A? {len(np.unique(a)) == n}   one-to-one on B? {len(np.unique(b)) == n}")
    assert np.all(a == b), "identity cameras must give the diagonal"
    assert len(np.unique(a)) == n and len(np.unique(b)) == n, "must be one-to-one"
    assert n >= int(0.9 * Hf * Wf), f"expected near-full coverage, got {n}"

    # directional lists: under identity, A->B and B->A are BOTH the diagonal.
    nab = gt["n_ab"]; ab_a = gt["gt_ab_a"][:nab]; ab_b = gt["gt_ab_b"][:nab]
    nba = gt["n_ba"]; ba_a = gt["gt_ba_a"][:nba]; ba_b = gt["gt_ba_b"][:nba]
    print(f"directional A->B: {nab} pairs, diagonal? {bool(np.all(ab_a == ab_b))}")
    print(f"directional B->A: {nba} pairs, diagonal? {bool(np.all(ba_a == ba_b))}")
    assert np.all(ab_a == ab_b), "identity: A->B directional must be diagonal"
    assert np.all(ba_a == ba_b), "identity: B->A directional must be diagonal"
    # directional keeps >= mutual (no intersection can only add or tie).
    assert nab >= n and nba >= n, "directional must retain at least the mutual pairs"
    print("PASS: identity reprojection yields a one-to-one diagonal GT.")

    # ---- CONTINUOUS XY: identity cameras -> landing == source cell center --
    ab_xy = gt["gt_ab_xy"][:nab]
    exp_x = (ab_a[:nab] % Wf + 0.5) * S
    exp_y = (ab_a[:nab] // Wf + 0.5) * S
    exy = max(np.abs(ab_xy[:, 0] - exp_x).max(), np.abs(ab_xy[:, 1] - exp_y).max())
    print(f"continuous xy vs cell center (identity): max err {exy:.2e} px")
    assert exy < 1e-6, "identity: continuous landing must equal the source center"
    # xy must floor to EXACTLY the cell index stored next to it (both dirs)
    for _xy, _cell, _n in ((gt["gt_ab_xy"], gt["gt_ab_b"], nab),
                           (gt["gt_ba_xy"], gt["gt_ba_a"], nba)):
        fx = np.floor(_xy[:_n, 0] / S).astype(np.int64)
        fy = np.floor(_xy[:_n, 1] / S).astype(np.int64)
        assert np.all(fy * Wf + fx == _cell[:_n]), \
            "continuous xy must floor to the stored target cell"
    print("PASS: gt_ab_xy / gt_ba_xy are exact and consistent with the cell GT.")

    # ---- SUB-PIXEL: translate camera B so every landing shifts a known
    # FRACTIONAL amount (f*tx/z = 250*0.066/5 = 3.3 px). Cell indices floor
    # this away; xy must recover it exactly.
    T1s = np.eye(4); T1s[0, 3] = 0.066             # world->cam1: px shift = f*t/z = +3.3
    gt2 = build_dense_grid_gt(
        sideA, sideB, depth, depth, K, K, T, T1s, Hf, Wf, S, _reproject_points,
        gt_max=4096)
    n2 = gt2["n_ab"]
    a2 = gt2["gt_ab_a"][:n2]; xy2 = gt2["gt_ab_xy"][:n2]
    shift = xy2[:, 0] - (a2 % Wf + 0.5) * S
    print(f"translated-B landing shift: mean {shift.mean():.4f} px (expect 3.3000)")
    assert np.allclose(shift, 3.3, atol=1e-4), "xy must carry the 3.3 px sub-pixel shift"
    assert np.allclose(xy2[:, 1], (a2 // Wf + 0.5) * S, atol=1e-6), "y must be unshifted"
    print("PASS: continuous xy recovers sub-pixel structure the cell index cannot.")

    # ==================================================================
    # LETTERBOX ROUND-TRIP: the case the identity test above CANNOT catch.
    # With ONE image size on both sides, an isotropic-but-wrong scale cancels
    # exactly (fwd_scalar . inv_scalar == identity), so the old scalar bug
    # passed the test above at 1e-13 while biasing every real MegaDepth pair.
    # Here A and B have DIFFERENT, non-clean aspect ratios -- nothing cancels.
    # ==================================================================
    IMG = 832

    def _params(h, w):
        s = min(IMG / h, IMG / w)
        nw, nh = int(round(w * s)), int(round(h * s))
        return nw / float(w), nh / float(h), (IMG - nw) // 2, (IMG - nh) // 2

    print("\nletterbox round-trip (per-axis):")
    worst = 0.0
    for (hA, wA), (hB, wB) in [((1365, 2048), (853, 1280)),
                               ((853, 1280), (1063, 1600)),
                               ((1063, 1600), (2000, 3008)),
                               ((768, 1024), (768, 1024))]:
        sxA, syA, LA, TA = _params(hA, wA)
        sxB, syB, LB, TB = _params(hB, wB)
        q = np.random.rand(5000, 2) * IMG
        rtA = _fwd_map(_inv_map(q, sxA, syA, LA, TA, None), sxA, syA, LA, TA, None)
        rtB = _fwd_map(_inv_map(q, sxB, syB, LB, TB, None), sxB, syB, LB, TB, None)
        e = max(np.abs(rtA - q).max(), np.abs(rtB - q).max())
        worst = max(worst, e)
        # the map must agree with where cv2.resize ACTUALLY puts the content
        nwA, nhA = int(round(wA * sxA)), int(round(hA * syA))
        corner = _fwd_map(np.array([[float(wA), float(hA)]]), sxA, syA, LA, TA, None)[0]
        ce = np.abs(corner - np.array([LA + nwA, TA + nhA], float)).max()
        # what the OLD scalar map would have done, for the record
        s_bad = min(IMG / hA, IMG / wA)
        old = np.abs(_fwd_map(np.array([[float(wA), float(hA)]]), s_bad, s_bad,
                              LA, TA, None)[0] - corner).max()
        print(f"  A{(hA,wA)} B{(hB,wB)}: round-trip {e:.1e} px | corner-vs-cv2 box "
              f"{ce:.1e} px | old scalar map was off {old:.3f} px")
        assert e < 1e-9, f"letterbox round-trip not exact: {e}"
        assert ce < 1e-9, f"map disagrees with the resized content box: {ce}"
    print(f"PASS: per-axis letterbox is exact (worst {worst:.1e} px).")