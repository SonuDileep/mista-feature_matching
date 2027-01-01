"""Inference-time matching for Mista.

Coarse full-grid single-softmax matching, tolerant mutual filtering, fine
window selection at stride 2, and the anchored sub-pixel readout. These are
the primitives the evaluation harness (test.py) composes; `Mista._infer_matches`
runs the same chain end-to-end from a forward pass (used for timing and the
demo).
"""
import os as _os

import torch

from .model import Mista


# ======================================================================
# IN-MODEL INFERENCE / TIMING MATCHING PATH
# Adapted for stride-2 fine descriptors and the 4-channel 2-D CNN head.
# ======================================================================
# defaults mirror the eval config at the time of the transplant; override
# per-call via forward(..., inference=True) after editing here if the eval
# knobs change. Hardcoded at top per project convention.
MATCH_PROFILE = False        # hardcoded: print per-stage ms each inference call
INFERENCE_MATCH_CFG = dict(
    FINE_MODE=_os.environ.get("MISTA_FINE_MODE", "select"),  # select|joint|refine|off
    DS_TAU=0.07, MUTUAL_TOL=1,
    CONF_THR=0.2, CONF_MODE="match_score",
    FINE_TAU=0.07, FINE_WIN_PX=0,
    SUBPIX_MODE=_os.environ.get("MISTA_SUBPIX_MODE", "head"),
    # Independent heads: choose which full offset predictor is used at inference.
    SUBPIX_PREDICTOR="corr",  # corr|desc; change after training to compare AUC
    FINE_SCORE_THR=0.0,
    FINE_CYCLE=True, FINE_CYCLE_TOL_PX=2.0, FINE_SYMMETRIC=True,
    SELECT_SCORE=_os.environ.get("MISTA_SELECT_SCORE", "row_prob"), SELECT_CONF_THR=0.0,
    JOINT_MUTUAL=False, JOINT_CONF_THR=0.0, JOINT_SUBPIX_BOTH=False,
    PAD_EPS=2.0 / 255.0,
)


def _tol_mass_conf_m(descA, descB, a_idx, b_idx, Hf, Wf, tol, tau):
    """Tolerant-neighborhood confidence. Single batched pass, no chunking."""
    import torch.nn.functional as _F
    A = _F.normalize(descA.float(), dim=-1)
    Bd = _F.normalize(descB.float(), dim=-1)
    dev = A.device
    a_t = torch.as_tensor(a_idx, device=dev, dtype=torch.long)
    b_t = torch.as_tensor(b_idx, device=dev, dtype=torch.long)
    offs = torch.arange(-tol, tol + 1, device=dev)
    dy, dx = torch.meshgrid(offs, offs, indexing="ij")
    dy = dy.reshape(-1); dx = dx.reshape(-1)
    Srow = (A[a_t] @ Bd.T) / tau
    by = (b_t // Wf)[:, None] + dy[None, :]
    bx = (b_t %  Wf)[:, None] + dx[None, :]
    ok = (by >= 0) & (by < Hf) & (bx >= 0) & (bx < Wf)
    nb = (by.clamp(0, Hf - 1) * Wf + bx.clamp(0, Wf - 1))
    g = torch.gather(Srow, 1, nb).masked_fill(~ok, float("-inf"))
    m_ab = (torch.logsumexp(g, 1) - torch.logsumexp(Srow, 1)).exp()
    Scol = (Bd[b_t] @ A.T) / tau
    ay = (a_t // Wf)[:, None] + dy[None, :]
    ax = (a_t %  Wf)[:, None] + dx[None, :]
    ok2 = (ay >= 0) & (ay < Hf) & (ax >= 0) & (ax < Wf)
    na = (ay.clamp(0, Hf - 1) * Wf + ax.clamp(0, Wf - 1))
    g2 = torch.gather(Scol, 1, na).masked_fill(~ok2, float("-inf"))
    m_ba = (torch.logsumexp(g2, 1) - torch.logsumexp(Scol, 1)).exp()
    return torch.minimum(m_ab, m_ba)


def _mista_infer_matches(self, data_dict_input, out, cfg=None):
    """Full matching chain on the forward's outputs. Returns (ptsA, ptsB)
    in CANVAS px (float64 numpy). 1:1 transplant of the eval chain."""
    import numpy as np
    import time as _time
    _PROF = MATCH_PROFILE
    _tl = {}
    def _mark(name, dev_):
        if not _PROF:
            return
        if dev_ is not None and dev_.type == "cuda":
            torch.cuda.synchronize()
        _tl[name] = _time.perf_counter()
    from ..config.default import (IMG_SIZE, MATCH_STRIDE, FINE_CONFIG,
                                      SUBPIX_PATCH)
    c = dict(INFERENCE_MATCH_CFG)
    if cfg:
        c.update(cfg)
    s = int(MATCH_STRIDE)
    Hf = Wf = IMG_SIZE // s
    C = out[f"desc_A_{s}"].shape[-1]
    descA = out[f"desc_A_{s}"][0].reshape(-1, C)
    descB = out[f"desc_B_{s}"][0].reshape(-1, C)
    fr = data_dict_input["inputData1"][0]
    # BOTH frames' pad-validity in ONE batched reduction (was two)
    v2 = (fr.reshape(2, 3, Hf, s, Wf, s).amax(dim=(1, 3, 5))
          > c["PAD_EPS"]).reshape(2, -1)
    vA, vB = v2[0], v2[1]
    _mark("t0", descA.device)
    if _PROF:
        print("  [coarse] SINGLE softmax" if COARSE_SINGLE_SOFTMAX
              else "  [coarse] DUAL softmax", flush=True)
    _coarse_fn = (dense_full_grid_match_single if COARSE_SINGLE_SOFTMAX
                  else dense_full_grid_match)
    mAB_t, mBA_t, sAB_t, _ = _coarse_fn(
        descA, descB, tau=c["DS_TAU"], normalize=True,
        Hf=Hf, Wf=Wf, tol=c["MUTUAL_TOL"], valid_A=vA, valid_B=vB)
    _mark("t_coarse", descA.device)

    # ---- coarse survivor selection (mutual + conf) -- FULL TORCH,
    # same logic as the eval's numpy version, zero mid-pipeline D2H ----
    dev = descA.device                     # model-output device = ground truth
    mAB_t = mAB_t.to(dev); mBA_t = mBA_t.to(dev); sAB_t = sAB_t.to(dev)
    a_all = torch.arange(mAB_t.shape[0], device=dev)
    b_all = mAB_t
    valid = b_all >= 0
    ra = torch.full_like(b_all, -1)
    ra[valid] = mBA_t[b_all[valid]]
    cyc = valid & (ra >= 0)
    cyc &= (((ra // Wf - a_all // Wf).abs() <= c["MUTUAL_TOL"]) &
            ((ra %  Wf - a_all %  Wf).abs() <= c["MUTUAL_TOL"]))
    if c["CONF_THR"] is not None:
        if c["CONF_MODE"] == "tol_mass":
            idx = torch.nonzero(cyc, as_tuple=False).squeeze(1)
            if len(idx):
                conf = _tol_mass_conf_m(descA, descB, idx, b_all[idx],
                                        Hf, Wf, c["MUTUAL_TOL"], c["DS_TAU"])
                cyc[idx] = (conf >= c["CONF_THR"]).to(cyc.device)
        else:
            cyc &= torch.isfinite(sAB_t) & (sAB_t >= c["CONF_THR"])
    a_s = a_all[cyc]; b_s = b_all[cyc]         # tensors, ON DEVICE
    _mark("t_gate", descA.device)

    fs = int(FINE_CONFIG[0]["stride"]) if FINE_CONFIG else None
    fine_ok = (c["FINE_MODE"] != "off" and fs is not None and
               f"desc_A_{fs}" in out and int(a_s.numel()) > 0)

    if fine_ok and c["FINE_MODE"] == "refine":
        # this path keeps its original numpy internals (not the active
        # mode); single bridge here, no mid-loop transfers added
        a_s = a_s.cpu().numpy(); b_s = b_s.cpu().numpy()
        fc = FINE_CONFIG[0]
        Cf = out[f"desc_A_{fs}"].shape[-1]
        dAf = out[f"desc_A_{fs}"][0].reshape(-1, Cf)
        dBf = out[f"desc_B_{fs}"][0].reshape(-1, Cf)
        Wff = IMG_SIZE // fs
        wc = int((c["FINE_WIN_PX"] or fc["win_px"]) // fs)
        ratio = MATCH_STRIDE // fs
        _head = getattr(self, "fine_subpix_head", None)
        _desc_head = getattr(self, "fine_subpix_desc_head", None)
        if c["SUBPIX_MODE"] == "head":
            if _head is None:
                raise RuntimeError("SUBPIX_MODE='head' but no "
                                   "fine_subpix_head on the model.")

        def _c2f(cells):
            fx = (cells %  Wf) * ratio + ratio // 2
            fy = (cells // Wf) * ratio + ratio // 2
            return (fy * Wff + fx).astype(np.int64)

        def _centers(cells):
            return np.stack([(cells % Wff) + 0.5,
                             (cells // Wff) + 0.5], 1).astype(np.float64) * fs

        def _fine_pass(descQ, descT, q_cells, anc_cells):
            dev = descQ.device
            q_t = torch.as_tensor(q_cells, device=dev)
            a_t = torch.as_tensor(anc_cells, device=dev)
            kw = dict(tau=c["FINE_TAU"], normalize=True, tol=int(fc["tol"]))
            if c["SUBPIX_MODE"] == "none":
                best, sc = fine_refine_matches(
                    descQ, descT, q_t, a_t, Wff, Wff, wc, **kw)
                ptsT = _centers(best.cpu().numpy())
            else:
                best, sc, xy = fine_refine_matches(
                    descQ, descT, q_t, a_t, Wff, Wff, wc,
                    subpixel=c["SUBPIX_MODE"], head=_head,
                    desc_head=_desc_head, predictor=c["SUBPIX_PREDICTOR"], stride=fs,
                    patch=int(SUBPIX_PATCH), **kw)
                ptsT = xy.cpu().numpy().astype(np.float64)
            ptsQ = _centers(q_cells)
            score = sc.cpu().numpy()
            if c["FINE_CYCLE"]:
                bwd, _ = fine_refine_matches(
                    descT, descQ, best, q_t, Wff, Wff, wc, **kw)
                bnp = bwd.cpu().numpy()
                dx = np.abs((bnp % Wff) - (q_cells % Wff)) * fs
                dy = np.abs((bnp // Wff) - (q_cells // Wff)) * fs
                keep = np.maximum(dx, dy) <= float(c["FINE_CYCLE_TOL_PX"])
            else:
                keep = np.ones(len(q_cells), bool)
            return ptsQ, ptsT, score, keep

        qA = _c2f(a_s); ancB = _c2f(b_s)
        A1, B1, s1, k1 = _fine_pass(dAf, dBf, qA, ancB)
        A1, B1, s1 = A1[k1], B1[k1], s1[k1]
        if c["FINE_SYMMETRIC"]:
            qB = _c2f(b_s); ancA = _c2f(a_s)
            B2, A2, s2, k2 = _fine_pass(dBf, dAf, qB, ancA)
            A2, B2, s2 = A2[k2], B2[k2], s2[k2]
            ptsA_c = np.concatenate([A1, A2], 0)
            ptsB_c = np.concatenate([B1, B2], 0)
            s_fwd = np.concatenate([s1, s2]); s_bwd = s_fwd
        else:
            ptsA_c, ptsB_c = A1, B1
            s_fwd = s_bwd = s1
        if c["FINE_SCORE_THR"] and len(ptsA_c):
            keep = np.minimum(s_fwd, s_bwd) >= float(c["FINE_SCORE_THR"])
            ptsA_c, ptsB_c = ptsA_c[keep], ptsB_c[keep]
        return ptsA_c, ptsB_c

    if fine_ok and c["FINE_MODE"] == "select":
        fc = FINE_CONFIG[0]
        Cf = out[f"desc_A_{fs}"].shape[-1]
        dAf = out[f"desc_A_{fs}"][0].reshape(-1, Cf)
        dBf = out[f"desc_B_{fs}"][0].reshape(-1, Cf)
        Wff = IMG_SIZE // fs
        wc = int((c["FINE_WIN_PX"] or fc["win_px"]) // fs)
        ratio = MATCH_STRIDE // fs
        _head = getattr(self, "fine_subpix_head", None)
        _desc_head = getattr(self, "fine_subpix_desc_head", None)
        if c["SUBPIX_MODE"] == "head" and _head is None:
            raise RuntimeError("SUBPIX_MODE='head' but no fine_subpix_head on the model.")
        selA, selB, sconf, keep_t, xyA_t, xyB_t = fine_row_select_window_match(
            dAf, dBf,
            a_s.to(dAf.device), b_s.to(dAf.device),
            Wf, Wff, Wff, ratio, wc,
            tau=c["FINE_TAU"], normalize=True,
            score_mode=c["SELECT_SCORE"], conf_thr=c["SELECT_CONF_THR"],
            subpixel=c["SUBPIX_MODE"], head=_head, desc_head=_desc_head,
            predictor=c["SUBPIX_PREDICTOR"], stride=fs,
            patch=int(SUBPIX_PATCH))
        _mark("t_select", descA.device)
        ptsA_t = xyA_t[keep_t]
        ptsB_t = xyB_t[keep_t]
        _res = (ptsA_t.cpu().numpy().astype(np.float64),
                ptsB_t.cpu().numpy().astype(np.float64))
        _mark("t_out", descA.device)
        if _PROF:
            print("  [stage ms] coarse=%.2f gate=%.2f select=%.2f out(D2H)=%.2f"
                  % ((_tl["t_coarse"]-_tl["t0"])*1e3,
                     (_tl["t_gate"]-_tl["t_coarse"])*1e3,
                     (_tl["t_select"]-_tl["t_gate"])*1e3,
                     (_tl["t_out"]-_tl["t_select"])*1e3), flush=True)
        return _res

    if fine_ok and c["FINE_MODE"] == "joint":
        fc = FINE_CONFIG[0]
        Cf = out[f"desc_A_{fs}"].shape[-1]
        dAf = out[f"desc_A_{fs}"][0].reshape(-1, Cf)
        dBf = out[f"desc_B_{fs}"][0].reshape(-1, Cf)
        Wff = IMG_SIZE // fs
        wc = int((c["FINE_WIN_PX"] or fc["win_px"]) // fs)
        ratio = MATCH_STRIDE // fs
        _head = getattr(self, "fine_subpix_head", None)
        _desc_head = getattr(self, "fine_subpix_desc_head", None)
        if c["SUBPIX_MODE"] == "head":
            if _head is None:
                raise RuntimeError("SUBPIX_MODE='head' but no "
                                   "fine_subpix_head on the model.")
        selA, selB, jconf, jmut, xyA_t, xyB_t = fine_joint_window_match(
            dAf, dBf,
            a_s.to(dAf.device), b_s.to(dAf.device),
            Wf, Wff, Wff, ratio, wc,
            tau=c["FINE_TAU"], normalize=True,
            subpixel=c["SUBPIX_MODE"], head=_head, desc_head=_desc_head,
            predictor=c["SUBPIX_PREDICTOR"], stride=fs,
            patch=int(SUBPIX_PATCH), subpix_both=c["JOINT_SUBPIX_BOTH"])
        keep_t = torch.ones(selA.shape[0], dtype=torch.bool,
                            device=selA.device)
        if c["JOINT_MUTUAL"]:
            keep_t &= jmut
        if c["JOINT_CONF_THR"]:
            keep_t &= jconf >= float(c["JOINT_CONF_THR"])
        # apply keep ON GPU, then a SINGLE D2H of the final coordinates
        _mark("t_joint", descA.device)
        ptsA_t = xyA_t[keep_t]
        ptsB_t = xyB_t[keep_t]
        _res = (ptsA_t.cpu().numpy().astype(np.float64),
                ptsB_t.cpu().numpy().astype(np.float64))
        _mark("t_out", descA.device)
        if _PROF:
            print("  [stage ms] coarse=%.2f gate=%.2f joint=%.2f out(D2H)=%.2f"
                  % ((_tl["t_coarse"]-_tl["t0"])*1e3,
                     (_tl["t_gate"]-_tl["t_coarse"])*1e3,
                     (_tl["t_joint"]-_tl["t_gate"])*1e3,
                     (_tl["t_out"]-_tl["t_joint"])*1e3), flush=True)
        return _res

    # coarse fallback: stride-s cell centers, canvas px (one final D2H)
    ptsA_t = torch.stack([(a_s %  Wf + 0.5) * s,
                          (a_s // Wf + 0.5) * s], 1)
    ptsB_t = torch.stack([(b_s %  Wf + 0.5) * s,
                          (b_s // Wf + 0.5) * s], 1)
    return (ptsA_t.cpu().numpy().astype(np.float64),
            ptsB_t.cpu().numpy().astype(np.float64))


Mista._infer_matches = _mista_infer_matches


# ======================================================================
# INLINED MATCHING PRIMITIVES -- verbatim from the loss modules
# (inference paths only), so the model imports NOTHING
# from the loss modules. The ONLY change vs the originals: the two output
# allocations in dense_full_grid_match now carry device=A.device (the
# upstream CPU-allocation bug that caused the cuda/cpu mismatch). All other
# lines are byte-identical to the source functions.
# ======================================================================
import torch.nn.functional as _MF


def neighbors(t, Hf, Wf, tol):
    ty = (t // Wf).long(); tx = (t % Wf).long()
    offs = torch.arange(-tol, tol + 1, device=t.device)
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    oy = oy.reshape(-1); ox = ox.reshape(-1)
    ny = ty[:, None] + oy[None, :]
    nx = tx[:, None] + ox[None, :]
    valid = (ny >= 0) & (ny < Hf) & (nx >= 0) & (nx < Wf)
    nb = ny.clamp(0, Hf - 1) * Wf + nx.clamp(0, Wf - 1)
    return nb, valid


def dense_full_grid_match(descA, descB, tau=0.07, normalize=True,
                             Hf=None, Wf=None, tol=0,
                             valid_A=None, valid_B=None):
    A = descA.float(); Bm = descB.float()
    if normalize:
        A = _MF.normalize(A, dim=-1); Bm = _MF.normalize(Bm, dim=-1)
    dev = A.device
    if tol > 0 and (Hf is None or Wf is None):
        raise ValueError("dense_full_grid_match: tol>0 requires Hf and Wf.")
    NEG = float("-inf")
    vA = valid_A.to(torch.bool).reshape(-1) if valid_A is not None else None
    vB = valid_B.to(torch.bool).reshape(-1) if valid_B is not None else None

    def _lse_masked(X, Y, vY):
        S = (X @ Y.t()) / tau
        if vY is not None:
            S = S.masked_fill(~vY[None, :], NEG)
        return torch.logsumexp(S, dim=1)

    rowLSE = _lse_masked(A, Bm, vB)
    colLSE = _lse_masked(Bm, A, vA)
    if vA is not None:
        rowLSE = rowLSE.masked_fill(~vA, 0.0)
    if vB is not None:
        colLSE = colLSE.masked_fill(~vB, 0.0)

    def _match_dir(X, Y, lseX, lseY, vX, vY):
        S = (X @ Y.t()) / tau
        if vY is not None:
            S = S.masked_fill(~vY[None, :], NEG)
        logP = 2 * S - lseX[:, None] - lseY[None, :]
        j = logP.argmax(dim=1)
        if tol > 0:
            nb, nvalid = neighbors(j, Hf, Wf, tol)
            if vY is not None:
                nvalid = nvalid & vY[nb]
            lp = torch.gather(logP, 1, nb).masked_fill(~nvalid, NEG)
            score = torch.logsumexp(lp, dim=1).exp()
        else:
            score = logP.gather(1, j[:, None]).squeeze(1).exp()
        midx = j
        if vX is not None:
            midx = midx.clone(); score = score.clone()
            midx[~vX] = -1; score[~vX] = 0.0
        return midx, score

    match_AB, score_AB = _match_dir(A, Bm, rowLSE, colLSE, vA, vB)
    match_BA, score_BA = _match_dir(Bm, A, colLSE, rowLSE, vB, vA)
    return match_AB, match_BA, score_AB, score_BA


def subpix_patch_bundle(q, Tmap, jy, jx, Hf, Wf, patch,
                           normalize=False, corr_tau=0.07,
                           Tmap_raw=None):
    """Build correlation input plus the raw target descriptors for regression.

    q/Tmap are the descriptors used by the cosine branch (normally normalized).
    Tmap_raw, when provided, is gathered with the same fixed-raster patch indices
    and is returned untouched as (N,P*P,C) for the independent descriptor-offset head.
    """
    g = jy.shape[0]; r = patch // 2
    cy = jy.clamp(r, Hf - 1 - r); cx = jx.clamp(r, Wf - 1 - r)
    offs = torch.arange(-r, r + 1, device=q.device)
    py = (cy[:, None, None] + offs[None, :, None]).expand(g, patch, patch)
    px = (cx[:, None, None] + offs[None, None, :]).expand(g, patch, patch)
    win = (py * Wf + px).reshape(g, patch * patch)
    tpatch = Tmap[win]
    if normalize:
        tpatch = _MF.normalize(tpatch, dim=-1)
    sim = torch.einsum("gc,gpc->gp", q, tpatch)
    prob = _MF.softmax(sim / float(corr_tau), dim=1)
    dy = (py.reshape(g, -1) - jy[:, None]).float() / max(r, 1)
    dx = (px.reshape(g, -1) - jx[:, None]).float() / max(r, 1)
    corr = torch.stack([
        sim.reshape(g, patch, patch),
        prob.reshape(g, patch, patch),
        dy.reshape(g, patch, patch),
        dx.reshape(g, patch, patch),
    ], dim=1)
    raw_patch = Tmap_raw[win] if Tmap_raw is not None else None
    return corr, raw_patch


def subpix_patch_input(q, Tmap, jy, jx, Hf, Wf, patch,
                          normalize=False, corr_tau=0.07):
    """Backward-compatible correlation-only wrapper."""
    corr, _ = subpix_patch_bundle(
        q, Tmap, jy, jx, Hf, Wf, patch,
        normalize=normalize, corr_tau=corr_tau, Tmap_raw=None)
    return corr


def choose_subpix_offset(corr_off, desc_off, head, desc_head=None,
                              predictor="corr"):
    """Choose one of the two independent full-offset regressors."""
    predictor = str(predictor).lower()
    if predictor == "corr":
        r_px = float(getattr(head, "r_px", 4.0))
        return corr_off.clamp(-r_px, r_px)
    if predictor == "desc":
        if desc_off is None:
            raise ValueError(
                "SUBPIX_PREDICTOR='desc' requires fine_subpix_desc_head.")
        r_px = float(getattr(desc_head, "r_px", 4.0))
        return desc_off.clamp(-r_px, r_px)
    raise ValueError(
        f"Unknown SUBPIX_PREDICTOR={predictor!r}; expected 'corr' or 'desc'.")


def fine_refine_matches(descQ, descT, q_idx, anchor_idx, Hf, Wf, wc,
                           tau=0.07, normalize=True, tol=1,
                           subpixel=None, head=None, desc_head=None,
                           predictor="corr", stride=1, patch=5):
    Araw = descQ.float(); Traw = descT.float()
    A = Araw; T = Traw
    if normalize:
        A = _MF.normalize(A, dim=-1); T = _MF.normalize(T, dim=-1)
    N = q_idx.shape[0]
    r = wc // 2
    anc = anchor_idx.long()
    ay = (anc // Wf).clamp(r, Hf - 1 - (wc - 1 - r))
    ax = (anc % Wf).clamp(r, Wf - 1 - (wc - 1 - r))
    y0 = ay - r; x0 = ax - r
    offs = torch.arange(wc, device=descQ.device)
    wy = y0[:, None, None] + offs[None, :, None]
    wx = x0[:, None, None] + offs[None, None, :]
    win = (wy * Wf + wx).reshape(N, wc * wc)
    q = A[q_idx.long()]
    S = torch.einsum("gc,gpc->gp", q, T[win]) / tau
    logp = S - torch.logsumexp(S, dim=1, keepdim=True)
    j = logp.argmax(dim=1)
    if tol > 0:
        ny = win // Wf; nx = win % Wf
        jy = torch.gather(ny, 1, j[:, None]); jx = torch.gather(nx, 1, j[:, None])
        nb = ((ny - jy).abs() <= tol) & ((nx - jx).abs() <= tol)
        score = torch.logsumexp(
            logp.masked_fill(~nb, float("-inf")), dim=1).exp()
    else:
        score = logp.gather(1, j[:, None]).squeeze(1).exp()
    best = torch.gather(win, 1, j[:, None]).squeeze(1)
    if subpixel:
        xy = torch.zeros(N, 2, device=descQ.device)
        gjy = best // Wf; gjx = best % Wf
        cx = (gjx.float() + 0.5) * stride; cy = (gjy.float() + 0.5) * stride
        if subpixel == "parabola":
            ly = j // wc; lx = j % wc
            Sg = S.reshape(N, wc, wc)
            idx = torch.arange(N, device=S.device)

            def _axis(lc, gets):
                interior = (lc > 0) & (lc < wc - 1)
                lcc = lc.clamp(1, wc - 2)
                sl = gets(lcc - 1); sc = gets(lcc); sr = gets(lcc + 1)
                den = sl - 2.0 * sc + sr
                off = torch.where(den.abs() > 1e-9, 0.5 * (sl - sr) / den,
                                  torch.zeros_like(den))
                return torch.where(interior, off.clamp(-0.5, 0.5),
                                   torch.zeros_like(off))
            offy = _axis(ly, lambda yy: Sg[idx, yy, lx.clamp(0, wc - 1)])
            offx = _axis(lx, lambda xx: Sg[idx, ly.clamp(0, wc - 1), xx])
            xy[:, 0] = cx + offx * stride
            xy[:, 1] = cy + offy * stride
        elif subpixel == "head":
            if head is None:
                raise ValueError("fine_refine_matches: subpixel='head' "
                                 "needs the trained head module.")
            with torch.no_grad():
                inp, braw = subpix_patch_bundle(
                    q, T, gjy, gjx, Hf, Wf, patch,
                    corr_tau=tau, Tmap_raw=Traw)
                corr_off = head(inp)
                desc_off = None
                if desc_head is not None:
                    desc_off = desc_head(Araw[q_idx.long()], braw)
                off = choose_subpix_offset(
                    corr_off, desc_off, head, desc_head, predictor)
            xy[:, 0] = cx + off[:, 0]; xy[:, 1] = cy + off[:, 1]
        else:
            raise ValueError(f"fine_refine_matches: unknown subpixel mode "
                             f"{subpixel!r} (None | 'parabola' | 'head').")
        return best, score, xy
    return best, score


def fine_row_select_window_match(descA, descB, a_cells, b_cells,
                                    Wf_c, Hf, Wf, ratio, wc,
                                    tau=0.07, normalize=True,
                                    score_mode="row_prob", conf_thr=0.0,
                                    subpixel=None, head=None, desc_head=None,
                                    predictor="corr", stride=1, patch=5):
    """Select one H/2 query cell inside each coarse A cell, without dual-softmax.

    For every coarse match:
      1) gather the ratio x ratio fine cells under the A coarse cell (4x4 at H/2),
      2) for EACH A fine cell, run the same B-window row-softmax used by training,
      3) keep that row's B argmax,
      4) select the A row with the strongest row score,
      5) optionally run the trained target-side subpixel head on the selected pair.

    score_mode="row_prob" chooses the largest max row-softmax probability and is
    the training-aligned default. score_mode="cosine" chooses the largest raw
    normalized cosine maximum. There is deliberately NO column normalizer,
    NO joint dual-softmax, and NO local mutual rejection.
    """
    Araw = descA.float()
    Traw = descB.float()
    A = Araw
    T = Traw
    if normalize:
        A = _MF.normalize(A, dim=-1)
        T = _MF.normalize(T, dim=-1)

    dev = A.device
    a_t = torch.as_tensor(a_cells, device=dev).long()
    b_t = torch.as_tensor(b_cells, device=dev).long()
    g = int(a_t.shape[0])
    nA = int(ratio * ratio)
    r = int(wc // 2)

    offsA = torch.arange(ratio, device=dev)
    offsB = torch.arange(wc, device=dev)

    # All 4x4 stride-2 cells spatially contained by each stride-8 A cell.
    ax0 = (a_t % Wf_c) * ratio
    ay0 = (a_t // Wf_c) * ratio
    wyA = ay0[:, None, None] + offsA[None, :, None]
    wxA = ax0[:, None, None] + offsA[None, None, :]
    winA = (wyA * Wf + wxA).reshape(g, nA)

    # The same 12x12 B candidate window used by the fine training objective.
    bx = (b_t % Wf_c) * ratio + ratio // 2
    by = (b_t // Wf_c) * ratio + ratio // 2
    ayB = by.clamp(r, Hf - 1 - (wc - 1 - r))
    axB = bx.clamp(r, Wf - 1 - (wc - 1 - r))
    y0 = ayB - r
    x0 = axB - r
    wyB = y0[:, None, None] + offsB[None, :, None]
    wxB = x0[:, None, None] + offsB[None, None, :]
    winB = (wyB * Wf + wxB).reshape(g, wc * wc)

    qA = A[winA]  # (g, 16, C)
    tB = T[winB]  # (g, 144, C)
    S = torch.einsum("gac,gpc->gap", qA, tB) / float(tau)

    # Per-A-row B argmax. This is the SAME directional candidate competition
    # as fine_match_loss: one fixed A query, row-softmax over the B window.
    row_lse = torch.logsumexp(S, dim=2)
    row_best_logit, row_best_j = S.max(dim=2)
    if score_mode == "row_prob":
        row_score = (row_best_logit - row_lse).exp()
    elif score_mode == "cosine":
        # tau is a positive constant, so the logit ranking equals cosine ranking.
        row_score = row_best_logit
    else:
        raise ValueError("fine_row_select: score_mode must be 'row_prob' or 'cosine'")

    i_s = row_score.argmax(dim=1)
    gidx = torch.arange(g, device=dev)
    j_s = row_best_j[gidx, i_s]
    conf = row_score[gidx, i_s]
    keep = conf >= float(conf_thr) if conf_thr else torch.ones_like(conf, dtype=torch.bool)

    sa = winA[gidx, i_s]
    sb = winB[gidx, j_s]
    cAx = ((sa % Wf).float() + 0.5) * stride
    cAy = ((sa // Wf).float() + 0.5) * stride
    cBx = ((sb % Wf).float() + 0.5) * stride
    cBy = ((sb // Wf).float() + 0.5) * stride

    xyA = torch.stack([cAx, cAy], dim=1)
    xyB = torch.stack([cBx, cBy], dim=1)

    if subpixel == "head":
        if head is None:
            raise ValueError("fine_row_select: subpixel='head' needs the trained head")
        # Crucially, the head now sees the SELECTED A row and its selected B
        # argmax, matching the training head's fixed-query/target-patch contract.
        with torch.no_grad():
            q_sel = qA[gidx, i_s]
            inpB, braw = subpix_patch_bundle(
                q_sel, T, sb // Wf, sb % Wf, Hf, Wf, patch,
                normalize=False, corr_tau=tau, Tmap_raw=Traw)
            corr_off = head(inpB)
            desc_off = None
            if desc_head is not None:
                desc_off = desc_head(Araw[sa], braw)
            offB = choose_subpix_offset(
                corr_off, desc_off, head, desc_head, predictor)
        xyB = xyB + offB
    elif subpixel not in (None, "none"):
        raise ValueError("fine_row_select supports subpixel None | 'none' | 'head'")

    return sa, sb, conf, keep, xyA, xyB


def fine_joint_window_match(descA, descB, a_cells, b_cells, Wf_c, Hf, Wf,
                               ratio, wc, tau=0.07, normalize=True,
                               subpixel=None, head=None, desc_head=None,
                               predictor="corr", stride=1, patch=5,
                               subpix_both=False):
    # ADAPTIVE normalization (bit-identical either way; per-row L2 norm
    # commutes with row gathers): per map, normalize the FULL map when the
    # gathered-row count would exceed the map's cell count (many survivors),
    # else normalize only the gathered rows (few survivors). The old code
    # always normalized both full maps; the naive post-gather version does
    # MORE work than that whenever g*(nA+wc^2+patch^2) > H*W.
    import time as _jt
    _JP = MATCH_PROFILE
    def _jmark(tl, name, dev_):
        if not _JP:
            return
        if dev_.type == "cuda":
            torch.cuda.synchronize()
        tl[name] = _jt.perf_counter()
    _jtl = {}
    Araw = descA.float(); Traw = descB.float()
    A = Araw; T = Traw
    dev = descA.device
    a_t = torch.as_tensor(a_cells, device=dev).long()
    b_t = torch.as_tensor(b_cells, device=dev).long()
    N = a_t.shape[0]
    nA = ratio * ratio; r = wc // 2
    _spx = patch * patch if subpixel == "head" else 0
    normA_full = normalize and (N * (nA + (_spx if subpix_both else 0))
                                > A.shape[0])
    normT_full = normalize and (N * (wc * wc + _spx) > T.shape[0])
    _jmark(_jtl, "j0", dev)
    if normA_full:
        A = _MF.normalize(A, dim=-1)
    if normT_full:
        T = _MF.normalize(T, dim=-1)
    _jmark(_jtl, "j_norm", dev)
    offsA = torch.arange(ratio, device=dev); offsB = torch.arange(wc, device=dev)
    a = a_t; b = b_t; g = N
    ax0 = (a % Wf_c) * ratio; ay0 = (a // Wf_c) * ratio
    wyA = ay0[:, None, None] + offsA[None, :, None]
    wxA = ax0[:, None, None] + offsA[None, None, :]
    winA = (wyA * Wf + wxA).reshape(g, nA)
    bx = (b % Wf_c) * ratio + ratio // 2
    by = (b // Wf_c) * ratio + ratio // 2
    ayB = by.clamp(r, Hf - 1 - (wc - 1 - r))
    axB = bx.clamp(r, Wf - 1 - (wc - 1 - r))
    y0 = ayB - r; x0 = axB - r
    wyB = y0[:, None, None] + offsB[None, :, None]
    wxB = x0[:, None, None] + offsB[None, None, :]
    winB = (wyB * Wf + wxB).reshape(g, wc * wc)
    qA = A[winA]; tB = T[winB]
    if normalize and not normA_full:
        qA = _MF.normalize(qA, dim=-1)
    if normalize and not normT_full:
        tB = _MF.normalize(tB, dim=-1)
    _jmark(_jtl, "j_gather", dev)
    S = torch.einsum("gac,gpc->gap", qA, tB) / tau
    lseR = torch.logsumexp(S, dim=2)                 # (g, nA)  row LSE
    lseC = torch.logsumexp(S, dim=1)                 # (g, wc^2) col LSE
    # FUSED dual log-prob: logP = 2S - lseR - lseC built with ONE new
    # tensor + two in-place passes (was: logPr, logPc, logPr+logPc = THREE
    # full (g,nA,wc^2) materializations -- pure memory traffic; at g~3k
    # this was the dominant joint cost). CAVEAT (documented, accepted):
    # float add is non-associative, so entries differ ~1 ulp from the old
    # (S-lseR)+(S-lseC); the argmax can flip only between candidates
    # within 1 ulp -- orders of magnitude below RANSAC-seed AUC noise.
    # conf and mutual below are EXACT: computed from S/lseR/lseC at the
    # selected entries with the original op order.
    logP = S.mul(2.0)
    logP.sub_(lseR[:, :, None])
    logP.sub_(lseC[:, None, :])
    flat = logP.reshape(g, -1).argmax(dim=1)
    i_s = flat // S.shape[2]; j_s = flat % S.shape[2]
    gidx = torch.arange(g, device=dev)
    mutual = (S[gidx, i_s].argmax(dim=1) == j_s) & \
             (S[gidx, :, j_s].argmax(dim=1) == i_s)
    _Ssel = S[gidx, i_s, j_s]
    conf = torch.minimum((_Ssel - lseR[gidx, i_s]).exp(),
                         (_Ssel - lseC[gidx, j_s]).exp())
    _jmark(_jtl, "j_corr", dev)
    sa = winA[gidx, i_s]; sb = winB[gidx, j_s]
    selA = sa; selB = sb
    cAx = ((sa % Wf).float() + 0.5) * stride
    cAy = ((sa // Wf).float() + 0.5) * stride
    cBx = ((sb % Wf).float() + 0.5) * stride
    cBy = ((sb // Wf).float() + 0.5) * stride
    xyA = torch.zeros(N, 2, device=dev); xyB = torch.zeros(N, 2, device=dev)
    if subpixel == "head":
        if head is None:
            raise ValueError("fine_joint_window_match: subpixel='head' "
                             "needs the trained head module.")
        with torch.no_grad():
            inpB, braw = subpix_patch_bundle(
                qA[gidx, i_s], T,
                sb // Wf, sb % Wf, Hf, Wf, patch,
                normalize=(normalize and not normT_full),
                corr_tau=tau, Tmap_raw=Traw)
            corr_offB = head(inpB)
            desc_offB = None
            if desc_head is not None:
                desc_offB = desc_head(Araw[sa], braw)
            offB = choose_subpix_offset(
                corr_offB, desc_offB, head, desc_head, predictor)
        xyB[:, 0] = cBx + offB[:, 0]; xyB[:, 1] = cBy + offB[:, 1]
        if subpix_both:
            with torch.no_grad():
                inpA, araw_patch = subpix_patch_bundle(
                    tB[gidx, j_s], A,
                    sa // Wf, sa % Wf, Hf, Wf, patch,
                    normalize=(normalize and not normA_full),
                    corr_tau=tau, Tmap_raw=Araw)
                corr_offA = head(inpA)
                desc_offA = None
                if desc_head is not None:
                    desc_offA = desc_head(Traw[sb], araw_patch)
                offA = choose_subpix_offset(
                    corr_offA, desc_offA, head, desc_head, predictor)
            xyA[:, 0] = cAx + offA[:, 0]; xyA[:, 1] = cAy + offA[:, 1]
        else:
            xyA[:, 0] = cAx; xyA[:, 1] = cAy
    elif subpixel in (None, "none"):
        xyA[:, 0] = cAx; xyA[:, 1] = cAy
        xyB[:, 0] = cBx; xyB[:, 1] = cBy
    else:
        raise ValueError(f"fine_joint_window_match: unsupported subpixel "
                         f"mode {subpixel!r} (None | 'none' | 'head').")
    _jmark(_jtl, "j_subpix", dev)
    if _JP and _jtl:
        print("  [joint ms] g=%d normA_full=%s normT_full=%s | norm=%.2f "
              "gather=%.2f corr=%.2f subpix=%.2f"
              % (int(N), normA_full, normT_full,
                 (_jtl["j_norm"] - _jtl["j0"]) * 1e3,
                 (_jtl["j_gather"] - _jtl["j_norm"]) * 1e3,
                 (_jtl["j_corr"] - _jtl["j_gather"]) * 1e3,
                 (_jtl["j_subpix"] - _jtl["j_corr"]) * 1e3), flush=True)
    return selA, selB, conf, mutual, xyA, xyB


# ======================================================================
# SINGLE-softmax coarse match (vs dual). Row-softmax A->B only:
#   logP = S - rowLSE   (NOT 2S - rowLSE - colLSE)
# argmax + tol-neighbour mass as score. match_BA is a plain reverse
# argmax (one pass, no second softmax) so the caller's mutual check still
# works. ~2 grid passes instead of ~4 -> ~half the coarse time.
# Same return contract as dense_full_grid_match.
# Toggle via COARSE_SINGLE_SOFTMAX below.
# ======================================================================
COARSE_SINGLE_SOFTMAX = True     # True: single softmax | False: dual (original)


def dense_full_grid_match_single(descA, descB, tau=0.07, normalize=True,
                                    Hf=None, Wf=None, tol=0,
                                    valid_A=None, valid_B=None):
    A = descA.float(); Bm = descB.float()
    if normalize:
        A = _MF.normalize(A, dim=-1); Bm = _MF.normalize(Bm, dim=-1)
    dev = A.device
    if tol > 0 and (Hf is None or Wf is None):
        raise ValueError("single_softmax: tol>0 requires Hf and Wf.")
    NEG = float("-inf")
    vA = valid_A.to(torch.bool).reshape(-1) if valid_A is not None else None
    vB = valid_B.to(torch.bool).reshape(-1) if valid_B is not None else None

    # ---- ONE matmul serves BOTH directions ----------------------------
    # S = (A @ B.t)/tau. Forward: row softmax over S. Reverse: the old
    # _argmax_only computed (B @ A.t) from scratch, but that is exactly
    # S.t() -- so match_BA is just a column argmax of the SAME matrix
    # (with invalid-A rows masked out first). Halves the coarse matmul
    # cost and drops one full (nA x nB) materialization.
    # Also: logP is never materialized. argmax(logP,1) == argmax(S,1)
    # (row LSE is a per-row constant), and the tol-mass score subtracts
    # the LSE AFTER the neighbor gather -- identical floats, tiny tensors.
    S = (A @ Bm.t()) / tau                           # (nA, nB), the ONLY matmul
    if vB is not None:
        S = S.masked_fill(~vB[None, :], NEG)         # invalid B cols out (both dirs)

    # forward A->B: argmax + tol-neighbour mass
    lseA = torch.logsumexp(S, dim=1)                 # (nA,) row LSE
    j = S.argmax(dim=1)
    if tol > 0:
        nb, nvalid = neighbors(j, Hf, Wf, tol)
        if vB is not None:
            nvalid = nvalid & vB[nb]
        lp = (torch.gather(S, 1, nb) - lseA[:, None]).masked_fill(~nvalid, NEG)
        score_AB = torch.logsumexp(lp, dim=1).exp()
    else:
        score_AB = (S.gather(1, j[:, None]).squeeze(1) - lseA).exp()
    match_AB = j
    if vA is not None:
        match_AB = match_AB.clone(); score_AB = score_AB.clone()
        match_AB[~vA] = -1; score_AB[~vA] = 0.0

    # reverse B->A: plain argmax down the columns of the SAME S.
    # Mask invalid-A ROWS first (== the old column mask on B@A.t). Safe to
    # do in place now: the forward direction is fully computed above.
    # Columns that were ~vB-masked yield garbage argmax -> overwritten -1,
    # exactly as _argmax_only did via midx[~vX] = -1.
    if vA is not None:
        S.masked_fill_(~vA[:, None], NEG)
    match_BA = S.argmax(dim=0)                       # (nB,)
    if vB is not None:
        match_BA = match_BA.clone()
        match_BA[~vB] = -1
    score_BA = torch.zeros_like(score_AB)            # unused by the caller
    return match_AB, match_BA, score_AB, score_BA