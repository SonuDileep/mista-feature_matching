"""
coarse_loss.py -- COARSE dense-matching loss on the full H/S token grid.

Descriptors cover every grid cell: desc_A_{w}, desc_B_{w} have shape
(B, Q, 1, C), Q = Hf*Wf.

Training contract: independent directional row-softmax. A-center
reprojections supervise A->B, while B-center reprojections independently
supervise B->A. The two quantized maps are not required to be exact inverses.

Each positive is trained with bounded focal-style hard-example weighting:
weights increase as the GT probability decreases, are clipped to [0.25, 4.0],
detached, and mean-normalized. No wrong-top1 bonus is used.

All reductions are chunked; the full Q x Q matrix is never retained.
"""
import torch
import torch.nn.functional as F


# ============================================================================
# BOUNDED HARD-EXAMPLE WEIGHTING (COARSE DENSE MATCHER ONLY)
#
# This is focal-style weighting, but bounded so easy matches are never dropped
# and very hard/noisy matches cannot dominate the batch. Weights are detached
# and renormalized to mean 1, preserving the overall dense-loss scale.
# ============================================================================
HARD_WEIGHT_ENABLED = True
HARD_WEIGHT_GAMMA = 2.0
HARD_WEIGHT_MIN = 0.25
HARD_WEIGHT_MAX = 4.0
HARD_WEIGHT_DETACH = True
HARD_WEIGHT_NORMALIZE_MEAN = True
HARD_WEIGHT_EPS = 1e-8


def _hard_weighted_nll(logp):
    """Bounded focal-style weighting for a vector of positive log-probabilities.

    Confidence is exp(logp) of the row-softmax positive. No wrong-top1 bonus.
    """
    nll = -logp
    if not HARD_WEIGHT_ENABLED:
        return nll.mean()

    source = logp.detach() if HARD_WEIGHT_DETACH else logp
    confidence = torch.exp(source)
    confidence = confidence.clamp(HARD_WEIGHT_EPS, 1.0)
    difficulty = (1.0 - confidence).pow(HARD_WEIGHT_GAMMA)
    weight = HARD_WEIGHT_MIN + (HARD_WEIGHT_MAX - HARD_WEIGHT_MIN) * difficulty
    weight = weight.clamp(HARD_WEIGHT_MIN, HARD_WEIGHT_MAX)

    if HARD_WEIGHT_NORMALIZE_MEAN:
        weight = weight / weight.mean().clamp_min(HARD_WEIGHT_EPS)

    return (weight * nll).mean()


def _chunked_lse(X, Y, tau, chunk):
    """rows logsumexp of (X @ Y^T)/tau, over X-chunks. X (Nx,C), Y (Ny,C) -> (Nx,)."""
    Nx = X.shape[0]
    out = X.new_empty(Nx)
    for s in range(0, Nx, chunk):
        e = min(s + chunk, Nx)
        out[s:e] = torch.logsumexp((X[s:e] @ Y.t()) / tau, dim=1)
    return out


def _chunked_lse_argmax(X, Y, tau, chunk):
    """Same pass as _chunked_lse but ALSO harvests the row argmax from the very
    chunks the LSE already materializes -- diagnostics get argmax for zero extra
    matmuls. Returns (lse (Nx,), arg (Nx,) long). arg is detached (integer)."""
    Nx = X.shape[0]
    lse = X.new_empty(Nx)
    arg = torch.empty(Nx, dtype=torch.long, device=X.device)
    for s in range(0, Nx, chunk):
        e = min(s + chunk, Nx)
        S = (X[s:e] @ Y.t()) / tau
        lse[s:e] = torch.logsumexp(S, dim=1)
        arg[s:e] = S.detach().argmax(dim=1)
    return lse, arg


def dense_match_loss(data_dict_out, strides,
                     tau=0.07, normalize=True, chunk=1024, min_valid=1):
    """Directional coarse supervision:

      A->B uses gt_ab_a_idx_{w} -> gt_ab_b_idx_{w} and a ROW softmax over B.
      B->A uses gt_ba_b_idx_{w} -> gt_ba_a_idx_{w} and a ROW softmax over A.

    The two GT lists are generated independently from each side's own cell
    centers; they are never forced to be exact inverses after grid quantization.
    Positives supervise the EXACT reprojected target cell (no neighbourhood
    tolerance). The final loss is the mean of the available A->B and B->A terms.

    desc_A_{w}, desc_B_{w}: (B, Q, Kp, C), with Q=Hf*Wf and Kp expected 1.
    """
    total = None
    n_terms = 0
    acc = {}

    def _accum(key, n_ab, ab_top1, n_ba, ba_top1, n_cells):
        if key not in acc:
            acc[key] = [0.0, 0.0, 0.0, 0.0, 0.0, 0]
        a = acc[key]
        a[0] += n_ab
        a[1] += ab_top1
        a[2] += n_ba
        a[3] += ba_top1
        a[4] += n_cells
        a[5] += 1

    any_desc = None
    for w in strides:
        dA = data_dict_out[f"desc_A_{w}"]
        dB = data_dict_out[f"desc_B_{w}"]
        any_desc = dA

        gABa = data_dict_out[f"gt_ab_a_idx_{w}"]  # A query cells
        gABb = data_dict_out[f"gt_ab_b_idx_{w}"]  # B targets from A centers
        gBAb = data_dict_out[f"gt_ba_b_idx_{w}"]  # B query cells
        gBAa = data_dict_out[f"gt_ba_a_idx_{w}"]  # A targets from B centers

        Bn = dA.shape[0]
        C = dA.shape[-1]
        dAf = dA.reshape(Bn, -1, C).float()
        dBf = dB.reshape(Bn, -1, C).float()
        Q = dAf.shape[1]

        if normalize:
            dAf = F.normalize(dAf, dim=-1)
            dBf = F.normalize(dBf, dim=-1)

        for b in range(Bn):
            A = dAf[b]
            Bm = dBf[b]

            pair_losses = []
            n_ab = n_ba = 0
            ab_top1 = ba_top1 = 0.0

            # A-center -> independently generated B target.
            ab_a = gABa[b]
            ab_b = gABb[b]
            valid_ab = (ab_a >= 0) & (ab_b >= 0)
            n_ab = int(valid_ab.sum().item())
            if n_ab >= min_valid:
                ab_a = ab_a[valid_ab].long()
                ab_b = ab_b[valid_ab].long()
                row_lse_ab, row_arg_ab = _chunked_lse_argmax(
                    A[ab_a], Bm, tau, chunk)
                s_ab = (A[ab_a] * Bm[ab_b]).sum(-1) / tau
                logp_ab = s_ab - row_lse_ab
                pair_losses.append(_hard_weighted_nll(logp_ab))
                with torch.no_grad():
                    ab_top1 = float((row_arg_ab == ab_b).float().mean())

            # B-center -> independently generated A target.
            ba_b = gBAb[b]
            ba_a = gBAa[b]
            valid_ba = (ba_b >= 0) & (ba_a >= 0)
            n_ba = int(valid_ba.sum().item())
            if n_ba >= min_valid:
                ba_b = ba_b[valid_ba].long()
                ba_a = ba_a[valid_ba].long()
                row_lse_ba, row_arg_ba = _chunked_lse_argmax(
                    Bm[ba_b], A, tau, chunk)
                s_ba = (Bm[ba_b] * A[ba_a]).sum(-1) / tau
                logp_ba = s_ba - row_lse_ba
                pair_losses.append(_hard_weighted_nll(logp_ba))
                with torch.no_grad():
                    ba_top1 = float((row_arg_ba == ba_a).float().mean())

            if not pair_losses:
                continue

            loss_w = torch.stack(pair_losses).mean()
            total = loss_w if total is None else total + loss_w
            n_terms += 1
            _accum(f"DM_{w}", n_ab, ab_top1, n_ba, ba_top1, Q)
    if total is None:
        z = any_desc.sum() * 0.0 if any_desc is not None else torch.zeros((), requires_grad=True)
        return z, {}

    loss = total / max(n_terms, 1)
    diags = {}
    for key, a in acc.items():
        c = max(a[5], 1)
        diags[key] = {
            "n_ab": a[0] / c,
            "ab_top1": a[1] / c,
            "n_ba": a[2] / c,
            "ba_top1": a[3] / c,
            "n_cells": a[4] / c,
        }
    return loss, diags
