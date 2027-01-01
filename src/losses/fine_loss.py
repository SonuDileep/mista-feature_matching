"""
fine_loss.py -- FINE windowed matching loss for the sub-coarse levels.

The stride-8 base level (coarse_loss.py) stays exactly as trained: a GLOBAL
dual-softmax where every cell competes against the whole opposite grid. Fine
levels (stride 4, then 2 -- FINE_CONFIG in src/config/default.py) are LOCAL: a query
cell competes only against the candidates inside a win_px x win_px pixel
window on the other image. The coarse level answers "where roughly"; the fine
level answers "where exactly, given roughly", so its softmax only ever has to
discriminate within the window the coarse match will hand it at inference.

Per direction (A->B shown; B->A symmetric on the A grid):

    for each GT pair (a, b) on the H/s grid:
        W       = wc x wc window of B cells, wc = win_px // stride,
                  placed UNIFORMLY AT RANDOM such that b is inside W
                  (fresh draw every step), clamped to the grid
        S[p]    = (Â_a . B̂_p) / tau            p in W
        posmass = logsumexp_{p in N_tol(b) ∩ W} S[p]
        loss    = -( posmass - logsumexp_{p in W} S[p] )

i.e. a window-local softmax NLL with the same (2*tol+1)^2 tolerant positive
mass as the coarse loss. Single-direction softmax per term (no column
normalizer): the window is a local candidate set, mutual-NN over it is not
meaningful the way it is over the full grid.

WHY RANDOM PLACEMENT (not centered on the GT): at inference the window is
anchored by the coarse stride-8 match, so the true cell sits OFF-CENTER by the
coarse quantization (+-stride8 px) plus the tolerant coarse error. Centering
the training window on the GT would teach "predict the middle" -- a shortcut
that collapses the moment the anchor is a real coarse prediction. Uniform
placement makes the GT position inside the window uninformative, a strict
superset of the inference distribution.

Batch contract (all stamped by the trainer onto data_dict_out, mirroring the
coarse loss):
    desc_A_{s}, desc_B_{s} : (B, Q, Kp, C)  full fine grid, Q = Hf*Wf, Kp = 1
    gt_ab_a_idx_{s}, gt_ab_b_idx_{s} : (B, gt_max) int64, -1 padded  (A->B)
    gt_ba_a_idx_{s}, gt_ba_b_idx_{s} : (B, gt_max) int64, -1 padded  (B->A)
    grid_hw_{s}            : (Hf, Wf)

fp32 guard: as in coarse_loss.py, descriptors are upcast to fp32 before the
similarity/logsumexp math so bf16 autocast never degrades the reduction.
"""
import math

import torch
import torch.nn.functional as F


def _wing(err_abs, omega, eps):
    """Wing loss (Feng et al.) on |error| in px: log region below omega
    (amplified gradient exactly where sub-pixel errors live), linear above."""
    C = omega - omega * math.log(1.0 + omega / eps)
    return torch.where(err_abs < omega,
                       omega * torch.log(1.0 + err_abs / eps),
                       err_abs - C)


def _subpix_patch_bundle(q, Tmap, jy, jx, Hf, Wf, patch, corr_tau=0.07,
                         Tmap_raw=None):
    """Build correlation channels and optionally gather raw target descriptors.

    q/Tmap are the normalized descriptors used by the original correlation
    head. Tmap_raw is never normalized; when supplied, the exact same patch
    indices return (g,patch*patch,C) for the independent descriptor-offset head.
    """
    g = jy.shape[0]
    r = patch // 2
    cy = jy.clamp(r, Hf - 1 - r)
    cx = jx.clamp(r, Wf - 1 - r)
    offs = torch.arange(-r, r + 1, device=q.device)
    py = (cy[:, None, None] + offs[None, :, None]).expand(g, patch, patch)
    px = (cx[:, None, None] + offs[None, None, :]).expand(g, patch, patch)
    win = (py * Wf + px).reshape(g, patch * patch)
    sim = torch.einsum("gc,gpc->gp", q, Tmap[win])
    prob = F.softmax(sim / float(corr_tau), dim=1)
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


def _subpix_patch_input(q, Tmap, jy, jx, Hf, Wf, patch, corr_tau=0.07):
    """Backward-compatible correlation-only wrapper."""
    corr, _ = _subpix_patch_bundle(
        q, Tmap, jy, jx, Hf, Wf, patch,
        corr_tau=corr_tau, Tmap_raw=None)
    return corr


def _jittered_teacher_anchor(t, Hf, Wf, jitter_cells, rng_like):
    """GT target cells -> random nearby anchor cells.

    The GT is not centered. Independent integer jitter is sampled in both axes
    and the anchor is clipped to the grid. This supplies regression supervision
    for every valid pair from the first step, without exposing the exact GT
    position through a fixed crop center.
    """
    ty = (t // Wf).long()
    tx = (t % Wf).long()
    j = int(jitter_cells)
    if j <= 0:
        return ty, tx
    jy = torch.randint(-j, j + 1, ty.shape, device=rng_like.device)
    jx = torch.randint(-j, j + 1, tx.shape, device=rng_like.device)
    return (ty + jy).clamp(0, Hf - 1), (tx + jx).clamp(0, Wf - 1)


def _window_indices(t, Hf, Wf, wc, rng_like):
    """GT target cells t (G,) flat -> (win (G, wc*wc) flat candidate idx,
    ty, tx (G,) target coords, y0, x0 (G,) window top-left).

    Window top-left drawn UNIFORMLY over every legal placement that keeps t
    inside the window AND the window inside the grid. Requires wc <= Hf and
    wc <= Wf (validated in src/config/default.py)."""
    ty = (t // Wf).long()
    tx = (t %  Wf).long()
    # legal top-left range keeping the target inside: [t-(wc-1), t], clamped
    # to [0, dim-wc]. lo <= hi always (t-(wc-1) <= t and t-(wc-1) <= dim-wc
    # whenever t <= dim-1).
    y_lo = (ty - (wc - 1)).clamp(min=0)
    y_hi = torch.minimum(ty, torch.full_like(ty, Hf - wc))
    x_lo = (tx - (wc - 1)).clamp(min=0)
    x_hi = torch.minimum(tx, torch.full_like(tx, Wf - wc))
    ry = torch.rand(ty.shape, device=rng_like.device)
    rx = torch.rand(tx.shape, device=rng_like.device)
    y0 = y_lo + (ry * (y_hi - y_lo + 1).float()).long()
    x0 = x_lo + (rx * (x_hi - x_lo + 1).float()).long()
    # (rand < 1.0 strictly, so the +1 span never overflows past hi)
    offs = torch.arange(wc, device=t.device)
    wy = y0[:, None, None] + offs[None, :, None]              # (G, wc, 1)
    wx = x0[:, None, None] + offs[None, None, :]              # (G, 1, wc)
    win = (wy * Wf + wx).reshape(t.shape[0], wc * wc)         # (G, P)
    return win, ty, tx, y0, x0


def _window_term(Qdesc, Tmap, Qraw, Traw, ga, gb, Hf, Wf, wc, tol, tau, chunk,
                 stride=1, head=None, desc_head=None, gt_xy=None, spx=None):
    """One directional fine-matching term plus two parallel regressions.

    * ``head`` is the original 4-channel correlation regressor.
    * ``desc_head`` receives one raw query descriptor plus the raw P*P target
      descriptors and independently predicts the complete target offset.

    Both heads use the same anchor and each has its own coordinate loss. Neither
    head consumes or corrects the other head's output; both losses can update the
    shared H/2 descriptor branch through their respective input paths.
    """
    if desc_head is not None and head is None:
        raise ValueError("descriptor sub-pixel head requires the correlation head")

    G = ga.shape[0]
    loss_sum = Qdesc.new_zeros(())
    hit = 0
    conf_sum = 0.0

    corr_loss_sum = Qdesc.new_zeros(()) if head is not None else None
    desc_loss_sum = Qdesc.new_zeros(()) if desc_head is not None else None
    corr_weight = 0.0
    desc_weight = 0.0
    n_teacher = 0
    n_pred = 0

    teacher_corr_err, teacher_desc_err, teacher_anc = [], [], []
    pred_corr_err, pred_desc_err, pred_anc = [], [], []
    desc_offset_abs = []
    query_raw_norm, target_raw_norm = [], []
    corr_alive = None
    desc_alive = None

    for s0 in range(0, G, chunk):
        e = min(s0 + chunk, G)
        a = ga[s0:e]
        b = gb[s0:e]
        win, ty, tx, _, _ = _window_indices(b, Hf, Wf, wc, Qdesc)
        cand = Tmap[win]
        q = Qdesc[a]
        q_raw = Qraw[a]
        S = torch.einsum("gc,gpc->gp", q, cand) / tau

        ny = win // Wf
        nx = win % Wf
        pos = ((ny - ty[:, None]).abs() <= tol) & \
              ((nx - tx[:, None]).abs() <= tol)
        lse_all = torch.logsumexp(S, dim=1)
        lse_pos = torch.logsumexp(S.masked_fill(~pos, float("-inf")), dim=1)
        logP = lse_pos - lse_all
        loss_sum = loss_sum + (-logP).sum()

        with torch.no_grad():
            jj = S.argmax(dim=1)
            pjy = torch.gather(ny, 1, jj[:, None]).squeeze(1)
            pjx = torch.gather(nx, 1, jj[:, None]).squeeze(1)
            ok = ((pjy - ty).abs() <= tol) & ((pjx - tx).abs() <= tol)
            hit += int(ok.sum().item())
            conf_sum += float(logP.exp().sum().item())

        if head is not None:
            txy = gt_xy[s0:e]
            patch = int(spx["patch"])
            corr_tau = float(spx.get("corr_tau", tau))
            jitter_cells = int(spx.get("jitter_cells", 3))
            pred_w = float(spx.get("pred_w", 0.25))
            final_r_px = float(spx.get("r_px", getattr(head, "r_px", 4.0)))

            # Always-on teacher anchor: GT cell plus random integer-cell jitter.
            tjy, tjx = _jittered_teacher_anchor(
                b, Hf, Wf, jitter_cells, Qdesc)
            tinp, tb_raw = _subpix_patch_bundle(
                q, Tmap, tjy, tjx, Hf, Wf, patch,
                corr_tau=corr_tau, Tmap_raw=Traw)
            tcorr_off = head(tinp)
            tanc = torch.stack([(tjx.float() + 0.5) * stride,
                                (tjy.float() + 0.5) * stride], dim=1)
            tcorr_pred = tanc + tcorr_off
            tcorr_err = (tcorr_pred - txy).abs()
            corr_loss_sum = corr_loss_sum + _wing(
                tcorr_err, float(spx["omega"]), float(spx["eps"])).sum()
            corr_weight += float(e - s0)

            tdesc_err = None
            if desc_head is not None:
                # Independent full offset: no corr_off addition and no detach.
                tdesc_off = desc_head(q_raw, tb_raw).clamp(
                    -final_r_px, final_r_px)
                tdesc_pred = tanc + tdesc_off
                tdesc_err = (tdesc_pred - txy).abs()
                desc_loss_sum = desc_loss_sum + _wing(
                    tdesc_err, float(spx["omega"]), float(spx["eps"])).sum()
                desc_weight += float(e - s0)
                desc_alive = tdesc_off.sum() * 0.0 if desc_alive is None \
                    else desc_alive + tdesc_off.sum() * 0.0
                with torch.no_grad():
                    desc_offset_abs.append(tdesc_off.abs().mean(dim=1))
                    query_raw_norm.append(q_raw.norm(dim=1))
                    target_raw_norm.append(tb_raw.norm(dim=2).mean(dim=1))

            n_teacher += int(e - s0)
            with torch.no_grad():
                teacher_corr_err.append(tcorr_err.detach())
                if tdesc_err is not None:
                    teacher_desc_err.append(tdesc_err.detach())
                teacher_anc.append((tanc - txy).abs())

            # Inference-matched auxiliary path using the actual window argmax.
            if pred_w > 0.0:
                pinp, pb_raw = _subpix_patch_bundle(
                    q, Tmap, pjy, pjx, Hf, Wf, patch,
                    corr_tau=corr_tau, Tmap_raw=Traw)
                pcorr_off = head(pinp)
                panc = torch.stack([(pjx.float() + 0.5) * stride,
                                    (pjy.float() + 0.5) * stride], dim=1)
                pcorr_pred = panc + pcorr_off
                gate = (txy - panc).abs().amax(dim=1) <= float(spx["gate_px"])
                if bool(gate.any()):
                    pcorr_err = (pcorr_pred[gate] - txy[gate]).abs()
                    corr_loss_sum = corr_loss_sum + pred_w * _wing(
                        pcorr_err, float(spx["omega"]), float(spx["eps"])).sum()
                    ng = int(gate.sum().item())
                    corr_weight += pred_w * ng
                    n_pred += ng

                    pdesc_err = None
                    if desc_head is not None:
                        pdesc_off = desc_head(q_raw, pb_raw).clamp(
                            -final_r_px, final_r_px)
                        pdesc_pred = panc + pdesc_off
                        pdesc_err = (pdesc_pred[gate] - txy[gate]).abs()
                        desc_loss_sum = desc_loss_sum + pred_w * _wing(
                            pdesc_err, float(spx["omega"]),
                            float(spx["eps"])).sum()
                        desc_weight += pred_w * ng
                        desc_alive = pdesc_off.sum() * 0.0 if desc_alive is None \
                            else desc_alive + pdesc_off.sum() * 0.0

                    with torch.no_grad():
                        pred_corr_err.append(pcorr_err.detach())
                        if pdesc_err is not None:
                            pred_desc_err.append(pdesc_err.detach())
                        pred_anc.append((panc[gate] - txy[gate]).abs())
                corr_alive = pcorr_off.sum() * 0.0 if corr_alive is None \
                    else corr_alive + pcorr_off.sum() * 0.0

            corr_alive = tcorr_off.sum() * 0.0 if corr_alive is None \
                else corr_alive + tcorr_off.sum() * 0.0

    sp = None
    if head is not None:
        if corr_alive is not None:
            corr_loss_sum = corr_loss_sum + corr_alive
        if desc_head is not None and desc_alive is not None:
            desc_loss_sum = desc_loss_sum + desc_alive
        sp = {
            "corr_loss_sum": corr_loss_sum,
            "corr_weight": corr_weight,
            "desc_loss_sum": desc_loss_sum,
            "desc_weight": desc_weight,
            "n_teacher": n_teacher,
            "n_pred": n_pred,
            "teacher_corr_err": (torch.cat(teacher_corr_err)
                                 if teacher_corr_err else None),
            "teacher_desc_err": (torch.cat(teacher_desc_err)
                                 if teacher_desc_err else None),
            "teacher_anc": torch.cat(teacher_anc) if teacher_anc else None,
            "pred_corr_err": torch.cat(pred_corr_err) if pred_corr_err else None,
            "pred_desc_err": torch.cat(pred_desc_err) if pred_desc_err else None,
            "pred_anc": torch.cat(pred_anc) if pred_anc else None,
            "desc_offset_abs": (torch.cat(desc_offset_abs)
                                if desc_offset_abs else None),
            "query_raw_norm": (torch.cat(query_raw_norm)
                               if query_raw_norm else None),
            "target_raw_norm": (torch.cat(target_raw_norm)
                                if target_raw_norm else None),
        }
    return loss_sum / max(G, 1), hit / max(G, 1), conf_sum / max(G, 1), sp

def fine_window_match_loss(data_dict_out, fine_config,
                           tau=0.07, normalize=True, chunk=1024, min_valid=1,
                           subpix_head=None, subpix_desc_head=None,
                           subpix_cfg=None):
    """
    Windowed directional matching loss over every FINE_CONFIG level.

    subpix_head / subpix_desc_head / subpix_cfg: correlation head plus optional
    raw-independent descriptor-offset head on subpix_cfg["stride"] and
    dict(stride, patch, gate_px, jitter_cells, pred_w, corr_tau, omega, eps).
    Requires gt_ab_xy_{stride} / gt_ba_xy_{stride}
    (B, gt_max, 2) continuous coordinates stamped next to the index GT.

    Returns:
        loss    : scalar window NLL, graph-alive even when no level has valid
                  GT this batch (anchored on the descriptors so DDP never sees
                  unused params).
        sp_corr_loss : scalar Wing loss for the original correlation head.
        sp_desc_loss : scalar Wing loss for correlation+descriptor offset.
        diags   : {f"FM_{s}": {n_ab, n_ba, top1_ab, top1_ba, conf_ab, conf_ba,
                               win_cells}} averaged over batch items, plus
                  {"SP_s": teacher/predicted-anchor coordinate diagnostics}.
    """
    total = None
    n_terms = 0
    acc = {}
    any_desc = None
    sp_corr_total = None
    sp_desc_total = None
    sp_corr_weight_total = 0.0
    sp_desc_weight_total = 0.0
    sp_n_teacher = 0
    sp_n_pred = 0
    sp_teacher_corr_errs, sp_teacher_desc_errs, sp_teacher_ancs = [], [], []
    sp_pred_corr_errs, sp_pred_desc_errs, sp_pred_ancs = [], [], []
    sp_desc_offsets, sp_query_norms, sp_target_norms = [], [], []
    sp_stride = int(subpix_cfg.get("stride", min(int(f["stride"]) for f in fine_config))) \
        if subpix_head is not None else None

    def _accum(key, n_ab, t_ab, c_ab, n_ba, t_ba, c_ba, wc):
        if key not in acc:
            acc[key] = [0.0] * 6 + [wc, 0]
        a = acc[key]
        a[0] += n_ab; a[1] += t_ab; a[2] += c_ab
        a[3] += n_ba; a[4] += t_ba; a[5] += c_ba
        a[7] += 1

    def _accum_sp(sp):
        nonlocal sp_corr_total, sp_desc_total
        nonlocal sp_corr_weight_total, sp_desc_weight_total
        nonlocal sp_n_teacher, sp_n_pred
        if sp is None:
            return
        sp_corr_total = (sp["corr_loss_sum"] if sp_corr_total is None
                         else sp_corr_total + sp["corr_loss_sum"])
        sp_corr_weight_total += float(sp["corr_weight"])
        if sp["desc_loss_sum"] is not None:
            sp_desc_total = (sp["desc_loss_sum"] if sp_desc_total is None
                             else sp_desc_total + sp["desc_loss_sum"])
            sp_desc_weight_total += float(sp["desc_weight"])
        sp_n_teacher += int(sp["n_teacher"])
        sp_n_pred += int(sp["n_pred"])
        if sp["teacher_corr_err"] is not None:
            sp_teacher_corr_errs.append(sp["teacher_corr_err"])
            sp_teacher_ancs.append(sp["teacher_anc"])
        if sp["teacher_desc_err"] is not None:
            sp_teacher_desc_errs.append(sp["teacher_desc_err"])
        if sp["pred_corr_err"] is not None:
            sp_pred_corr_errs.append(sp["pred_corr_err"])
            sp_pred_ancs.append(sp["pred_anc"])
        if sp["pred_desc_err"] is not None:
            sp_pred_desc_errs.append(sp["pred_desc_err"])
        if sp["desc_offset_abs"] is not None:
            sp_desc_offsets.append(sp["desc_offset_abs"])
            sp_query_norms.append(sp["query_raw_norm"])
            sp_target_norms.append(sp["target_raw_norm"])

    for fc in fine_config:
        s = int(fc["stride"])
        wc = int(fc["win_px"]) // s
        tol = int(fc["tol"])
        dA = data_dict_out[f"desc_A_{s}"]
        dB = data_dict_out[f"desc_B_{s}"]
        any_desc = dA
        Bn = dA.shape[0]
        C = dA.shape[-1]
        Hf, Wf = data_dict_out[f"grid_hw_{s}"]
        Hf = int(Hf); Wf = int(Wf)
        dAf_raw = dA.reshape(Bn, -1, C).float()
        dBf_raw = dB.reshape(Bn, -1, C).float()
        if Hf * Wf != dAf_raw.shape[1]:
            raise ValueError(
                f"fine_window_match_loss: grid_hw_{s}=({Hf},{Wf}) -> {Hf*Wf} "
                f"cells but desc has Q={dAf_raw.shape[1]}.")
        dAf = dAf_raw
        dBf = dBf_raw
        if normalize:
            dAf = F.normalize(dAf, dim=-1)
            dBf = F.normalize(dBf, dim=-1)

        gABa = data_dict_out[f"gt_ab_a_idx_{s}"]
        gABb = data_dict_out[f"gt_ab_b_idx_{s}"]
        gBAa = data_dict_out[f"gt_ba_a_idx_{s}"]
        gBAb = data_dict_out[f"gt_ba_b_idx_{s}"]

        # Coordinate head rides the configured fine stride; continuous target
        # coordinates come from dense_gt in original final-frame pixels.
        head = subpix_head if (subpix_head is not None and s == sp_stride) else None
        desc_head = (subpix_desc_head
                     if (subpix_desc_head is not None and s == sp_stride)
                     else None)
        if head is not None:
            gABxy = data_dict_out[f"gt_ab_xy_{s}"]
            gBAxy = data_dict_out[f"gt_ba_xy_{s}"]

        for b in range(Bn):
            A = dAf[b]; Bm = dBf[b]
            Araw = dAf_raw[b]; Braw = dBf_raw[b]

            ab_a = gABa[b]; ab_b = gABb[b]
            mab = (ab_a >= 0) & (ab_b >= 0)
            Gab = int(mab.sum().item())
            ba_a = gBAa[b]; ba_b = gBAb[b]
            mba = (ba_a >= 0) & (ba_b >= 0)
            Gba = int(mba.sum().item())
            if Gab < min_valid and Gba < min_valid:
                continue

            loss_w = None
            t_ab = t_ba = float("nan")
            c_ab = c_ba = float("nan")
            if Gab >= min_valid:
                l, t_ab, c_ab, sp = _window_term(
                    A, Bm, Araw, Braw,
                    ab_a[mab].long(), ab_b[mab].long(),
                    Hf, Wf, wc, tol, tau, chunk,
                    stride=s, head=head, desc_head=desc_head, spx=subpix_cfg,
                    gt_xy=gABxy[b][mab].float() if head is not None else None)
                loss_w = l
                _accum_sp(sp)
            if Gba >= min_valid:
                # B->A: queries on the B grid, window on the A grid around ba_a.
                l, t_ba, c_ba, sp = _window_term(
                    Bm, A, Braw, Araw,
                    ba_b[mba].long(), ba_a[mba].long(),
                    Hf, Wf, wc, tol, tau, chunk,
                    stride=s, head=head, desc_head=desc_head, spx=subpix_cfg,
                    gt_xy=gBAxy[b][mba].float() if head is not None else None)
                loss_w = l if loss_w is None else loss_w + l
                _accum_sp(sp)

            total = loss_w if total is None else total + loss_w
            n_terms += 1
            _accum(f"FM_{s}", Gab,
                   0.0 if t_ab != t_ab else t_ab,
                   0.0 if c_ab != c_ab else c_ab,
                   Gba,
                   0.0 if t_ba != t_ba else t_ba,
                   0.0 if c_ba != c_ba else c_ba, wc)

    # ---- two coordinate Wing losses, each normalized by its own active weight.
    # When a batch contains no valid GT, touch both heads with zero-valued dummy
    # forwards so DDP(find_unused_parameters=False) still sees every parameter.
    if subpix_head is not None:
        if sp_corr_total is not None:
            sp_corr_loss = sp_corr_total / max(sp_corr_weight_total, 1.0)
        else:
            _p = int(subpix_cfg["patch"])
            _z = subpix_head(torch.zeros(
                1, 4, _p, _p, device=next(subpix_head.parameters()).device))
            sp_corr_loss = _z.sum() * 0.0
    else:
        sp_corr_loss = 0.0

    if subpix_desc_head is not None:
        if sp_desc_total is not None:
            sp_desc_loss = sp_desc_total / max(sp_desc_weight_total, 1.0)
        else:
            _p = int(subpix_cfg["patch"])
            _dev = next(subpix_desc_head.parameters()).device
            _qdim = int(getattr(subpix_desc_head, "desc_dim", 32))
            _z = subpix_desc_head(
                torch.zeros(1, _qdim, device=_dev),
                torch.zeros(1, _p * _p, _qdim, device=_dev))
            sp_desc_loss = _z.sum() * 0.0
    else:
        sp_desc_loss = 0.0

    if total is None:
        z = any_desc.sum() * 0.0 if any_desc is not None \
            else torch.zeros((), requires_grad=True)
        return z, sp_corr_loss, sp_desc_loss, {}

    loss = total / max(n_terms, 1)
    diags = {}
    for k, a in acc.items():
        c = a[7]
        diags[k] = {"n_ab": a[0] / c, "top1_ab": a[1] / c, "conf_ab": a[2] / c,
                    "n_ba": a[3] / c, "top1_ba": a[4] / c, "conf_ba": a[5] / c,
                    "win_cells": a[6]}
    if subpix_head is not None and sp_teacher_corr_errs:
        with torch.no_grad():
            tce = torch.cat(sp_teacher_corr_errs).mean(dim=1)
            ta = torch.cat(sp_teacher_ancs).mean(dim=1)
            d = {
                "n_teacher": sp_n_teacher,
                "n_pred": sp_n_pred,
                "corr_mae": float(tce.mean().item()),
                "corr_med": float(tce.median().item()),
                "corr_p90": float(torch.quantile(tce, 0.9).item()),
                "corr_sub1": float((tce < 1.0).float().mean().item()),
                "anchor_mae": float(ta.mean().item()),
            }
            if sp_teacher_desc_errs:
                tde = torch.cat(sp_teacher_desc_errs).mean(dim=1)
                d.update({
                    "desc_mae": float(tde.mean().item()),
                    "desc_med": float(tde.median().item()),
                    "desc_p90": float(torch.quantile(tde, 0.9).item()),
                    "desc_sub1": float((tde < 1.0).float().mean().item()),
                })
            if sp_pred_corr_errs:
                pce = torch.cat(sp_pred_corr_errs).mean(dim=1)
                pa = torch.cat(sp_pred_ancs).mean(dim=1)
                d["pred_corr_mae"] = float(pce.mean().item())
                d["pred_anchor_mae"] = float(pa.mean().item())
            if sp_pred_desc_errs:
                pde = torch.cat(sp_pred_desc_errs).mean(dim=1)
                d["pred_desc_mae"] = float(pde.mean().item())
            if sp_desc_offsets:
                d["desc_offset_abs"] = float(
                    torch.cat(sp_desc_offsets).mean().item())
                d["query_raw_norm"] = float(torch.cat(sp_query_norms).mean().item())
                d["target_raw_norm"] = float(torch.cat(sp_target_norms).mean().item())
            diags[f"SP_{sp_stride}"] = d

    return loss, sp_corr_loss, sp_desc_loss, diags
