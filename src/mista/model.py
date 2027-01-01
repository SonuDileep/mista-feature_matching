from torch import nn
import torch
from einops import rearrange

from .blocks import SimpleAttentionBlock, FourierTransformerClassifierVideo

def _leaf_ops(model: nn.Module):
    for m in model.modules():
        if (not list(m.children())) and not isinstance(m, nn.Identity):
            yield m


class FineSubpixHead(nn.Module):
    """Continuous offset regressor for the stride-2 fine descriptor level.

    Input is a spatial correlation tensor (B,4,P,P): raw cosine similarity,
    local-softmax probability, dy and dx. A small 2-D CNN preserves the shape
    of the correlation peak instead of flattening it immediately.
    """

    def __init__(self, patch=5, r_px=4.0):
        super().__init__()
        self.patch = int(patch)
        self.r_px = float(r_px)
        self.corr_net = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.SiLU(inplace=True))
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * self.patch * self.patch, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 2))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 4:
            raise ValueError(
                f"FineSubpixHead expects (B,4,P,P), got {tuple(x.shape)}")
        x = self.corr_net(x)
        return (torch.sigmoid(self.mlp(x)) - 0.5) * (2.0 * self.r_px)


class FineSubpixDescriptorHead(nn.Module):
    """Independent raw-descriptor CNN offset regressor for stride-2 refinement.

    Inputs:
        q_raw:              (B, C) selected raw query descriptor.
        target_patch_raw:   (B, P*P, C) raw target descriptors in fixed raster
                            order around the selected target anchor.

    The query descriptor is broadcast over the P x P target patch and
    concatenated channel-wise with every target descriptor, producing
    (B, 2C, P, P). No normalization is applied to either raw descriptor input,
    so their original magnitudes remain available. The first two learned
    feature maps use BatchNorm2d; later compact spatial/coordinate layers do not.
    """

    def __init__(self, desc_dim=32, patch=5, r_px=4.0):
        super().__init__()
        self.desc_dim = int(desc_dim)
        self.patch = int(patch)
        self.r_px = float(r_px)
        if self.patch != 5:
            raise ValueError(
                f"FineSubpixDescriptorHead currently requires patch=5, "
                f"got {self.patch}.")

        # 5x5 -> 5x5 -> 5x5 -> 3x3 -> 1x1, with 32 channels throughout.
        self.net = nn.Sequential(
            nn.Conv2d(2 * self.desc_dim, 32, kernel_size=3, stride=1,
                      padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),

            nn.Conv2d(32, 32, kernel_size=3, stride=1,
                      padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),

            nn.Conv2d(32, 32, kernel_size=3, stride=1,
                      padding=0, bias=True),          # 5x5 -> 3x3
            nn.SiLU(inplace=True),

            nn.Conv2d(32, 32, kernel_size=3, stride=1,
                      padding=0, bias=True),          # 3x3 -> 1x1
            nn.SiLU(inplace=True),

            nn.Conv2d(32, 32, kernel_size=1, stride=1,
                      padding=0, bias=True),
            nn.SiLU(inplace=True),

            nn.Conv2d(32, 2, kernel_size=1, stride=1,
                      padding=0, bias=True),
        )

        # Start extremely close to zero offset, but unlike exact-zero weights,
        # permit gradients to reach the complete CNN from the first update.
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, q_raw, target_patch_raw):
        if q_raw.ndim != 2 or q_raw.shape[-1] != self.desc_dim:
            raise ValueError(
                f"FineSubpixDescriptorHead expects q_raw "
                f"(B,{self.desc_dim}), got {tuple(q_raw.shape)}")
        if (target_patch_raw.ndim != 3 or
                target_patch_raw.shape[1] != self.patch * self.patch or
                target_patch_raw.shape[2] != self.desc_dim):
            raise ValueError(
                "FineSubpixDescriptorHead expects target_patch_raw "
                f"(B,{self.patch*self.patch},{self.desc_dim}), got "
                f"{tuple(target_patch_raw.shape)}")

        B = q_raw.shape[0]
        # Fixed raster order from the patch gather: (B, 25, C) -> (B, C, 5, 5).
        target_map = target_patch_raw.transpose(1, 2).reshape(
            B, self.desc_dim, self.patch, self.patch)

        # Broadcast the same selected query descriptor to all 25 target cells.
        query_map = q_raw[:, :, None, None].expand(
            -1, -1, self.patch, self.patch)

        # Deliberately no L2/LayerNorm on the raw descriptors.
        x = torch.cat([query_map, target_map], dim=1)
        offset = self.net(x).flatten(1)
        return torch.tanh(offset) * self.r_px


class Mista(nn.Module):
    """Mista: semi-dense matcher with all self- and cross-attention in a
    1/64-resolution bottleneck, spectral token mixing at 1/8, and a stride-2
    fine branch with an anchored sub-pixel head.
    """

    def __init__(self, sizeD=False, window_sizes=None, fine_config=None, **kwargs):
        super(Mista, self).__init__()
        self.sizeD = sizeD
        if not window_sizes:
            raise ValueError("Mista requires `window_sizes` (the coarse strides, "
                             "DENSE_STRIDES in src/config/default.py).")
        self.window_sizes = [int(w) for w in window_sizes]

        # ---- FINE windowed levels ---------------------------------------------
        # Supported descriptor grids are H/4 and H/2. The stride-2 branch uses
        # the fused H/4 trunk and a lightweight native H/2 RGB stem; it does NOT
        # construct a full-resolution H/1 map. No training-path detach is used.
        self.fine_strides = sorted({int(f["stride"]) for f in (fine_config or [])},
                                   reverse=True)
        _unsupported = [s for s in self.fine_strides if s not in (4, 2)]
        if _unsupported:
            raise ValueError(f"Mista: fine stride(s) {_unsupported} not "
                             "implemented; supported strides are 4 and 2.")
        self._need_f4_trunk = (4 in self.fine_strides) or (2 in self.fine_strides)
        self.fine_detach = False

        # ---- feature encoder: stride-4 -> H//4 feature map at 96-D ----
        self.feature112_ET2 = nn.Sequential(
            nn.Conv2d(3, 64, bias=True, kernel_size=4, stride=4, groups=1, padding=0),
            nn.Conv2d(64, 96, bias=True, kernel_size=1, stride=1, groups=1, padding=0))

        # ---- conv mixer (replaces Fourier blocks), all at stride-4 ----
        self.conv_I_1 = nn.Sequential(
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1, groups=8, bias=True),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True))
        self.conv_I_2 = nn.Sequential(
            nn.Conv2d(96, 96, kernel_size=3, stride=2, padding=1, groups=8, bias=True),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True))
        self.conv_I_3 = nn.Sequential(
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1, groups=8, bias=True),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=1, stride=1, padding=0, bias=False))
        self.attention_block = SimpleAttentionBlock()

        self.conv_D1 = nn.Sequential(
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1, groups=8, bias=True),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True))
        self.conv_D_Mixer1 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, groups=8, bias=True),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True))

        self.conv_D2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, groups=8, bias=True),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True))
        self.conv_D_Mixer2 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, groups=8, bias=True),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True))

        self.conv_D3 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, groups=8, bias=True),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True))
        self.conv_D_Mixer3 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, groups=8, bias=True),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0, bias=False))

        # ---- bottleneck A<->B attention (at H/64, 256-D) ----
        # ONE cross round per stage (was THREE back-to-back). With a shared Q/K/V
        # and no spatial mixing between them, rounds 2-3 re-attended the SAME
        # tokens with the SAME projection from a query built on the same receptive
        # field -- near-duplicate attention maps, depth on paper only. Structure
        # is otherwise unchanged:  cross(1) -> self1(2L) -> cross(2) -> self2(2L).
        #
        # Each stage now owns its OWN q/k/v (was ONE triple shared across all 6
        # rounds). A and B still SHARE the projections WITHIN a stage -- that is
        # the Siamese requirement, not an oversight: qA . kB is only meaningful if
        # both sides land in one common space.
        #
        # NAMING: stage 1 keeps the ORIGINAL module names so an existing
        # checkpoint loads them verbatim; stage 2 is new (warm-start it from
        # stage 1 via warm_start_bottleneck()).
        self.featDown_q = nn.Conv2d(256, 256, 1)      # stage 1 (checkpoint keys)
        self.featDown_k = nn.Conv2d(256, 256, 1)
        self.featDown_v = nn.Conv2d(256, 256, 1)
        self.featDown_q2 = nn.Conv2d(256, 256, 1)     # stage 2 (NEW)
        self.featDown_k2 = nn.Conv2d(256, 256, 1)
        self.featDown_v2 = nn.Conv2d(256, 256, 1)

        # OUTPUT PROJECTION W_o, per stage (NEW). Wv runs BEFORE the head split, so
        # head h attention-weights only its own 32-channel slice of v with its own
        # attention map: the write into the residual is BLOCK-DIAGONAL, and Wv
        # cannot undo that. The FFN does mix the heads, but a sublayer later and on
        # (A + attn) -- the unmixed write is already in the stream by then. W_o is
        # what lets the attention sublayer mix heads and rescale its own write
        # BEFORE the residual add. warm_start_bottleneck() inits these to IDENTITY,
        # so adding them does not change the function at resume.
        self.featDown_o = nn.Conv2d(256, 256, 1)      # stage 1
        self.featDown_o2 = nn.Conv2d(256, 256, 1)     # stage 2

        # FFN: pre-norm on the INPUT, not on the 512-d hidden. The old layout
        # (Linear -> SiLU -> LayerNorm(512) -> Linear) normalized the HIDDEN, so
        # the MLP's output magnitude was independent of ||A|| while the attention
        # output scaled WITH it -- as the residual grew the MLP's contribution
        # shrank away. The input LN now lives in featDown_ln_mlp (below).
        # nn.Identity() holds the old LayerNorm's SLOT so the two Linears keep
        # their state-dict indices (.0 and .3) and load verbatim; deleting it
        # would shift every index and produce size mismatches, which raise even
        # under strict=False.
        def _ffn():
            return nn.Sequential(nn.Linear(256, 512), nn.SiLU(inplace=True),
                                 nn.Identity(),                 # was nn.LayerNorm(512)
                                 nn.Linear(512, 256))
        # kept as ModuleLists of length 1 (was 3) so key "...mlp.0.*" still matches.
        self.featDown_attn_mlp = nn.ModuleList([_ffn()])        # stage 1
        self.featDown_attn_mlp2 = nn.ModuleList([_ffn()])       # stage 2

        # PRE-NORMS (new). featDown_self1/2 already run norm_first=True; the cross
        # block had NO norm on the residual stream at all, so the two halves of the
        # bottleneck disagreed. index 0 = stage 1, index 1 = stage 2.
        self.featDown_ln_attn = nn.ModuleList([nn.LayerNorm(256) for _ in range(2)])
        self.featDown_ln_mlp = nn.ModuleList([nn.LayerNorm(256) for _ in range(2)])

        _self1 = nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=512,
                                            activation="gelu", batch_first=True, norm_first=True)
        self.featDown_self1 = nn.TransformerEncoder(_self1, num_layers=2)
        _self2 = nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=512,
                                            activation="gelu", batch_first=True, norm_first=True)
        self.featDown_self2 = nn.TransformerEncoder(_self2, num_layers=2)

        # ---- upsample decoder: 256 -> 128 -> 96 -> 64, back to H/8 ----
        # 2x2 stride-2 transpose conv (no kernel overlap -> no checkerboard) + grouped/1x1 mixer.
        def _up_stage(cin, cout):
            return nn.ModuleDict({
                "up": nn.ConvTranspose2d(cin, cout, kernel_size=2, stride=2, padding=0, bias=True),
                "mix": nn.Sequential(
                    nn.Conv2d(cout, cout, 3, 1, 1, groups=8, bias=True),
                    nn.BatchNorm2d(cout), nn.SiLU(inplace=True),
                    nn.Conv2d(cout, cout, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(cout), nn.SiLU(inplace=True))})
        self.up1 = _up_stage(256, 128)   # H/64 -> H/32
        self.up2 = _up_stage(128,  96)   # H/32 -> H/16
        self.up3 = _up_stage( 96,  64)   # H/16 -> H/8

        # ---- fuse upsampled (64) with feat (96) before transformer_I_3 ----

        self.fuse_mix = nn.Sequential(
            nn.Conv2d(64 + 96, 256, 1, 1, 0, groups=1, bias=True),
            nn.BatchNorm2d(256), nn.SiLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1, groups=8, bias=True),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 96, 1, 1, 0, bias=False),
            nn.BatchNorm2d(96), nn.SiLU(inplace=True))

        # ---- fine matcher: window-attention coordinate regressor ----
        # ONE side length per size (query side == target side == win). Each size
        # owns a (query-PE, target-PE) codebook PAIR; everything else (coord proj,
        # value/key projections, the MLP stacks, the attention, the coord head) is
        # channel-wise on 96-D and SHARED across sizes.
        self.match_head_dim = 32                       # bottleneck is 256-D -> 8 heads
        # PURE-POINTWISE descriptor spinoff: the per-cell embedding is just
        # readout_val of that cell's own encoder feature (readout_val is 1x1, so
        # no window / coord / PE is involved). The old attention-readout modules
        # (coord_projT, readout_mlp, win_pe_q{w} codebooks) are GONE -- keeping
        # them would orphan their parameters and trip DDP's unused-param check.
        self.readout_val1 = nn.Sequential(              # per-cell descriptor head (1x1 / pointwise)
            nn.Conv2d(96, 256, 1))

        # ---- FINE H/4 trunk (built for stride 4 and/or stride 2) -------------
        # post-cross-attention H/8 semantics -> learned H/4 upsample, fused with
        # the early native H/4 stem. All descriptors remain connected to the
        # shared coarse trunk.
        if self._need_f4_trunk:
            self.fine_mix8_4 = nn.Sequential(
                nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1, groups=8, bias=True),
                nn.BatchNorm2d(96),
                nn.SiLU(inplace=True),
                nn.Conv2d(96, 96, kernel_size=1, stride=1, padding=0, bias=False))
            self.fine_up_4 = nn.Sequential(
                nn.ConvTranspose2d(96, 64, kernel_size=2, stride=2, padding=0, bias=True),
                nn.BatchNorm2d(64),
                nn.SiLU(inplace=True))
            self.fine_fuse_4 = nn.Sequential(
                nn.Conv2d(64 + 96, 64, kernel_size=1, stride=1, padding=0, bias=True),
                nn.BatchNorm2d(64),
                nn.SiLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, groups=8, bias=True),
                nn.BatchNorm2d(64),
                nn.SiLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=1, stride=1, padding=0, bias=True))

        # ---- FINE stride-2 descriptor branch ---------------------------------
        # H/4 -> H/2 using learned upsampling. A shallow stride-2 RGB stem keeps
        # native two-pixel phase/edge information that an upsampled H/4 feature
        # alone cannot reconstruct. There is no H/1 stem or H/1 feature map.
        if 2 in self.fine_strides:
            self.fine_up_2 = nn.Sequential(
                nn.ConvTranspose2d(64, 48, kernel_size=2, stride=2, padding=0, bias=True),
                nn.BatchNorm2d(48),
                nn.SiLU(inplace=True))
            self.fine_mix_2 = nn.Sequential(
                nn.Conv2d(48, 48, kernel_size=3, stride=1, padding=1, groups=8, bias=True),
                nn.BatchNorm2d(48),
                nn.SiLU(inplace=True),
                nn.Conv2d(48, 48, kernel_size=1, stride=1, padding=0, bias=False))
            self.fine_mix_2_res = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(48, 48, kernel_size=3, stride=1, padding=1, groups=8, bias=True),
                    nn.BatchNorm2d(48),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(48, 48, kernel_size=1, stride=1, padding=0, bias=False),
                    nn.BatchNorm2d(48))
                for _ in range(2)])
            self.fine_mix_2_act = nn.SiLU(inplace=True)
            self.fine_stem_2 = nn.Sequential(
                nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=True),
                nn.BatchNorm2d(24),
                nn.SiLU(inplace=True),
                nn.Conv2d(24, 24, kernel_size=3, stride=1, padding=1, groups=8, bias=True),
                nn.BatchNorm2d(24),
                nn.SiLU(inplace=True))
            self.fine_fuse_2 = nn.Sequential(
                nn.Conv2d(48 + 24, 48, kernel_size=1, stride=1, padding=0, bias=True),
                nn.BatchNorm2d(48),
                nn.SiLU(inplace=True),
                nn.Conv2d(48, 48, kernel_size=3, stride=1, padding=1, groups=8, bias=True),
                nn.BatchNorm2d(48),
                nn.SiLU(inplace=True),
                nn.Conv2d(48, 32, kernel_size=1, stride=1, padding=0, bias=True))
            self.fine_subpix_head = FineSubpixHead(
                patch=int(kwargs.get("subpix_patch", 5)),
                r_px=float(kwargs.get("subpix_r_px", 4.0)))
            self.fine_subpix_desc_head = FineSubpixDescriptorHead(
                desc_dim=32,
                patch=int(kwargs.get("subpix_patch", 5)),
                r_px=float(kwargs.get("subpix_desc_r_px", 4.0)))

        self.transformer_I_1 = FourierTransformerClassifierVideo(dim=96, num_heads=4, out_dim=96, kernel_size=3,
                                                                split_mix=False, split_mix_count=1)
        self.transformer_I_2 = FourierTransformerClassifierVideo(dim=96, num_heads=4, out_dim=96, kernel_size=3,
                                                                split_mix=False, split_mix_count=1)
        self.transformer_I_3 = FourierTransformerClassifierVideo(dim=96, num_heads=4, out_dim=96, kernel_size=3,
                                                                split_mix=False, split_mix_count=1)
        self.transformer_I_4 = FourierTransformerClassifierVideo(dim=96, num_heads=4, out_dim=96, kernel_size=3,
                                                                split_mix=False, split_mix_count=1)

    def _gather_windows(self, feat, center, win):
        # feat (B,96,Hf,Wf), center (B,Q) flat cell idx -> (B,Q,96,win,win)
        Bb, Cc, Hf, Wf = feat.shape
        r = win // 2
        Q = center.shape[1]
        cc = center.clamp(min=0)
        cy = (cc // Wf).long().clamp(r, Hf - 1 - r)   # padding/-1 slots -> safe interior
        cx = (cc %  Wf).long().clamp(r, Wf - 1 - r)   # (their windows are masked by labels_0)
        off = torch.arange(-r, r + 1, device=feat.device)
        gy = (cy[:, :, None, None] + off[None, None, :, None]).expand(Bb, Q, win, win)
        gx = (cx[:, :, None, None] + off[None, None, None, :]).expand(Bb, Q, win, win)
        flat = (gy * Wf + gx).reshape(Bb, Q * win * win)
        feat_flat = feat.reshape(Bb, Cc, Hf * Wf)
        idx = flat[:, None, :].expand(Bb, Cc, Q * win * win)
        g = torch.gather(feat_flat, 2, idx)
        return g.reshape(Bb, Cc, Q, win, win).permute(0, 2, 1, 3, 4)

    def _gather_cells(self, dmap, center):
        # dmap (B,96,Hf,Wf) descriptor map, center (B,Q) flat cell idx y*Wf+x
        # -> (B,Q,96). Pure pointwise: each cell's own vector, no window/coord/PE.
        Bb, Cc, Hf, Wf = dmap.shape
        Q = center.shape[1]
        cc = center.clamp(min=0).long()                      # padding(-1) -> cell 0 (masked by labels)
        flat = dmap.reshape(Bb, Cc, Hf * Wf)
        idx = cc[:, None, :].expand(Bb, Cc, Q)
        g = torch.gather(flat, 2, idx)                        # (B,96,Q)
        return g.permute(0, 2, 1).contiguous()               # (B,Q,96)

    def _cross_attend_AB(self, A, B, stage):
        """ONE symmetric cross round. A,B (Bf,256,Hf,Wf). `stage` (0 or 1) selects
        that stage's OWN q/k/v, FFN and pre-norms. Pre-norm (norm_first), matching
        featDown_self1/2's convention. A and B share the projections within a
        stage: Siamese, deliberate."""
        Bf, Cf, Hf, Wf = A.shape
        if stage == 0:
            q, k, v, o = (self.featDown_q, self.featDown_k,
                          self.featDown_v, self.featDown_o)
            mlp = self.featDown_attn_mlp[0]
        else:
            q, k, v, o = (self.featDown_q2, self.featDown_k2,
                          self.featDown_v2, self.featDown_o2)
            mlp = self.featDown_attn_mlp2[0]
        ln_a = self.featDown_ln_attn[stage]
        ln_m = self.featDown_ln_mlp[stage]

        def _ln(x, ln):                      # (Bf,C,H,W) -> LN over C -> (Bf,C,H,W)
            t = x.permute(0, 2, 3, 1)
            return ln(t).permute(0, 3, 1, 2).contiguous()

        def mlp_tok(x, m):                   # pointwise FFN, per token
            t = x.permute(0, 2, 3, 1).reshape(Bf * Hf * Wf, Cf)
            return m(t).reshape(Bf, Hf, Wf, Cf).permute(0, 3, 1, 2)

        # --- sublayer 1: pre-normed cross attention (A<-B and B<-A) ---
        An, Bn = _ln(A, ln_a), _ln(B, ln_a)
        qA, kA, vA = q(An), k(An), v(An)
        qB, kB, vB = q(Bn), k(Bn), v(Bn)
        A = A + o(self.attention_block(qA, kB, vB, head_dim=self.match_head_dim))  # A<-B
        B = B + o(self.attention_block(qB, kA, vA, head_dim=self.match_head_dim))  # B<-A
        # --- sublayer 2: pre-normed FFN ---
        A = A + mlp_tok(_ln(A, ln_m), mlp)
        B = B + mlp_tok(_ln(B, ln_m), mlp)
        return A, B

    def _self_encode(self, x, encoder):
        # x (Bf,256,Hf,Wf) -> flatten spatial to tokens, run encoder, reshape back
        Bf, Cf, Hf, Wf = x.shape
        t = x.flatten(2).transpose(1, 2)                 # (Bf, Hf*Wf, 256)
        t = encoder(t)
        return t.transpose(1, 2).reshape(Bf, Cf, Hf, Wf)

    def _decode_up(self, x):
        # x (Bf,256,H/64,W/64) -> (Bf,64,H/8,W/8)
        for stage in (self.up1, self.up2, self.up3):
            x = stage["mix"](stage["up"](x))
        return x

    def forward(self, data_dict_input, **kwargs):
        data_dict_out = {}
        x_raw = data_dict_input["inputData1"]             # (B, 2, 3, H, W) [A, B]
        B, T, C, H, W = x_raw.shape                        # T == 2

        # featurize BOTH frames ONCE -> (B,96,Hf,Wf) each (shared across sizes)
        frames = rearrange(x_raw, 'b t c h w -> (b t) c h w')
        feat = self.feature112_ET2(frames)
        feat = self.conv_I_1(feat)
        stem4 = feat if self._need_f4_trunk else None  # native H/4 stem
        feat = self.conv_I_2(feat)
        feat = self.conv_I_3(feat)
        feat = self.transformer_I_1(feat, window_size=[1, feat.shape[-2], feat.shape[-1]], T=1, postnorm=False,
                                         tCount=None, share_map=None)
        feat = self.transformer_I_2(feat, window_size=[1, feat.shape[-2], feat.shape[-1]], T=1, postnorm=False,
                                         tCount=None, share_map=None)

        featDown = self.conv_D1(feat)
        featDown = self.conv_D_Mixer1(featDown)
        featDown = self.conv_D2(featDown)
        featDown = self.conv_D_Mixer2(featDown)
        featDown = self.conv_D3(featDown)
        featDown = self.conv_D_Mixer3(featDown)
        featDown = rearrange(featDown, '(b t) c h w -> b t c h w', t=T)
        featDown_A, featDown_B = featDown[:, 0], featDown[:, 1]

        # bottleneck: cross(mlp1) -> self(2L) -> cross(mlp2) -> self(2L)
        # A and B are run through the self-encoders BATCHED (stacked on dim 0):
        # the encoders use LayerNorm + per-sample self-attention, so stacking is
        # numerically IDENTICAL to two separate calls, just one kernel launch.
        featDown_A, featDown_B = self._cross_attend_AB(featDown_A, featDown_B, 0)
        _se = self._self_encode(torch.cat([featDown_A, featDown_B], 0), self.featDown_self1)
        featDown_A, featDown_B = _se[:B], _se[B:]
        featDown_A, featDown_B = self._cross_attend_AB(featDown_A, featDown_B, 1)
        _se = self._self_encode(torch.cat([featDown_A, featDown_B], 0), self.featDown_self2)
        featDown_A, featDown_B = _se[:B], _se[B:]

        # decode each back up to H/8 (64-D), recombine to (b t), fuse with feat.
        # decode is BATCHED over A+B (stacked on dim 0). NOTE: _decode_up contains
        # BatchNorm2d; in train mode this now pools BN stats over A+B together --
        # consistent with the pre-split encoder (which already runs both frames as
        # one (b t) batch) and benign for the Siamese A/B inputs. Eval mode uses
        # running stats, so it is exactly identical there.
        _up = self._decode_up(torch.cat([featDown_A, featDown_B], 0))
        up_A, up_B = _up[:B], _up[B:]
        up = rearrange(torch.stack([up_A, up_B], dim=1), 'b t c h w -> (b t) c h w')
        feat = self.fuse_mix(torch.cat([feat, up], dim=1))                           # 96->128->96

        feat = self.transformer_I_3(feat, window_size=[1, feat.shape[-2], feat.shape[-1]], T=1, postnorm=False,
                                         tCount=None, share_map=None)
        feat = self.transformer_I_4(feat, window_size=[1, feat.shape[-2], feat.shape[-1]], T=1, postnorm=False,
                                         tCount=None, share_map=None)

        # ---- FINE descriptors: H/8 -> H/4 trunk -> optional H/2 branch ----
        if self._need_f4_trunk:
            # Live taps: fine matching and coordinate regression gradients flow
            # through the fine branch into the shared H/8/coarse representation.
            f4map = self.fine_mix8_4(feat)
            f4map = self.fine_up_4(f4map)
            f4map = self.fine_fuse_4(torch.cat([f4map, stem4], dim=1))

            if 2 in self.fine_strides:
                f2 = self.fine_up_2(f4map)
                f2 = self.fine_mix_2(f2)
                for _blk in self.fine_mix_2_res:
                    f2 = self.fine_mix_2_act(f2 + _blk(f2))
                f2 = self.fine_fuse_2(
                    torch.cat([f2, self.fine_stem_2(frames)], dim=1))
                f2 = rearrange(f2, '(b t) c h w -> b t c h w', t=T)
                data_dict_out["desc_A_2"] = f2[:, 0].flatten(2).transpose(1, 2).unsqueeze(2)
                data_dict_out["desc_B_2"] = f2[:, 1].flatten(2).transpose(1, 2).unsqueeze(2)

            if 4 in self.fine_strides:
                f4 = rearrange(f4map, '(b t) c h w -> b t c h w', t=T)
                data_dict_out["desc_A_4"] = f4[:, 0].flatten(2).transpose(1, 2).unsqueeze(2)
                data_dict_out["desc_B_4"] = f4[:, 1].flatten(2).transpose(1, 2).unsqueeze(2)

        feat = rearrange(feat, '(b t) c h w -> b t c h w', t=T)
        feat_A, feat_B = feat[:, 0], feat[:, 1]

        # one independent pass per window size; sizes share every learnable module
        # EXCEPT their own (query-PE, target-PE) codebook pair.
        for w in self.window_sizes:
            cA_q = data_dict_input[f"center_A_query_{w}"]      # (B, Q) int64 flat cell idx
            cB_q = data_dict_input[f"center_B_query_{w}"]
            Bb, Q = cA_q.shape

            # PURE-POINTWISE descriptor: project the WHOLE feature map once with
            # readout_val (1x1 / pointwise), then gather each queried cell's own
            # vector. No window gather, no coord, no PE. coord_*_query is ignored.
            # A and B are projected in ONE batched call (PixelNorm is batch-
            # independent, so this is identical to two calls).
            dmap_AB = self.readout_val1(torch.cat([feat_A, feat_B], 0))     # (2B,96,Hf,Wf)
            dmap_A, dmap_B = dmap_AB[:Bb], dmap_AB[Bb:]
            descA = self._gather_cells(dmap_A, cA_q)                       # (B,Q,96)
            descB = self._gather_cells(dmap_B, cB_q)

            # one embedding per cell -> Kp axis is 1, keeping the (B,Q,1,96) contract.
            data_dict_out[f"desc_A_{w}"] = descA.unsqueeze(2)             # (B,Q,1,96)
            data_dict_out[f"desc_B_{w}"] = descB.unsqueeze(2)
            # pass the band labels through for masking (loss + viewer use these).
            data_dict_out[f"labels_AB_{w}"]    = data_dict_input[f"labels_AB_{w}"]
            data_dict_out[f"labels_BA_{w}"]    = data_dict_input[f"labels_BA_{w}"]
            data_dict_out[f"labels_0_{w}"]     = data_dict_input[f"labels_0_{w}"]

        return data_dict_out

