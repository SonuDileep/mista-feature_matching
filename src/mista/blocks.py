"""Building blocks for Mista.

  * PixelNorm     : pixel-wise divisive normalization (parameter-free).
  * SugarReLU     : ReLU forward with a surrogate-gradient backward
                    (bounded-SiLU surrogate by default).
  * SimpleAttentionBlock : parameter-free scaled dot-product attention over
                    (B, C, H, W) maps with adaptive-temperature softmax;
                    projections live in the caller.
  * FourierTransformerClassifierVideo : AFNO-style adaptive spectral token
                    mixing (Guibas et al., 2022): FFT over the token grid,
                    learned per-frequency two-layer mixing per head, inverse
                    FFT, residual + pointwise/grouped-conv feed-forward.
                    Configured with no spectral truncation
                    (hard_thresholding_fraction=1: every mode is retained).
"""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


class PixelNorm(nn.Module):
    """Pixel-wise divisive normalisation with optional channel grouping.

    groups=1 -> classic PixelNorm (mean over all channels); k>1 -> normalise
    within each of k channel groups (C must be divisible by groups)."""

    def __init__(self, groups: int = 1, eps: float = 1e-8):
        super().__init__()
        self.groups = groups
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (B, C, H, W)
        B, C, H, W = x.shape
        G = self.groups
        assert C % G == 0, f'channels {C} not divisible by groups {G}'
        if G == 1:
            denom = torch.sqrt(x.square().mean(dim=1, keepdim=True) + self.eps)
            return x / denom
        x_g = x.view(B, G, C // G, H, W)
        denom = torch.sqrt(x_g.square().mean(dim=2, keepdim=True) + self.eps)
        return (x_g / denom).view(B, C, H, W)


class SugarReLU(nn.Module):
    """ReLU forward, surrogate-gradient backward.

    surrogate: one of {'silu', 'elu', 'bsilu', 'nelu'} (alpha only for nelu)."""

    def __init__(self, surrogate='bsilu', alpha=0.1):
        super().__init__()
        self.surrogate, self.alpha = surrogate, alpha

    def _g(self, x):
        if self.surrogate == 'silu':
            return F.silu(x)
        if self.surrogate == 'elu':
            return F.elu(x)
        if self.surrogate == 'bsilu':        # bounded-SiLU
            bound = 0.1
            return bound + (1 - bound) * F.silu(x)
        if self.surrogate == 'nelu':         # smooth negative slope
            return torch.where(x >= 0, x, self.alpha * x * torch.exp(x))
        raise ValueError(self.surrogate)

    def forward(self, x):
        g = self._g(x)
        return F.relu(x) + g - g.detach()


class SimpleAttentionBlock(nn.Module):
    """Parameter-free scaled dot-product attention over feature maps.

    query/key/value: (B, C, H, W) or (B, N, C, H, W); channels are split into
    C // head_dim heads. Softmax temperature is adapted per row from the
    attention entropy. Returns a tensor matching the query's input shape."""

    def __init__(self):
        super(SimpleAttentionBlock, self).__init__()

    def forward(self, query, key, value, head_dim, value_head_dim=None,
                cosine_attention=False):
        value_head_dim = value_head_dim if value_head_dim is not None else head_dim

        q_shape = query.shape
        has_n_dim_query = len(q_shape) == 5
        has_n_dim_key = len(key.shape) == 5
        has_n_dim_value = len(value.shape) == 5

        C_q = query.shape[1] if not has_n_dim_query else query.shape[2]
        C_k = key.shape[1] if not has_n_dim_key else key.shape[2]
        C_v = value.shape[1] if not has_n_dim_value else value.shape[2]

        if C_q % head_dim != 0 or C_k % head_dim != 0:
            raise ValueError(
                f"Query and key channel dimensions (C_q={C_q}, C_k={C_k}) "
                f"must be divisible by head_dim ({head_dim})")
        if C_v % value_head_dim != 0:
            raise ValueError(
                f"Value channel dimension (C_v={C_v}) must be divisible by "
                f"value_head_dim ({value_head_dim})")

        num_heads_q = C_q // head_dim
        num_heads_k = C_k // head_dim
        num_heads_v = C_v // value_head_dim
        if not (num_heads_q == num_heads_k == num_heads_v):
            raise ValueError(
                f"Number of heads must match across q,k,v. Got "
                f"{num_heads_q}, {num_heads_k}, {num_heads_v}")
        num_heads = num_heads_q

        if has_n_dim_query:
            query = rearrange(query, 'b n c h w -> b (c) (n h w)')
        else:
            query = rearrange(query, 'b c h w -> b (c) (h w)')
        query = rearrange(query, 'b (nh hd) s -> b nh s hd',
                          nh=num_heads, hd=head_dim)

        if has_n_dim_key:
            key = rearrange(key, 'b n c h w -> b (c) (n h w)')
        else:
            key = rearrange(key, 'b c h w -> b (c) (h w)')
        key = rearrange(key, 'b (nh hd) s -> b nh s hd',
                        nh=num_heads, hd=head_dim)

        if has_n_dim_value:
            value = rearrange(value, 'b n c h w -> b (c) (n h w)')
        else:
            value = rearrange(value, 'b c h w -> b (c) (h w)')
        value = rearrange(value, 'b (nh hd) s -> b nh s hd',
                          nh=num_heads, hd=value_head_dim)

        if cosine_attention:
            query_norm = F.normalize(query, p=2, dim=-1).contiguous()
            key_norm = F.normalize(key, p=2, dim=-1).contiguous()
            query_norm = rearrange(query_norm, "b nh seq d -> (b nh) seq d").contiguous()
            key_norm = rearrange(key_norm, "b nh seq d -> (b nh) seq d").contiguous()
            value = rearrange(value, "b nh seq d -> (b nh) seq d").contiguous()
            attention_scores = (torch.bmm(query_norm, key_norm.transpose(1, 2)) + 1) / 2
            attention_out = torch.bmm(attention_scores, value)
            attention_out = rearrange(attention_out, "(b nh) seq d -> b nh seq d",
                                      nh=num_heads).contiguous()
        else:
            scale_factor = head_dim ** 0.5
            attention_scores = torch.matmul(query, key.transpose(-1, -2)) / scale_factor

            def torch_polyval(coeffs, x):
                result = torch.zeros_like(x)
                for c in coeffs:
                    result = result * x + c
                return result

            # Adaptive-temperature softmax: sharpen high-entropy rows.
            original_probs = torch.softmax(attention_scores, dim=-1)
            entropy = -torch.sum(original_probs * torch.log(original_probs + 1e-9),
                                 dim=-1, keepdim=True)
            poly_fit = torch.tensor([-0.037, 0.481, -2.3, 4.917, -1.791],
                                    device=entropy.device)
            beta = torch.where(
                entropy > 0.5,
                torch.maximum(torch_polyval(poly_fit, entropy),
                              torch.tensor(1.0, device=entropy.device)),
                torch.tensor(1.0, device=entropy.device))
            attention_weights = torch.softmax(attention_scores * beta, dim=-1)
            attention_out = torch.matmul(attention_weights, value)

        if has_n_dim_query:
            N, H, W = q_shape[1], q_shape[3], q_shape[4]
            attention_out = rearrange(attention_out, 'b nh s hd -> b (nh hd) s')
            attention_out = rearrange(attention_out, 'b c (n h w) -> b n c h w',
                                      n=N, h=H, w=W)
        else:
            H, W = q_shape[2], q_shape[3]
            attention_out = rearrange(attention_out, 'b nh s hd -> b (nh hd) s')
            attention_out = rearrange(attention_out, 'b c (h w) -> b c h w',
                                      h=H, w=W)
        return attention_out


class FourierTransformerClassifierVideo(nn.Module):
    """AFNO-style spectral token-mixing block over a (B, C, H, W) map."""

    def __init__(
            self,
            dim,
            num_heads,
            out_dim,
            dropout=0.0,
            sparsity_threshold=0.01,
            hard_thresholding_fraction=1.0,
            hidden_size_factor=2,
            activation="relu",
            kernel_size=1,
            split_mix=False,
            split_mix_count=1,
            stride=1,
            padding="same"
    ):
        super().__init__()
        if split_mix:
            raise ValueError("split_mix is not supported in this release "
                             "(Mista uses split_mix=False).")
        self.dims = dim
        self.kernel_size = kernel_size
        self.outdim = out_dim
        self.sparsity_threshold = sparsity_threshold
        self.num_heads = num_heads
        self.head_dim = self.dims // num_heads
        self.hard_thresholding_fraction = hard_thresholding_fraction
        self.hidden_size_factor = hidden_size_factor
        self.scale = 0.02
        self.activation = activation

        self.w1 = nn.Parameter(self.scale * torch.randn(
            2, self.num_heads, self.head_dim,
            self.head_dim * self.hidden_size_factor))
        self.b1 = nn.Parameter(self.scale * torch.randn(
            2, self.num_heads, self.head_dim * self.hidden_size_factor))
        self.w2 = nn.Parameter(self.scale * torch.randn(
            2, self.num_heads, self.head_dim * self.hidden_size_factor,
            self.head_dim))
        self.b2 = nn.Parameter(self.scale * torch.randn(
            2, self.num_heads, self.head_dim))

        self.prenorm = PixelNorm(groups=1)
        self.postnorm = PixelNorm(groups=1)
        self.feedforward = nn.Sequential(
            PixelNorm(groups=1),
            nn.Conv2d(dim, dim * 2, bias=True, kernel_size=1, groups=1,
                      padding="same"),
            nn.GELU(),
            nn.Identity(),
            nn.Identity(),
            nn.Conv2d(dim * 2, dim * 2, bias=True, kernel_size=self.kernel_size,
                      groups=(dim * 2) // 8, padding="same"),
            nn.Conv2d(dim * 2, dim, bias=True, kernel_size=1, groups=1,
                      padding="same"),
        )
        self.act = SugarReLU(surrogate='bsilu')

    def forward(self, x_inp, window_size, T, pe=None, time_first=False,
                prenorm=True, postnorm=True, tCount=None, share_map=None):
        B, C, H, W = x_inp.size()
        x_inp1 = self.prenorm(x_inp) if prenorm else x_inp
        if pe is not None:
            x_inp1 = x_inp1 + pe

        nh = self.num_heads
        x = rearrange(x_inp1, '(b t pt) c (h ph) (w pw) -> (b t h w) c pt ph pw',
                      pt=window_size[0], ph=window_size[1], pw=window_size[2],
                      t=T // window_size[0])
        x = rearrange(x, 'b c t h w -> b t h w c')
        if time_first:
            dim = (1, 2, 3)
            s = (window_size[0], window_size[1], window_size[2])
        else:
            x = rearrange(x, 'b t h w c -> b h w t c')
            dim = (1, 2, 3)
            s = (window_size[1], window_size[2], window_size[0])

        ffted = torch.fft.rfftn(x, dim=dim, norm="ortho")
        ffted = rearrange(ffted, 'b ... (nh c) -> b ... nh c', nh=nh)

        o1_real = self.act(
            torch.einsum('...bi,bio->...bo', ffted.real, self.w1[0]) -
            torch.einsum('...bi,bio->...bo', ffted.imag, self.w1[1]) +
            self.b1[0]
        )
        o1_imag = self.act(
            torch.einsum('...bi,bio->...bo', ffted.imag, self.w1[0]) +
            torch.einsum('...bi,bio->...bo', ffted.real, self.w1[1]) +
            self.b1[1]
        )
        o2_real = (
            torch.einsum('...bi,bio->...bo', o1_real, self.w2[0]) -
            torch.einsum('...bi,bio->...bo', o1_imag, self.w2[1]) +
            self.b2[0]
        )
        o2_imag = (
            torch.einsum('...bi,bio->...bo', o1_imag, self.w2[0]) +
            torch.einsum('...bi,bio->...bo', o1_real, self.w2[1]) +
            self.b2[1]
        )

        x_com = torch.stack([o2_real, o2_imag], dim=-1)
        x_com = F.softshrink(x_com, lambd=self.sparsity_threshold)
        x_com = torch.view_as_complex(x_com)
        x_com = rearrange(x_com, 'b ... nh c -> b ... (nh c)')
        iffted = torch.fft.irfftn(x_com, s=s, dim=dim, norm="ortho")

        t = T // window_size[0]
        h = H // window_size[1]
        w = W // window_size[2]
        if time_first:
            iffted = rearrange(iffted, '(b t h w) pt ph pw c -> (b t pt) c (h ph) (w pw)',
                               t=t, h=h, w=w)
        else:
            iffted = rearrange(iffted, '(b t h w) ph pw pt c -> (b t pt) c (h ph) (w pw)',
                               t=t, h=h, w=w)

        iffted = iffted + x_inp
        iffted1 = self.feedforward(iffted)
        iffted = iffted + iffted1
        if postnorm:
            iffted = self.postnorm(iffted)
        return iffted
