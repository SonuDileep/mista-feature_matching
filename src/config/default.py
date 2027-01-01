"""Single source of truth for Mista's geometry, losses, and training schedule.

Every consumer -- trainer, dataset, model, evaluation -- reads its
configuration from here, so there is exactly one place to edit and nothing
can drift. A bad edit fails LOUDLY at import time (validation at the bottom).

All values are hardcoded by design; there is no CLI. Data paths live at the
top of `train.py` / `test.py`.
"""

# ============================================================================
# Input geometry
# ============================================================================
# SQUARE input canvas side, in px. Every pair is letterboxed (aspect-preserving
# resize + zero pad) to (IMG_SIZE, IMG_SIZE). Must be divisible by every stride.
IMG_SIZE = 832

# The model's base feature stride (the coarse descriptor grid).
MATCH_STRIDE = 8

# ============================================================================
# Coarse dense matching (stride-8 full grid)
# ============================================================================
# The coarse descriptor level(s), finest first. The finest entry MUST equal
# MATCH_STRIDE (descriptors are read straight off the trunk feature map).
DENSE_STRIDES = [8]

DENSE_GT_MAX = 8192            # max GT cell-pairs per pair per stride (-1 padded)
DENSE_MIN_DEPTH = 1e-3         # depth-validity floor for grid-center reprojection
DENSE_DEPTH_CONSISTENCY = 0.1  # forward depth-agreement threshold (covisibility)

# Matching temperature (training and inference, coarse and fine).
TAU = 0.07

# ============================================================================
# Fine windowed level (stride 2)
# ============================================================================
# Each entry adds a finer descriptor level where a query competes only against
# candidates inside a win_px x win_px window on the other image (window-local
# softmax). The coarse level answers "where roughly"; the fine level answers
# "where exactly, given roughly".
#   stride : fine grid stride; power-of-two divisor of MATCH_STRIDE.
#   win_px : candidate-window side in px; win_cells = win_px // stride.
#   tol    : Chebyshev cell tolerance of the fine loss (0 = exact cell).
#   gt_max : per-direction GT pair cap for this level (-1 padded).
FINE_CONFIG = [
    {"stride": 2, "win_px": 24, "tol": 0, "gt_max": 8192},
]
FINE_STRIDES = [int(f["stride"]) for f in FINE_CONFIG]

# ============================================================================
# Anchored sub-pixel refinement (finest fine stride; here H/2)
# ============================================================================
SUBPIX_ON           = True
SUBPIX_DESC_ON      = True    # auxiliary raw-descriptor head (trained in parallel)
SUBPIX_PATCH        = 5       # 5x5 stride-2 correlation patch around the anchor
SUBPIX_R_PX         = 4.0     # bounded offset range per axis, in px
SUBPIX_DESC_R_PX    = 4.0     # descriptor-head output bound per axis
SUBPIX_GATE_PX      = 3.5     # predicted-anchor auxiliary term gate; inside R
SUBPIX_JITTER_CELLS = 1       # teacher anchor: GT cell + U[-1,1] cells per axis
SUBPIX_PRED_W       = 0.25    # weight of the reachable predicted-anchor term
SUBPIX_CORR_TAU     = 0.07    # local probability channel temperature
SUBPIX_WING_OMEGA   = 2.0     # wing loss w (px)
SUBPIX_WING_EPS     = 0.5     # wing loss epsilon

# ============================================================================
# Loss weights
# ============================================================================
COARSE_LOSS_W       = 1.0
FINE_LOSS_W         = 0.25    # fine descriptor-similarity loss
SUBPIX_LOSS_W       = 1.0     # correlation-head wing loss
SUBPIX_DESC_LOSS_W  = 1.0     # descriptor-head wing loss

# ============================================================================
# Training schedule (three-stage curriculum; see docs/TRAINING.md)
#   "dense"     : 0-300K iters, coarse objective only.
#   "joint"     : 300K-800K iters, all modules, dense + fine losses.
#   "fine_only" : 800K-1M iters, dense pathway frozen, fine branch only.
# ============================================================================
TRAIN_STAGE = "dense"          # "dense" | "joint" | "fine_only"

BATCH_SIZE = 8
# Stages 1-2: constant LR for LR_HOLD_STEPS, then x LR_GAMMA every LR_DECAY_EVERY.
BASE_LR        = 5e-4
LR_HOLD_STEPS  = 200_000
LR_DECAY_EVERY = 10_000
LR_GAMMA       = 0.95
WEIGHT_DECAY   = 0.01
# Stage 3 (fine_only): reduced LR, faster decay, no hold.
FINE_ONLY_LR          = 3e-5
FINE_ONLY_DECAY_EVERY = 5_000

# ============================================================================
# Dataset details
# ============================================================================
# Covisible points sampled per pair for the visualization masks (does not
# affect the dense/fine ground truth, which reprojects grid-cell centers).
MASK_CANDIDATES = 2048

# ============================================================================
# Validation -- fail LOUDLY at import
# ============================================================================
if not DENSE_STRIDES:
    raise ValueError("config: DENSE_STRIDES is empty.")
_ds = [int(s) for s in DENSE_STRIDES]
if _ds[0] != int(MATCH_STRIDE):
    raise ValueError(f"config: DENSE_STRIDES[0]={_ds[0]} must equal "
                     f"MATCH_STRIDE={MATCH_STRIDE}.")
for _a, _b in zip(_ds, _ds[1:]):
    if _b != _a * 2:
        raise ValueError(f"config: DENSE_STRIDES must double each step; got {_ds}.")
for _s in _ds:
    if IMG_SIZE % _s != 0:
        raise ValueError(f"config: IMG_SIZE={IMG_SIZE} not divisible by stride {_s}.")

_prev = int(MATCH_STRIDE)
for _i, _f in enumerate(FINE_CONFIG):
    for _k in ("stride", "win_px", "tol", "gt_max"):
        if _k not in _f:
            raise ValueError(f"config: FINE_CONFIG[{_i}] missing '{_k}'.")
    _s = int(_f["stride"])
    if _s >= _prev:
        raise ValueError(f"config: FINE_CONFIG[{_i}] stride={_s} must be strictly "
                         f"finer than the previous level ({_prev}).")
    _r = int(MATCH_STRIDE) // _s
    if int(MATCH_STRIDE) % _s != 0 or (_r & (_r - 1)) != 0:
        raise ValueError(f"config: FINE_CONFIG[{_i}] stride={_s} must be a "
                         f"power-of-two divisor of MATCH_STRIDE={MATCH_STRIDE}.")
    _prev = _s
    if _s in _ds:
        raise ValueError(f"config: fine stride {_s} is also in DENSE_STRIDES.")
    if IMG_SIZE % _s != 0:
        raise ValueError(f"config: IMG_SIZE={IMG_SIZE} not divisible by fine stride {_s}.")
    _wp = int(_f["win_px"])
    if _wp <= 0 or _wp % _s != 0:
        raise ValueError(f"config: FINE_CONFIG[{_i}] win_px={_wp} must be a "
                         f"positive multiple of stride {_s}.")
    _wc = _wp // _s
    _tol = int(_f["tol"])
    if _tol < 0 or _wc < 2 * _tol + 1:
        raise ValueError(f"config: FINE_CONFIG[{_i}] window {_wc} cells/side "
                         f"cannot hold tol={_tol}.")
    if int(_f["gt_max"]) <= 0:
        raise ValueError(f"config: FINE_CONFIG[{_i}] gt_max must be > 0.")
if len(set(FINE_STRIDES)) != len(FINE_STRIDES):
    raise ValueError(f"config: duplicate fine strides {FINE_STRIDES}.")

if SUBPIX_ON:
    if not FINE_STRIDES:
        raise ValueError("config: SUBPIX_ON requires at least one FINE_CONFIG entry.")
    _ss = min(FINE_STRIDES)
    if int(SUBPIX_PATCH) % 2 != 1 or int(SUBPIX_PATCH) < 3:
        raise ValueError(f"config: SUBPIX_PATCH={SUBPIX_PATCH} must be odd >= 3.")
    if int(SUBPIX_JITTER_CELLS) < 0:
        raise ValueError("config: SUBPIX_JITTER_CELLS must be >= 0.")
    if int(SUBPIX_JITTER_CELLS) >= int(SUBPIX_PATCH) // 2:
        raise ValueError("config: SUBPIX_JITTER_CELLS must be smaller than the "
                         "patch radius.")
    _teacher_reach = int(SUBPIX_JITTER_CELLS) * _ss + 0.5 * _ss
    if not (_teacher_reach < float(SUBPIX_R_PX)):
        raise ValueError(f"config: jittered teacher target can require up to "
                         f"{_teacher_reach:.2f}px but SUBPIX_R_PX={SUBPIX_R_PX}.")
    if not (0.0 < float(SUBPIX_GATE_PX) < float(SUBPIX_R_PX)):
        raise ValueError("config: need 0 < SUBPIX_GATE_PX < SUBPIX_R_PX.")
    if not (0.0 <= float(SUBPIX_PRED_W) <= 1.0):
        raise ValueError("config: SUBPIX_PRED_W must be in [0,1].")
    if SUBPIX_DESC_ON and float(SUBPIX_DESC_R_PX) > float(SUBPIX_R_PX):
        raise ValueError("config: descriptor-head range should not exceed the "
                         "correlation-head range.")

if TRAIN_STAGE not in ("dense", "joint", "fine_only"):
    raise ValueError(f"config: TRAIN_STAGE must be dense|joint|fine_only, "
                     f"got {TRAIN_STAGE!r}.")
