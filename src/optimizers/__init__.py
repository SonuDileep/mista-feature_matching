"""Optimizer and LR schedule for Mista.

Recipe (as reported in the paper):
  * AdamW, weight decay 0.01.
  * Stages 1-2 ("dense", "joint"): initial LR 5e-4, held CONSTANT for the
    first 200K iterations, then multiplied by 0.95 every 10K iterations.
  * Stage 3 ("fine_only"): dense pathway frozen, fine branch only, LR 3e-5
    multiplied by 0.95 every 5K iterations (no hold).

There is no warmup. The schedule is step-based (call `scheduler.step()` once
per optimizer step).
"""

import torch

from ..config.default import (TRAIN_STAGE, BASE_LR, LR_HOLD_STEPS,
                              LR_DECAY_EVERY, LR_GAMMA, WEIGHT_DECAY,
                              FINE_ONLY_LR, FINE_ONLY_DECAY_EVERY)


def build_optimizer(params):
    lr = FINE_ONLY_LR if TRAIN_STAGE == "fine_only" else BASE_LR
    return torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)


def build_scheduler(optimizer):
    if TRAIN_STAGE == "fine_only":
        hold, every = 0, FINE_ONLY_DECAY_EVERY
    else:
        hold, every = LR_HOLD_STEPS, LR_DECAY_EVERY

    def factor(step):
        if step < hold:
            return 1.0
        return LR_GAMMA ** ((step - hold) // every)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)
