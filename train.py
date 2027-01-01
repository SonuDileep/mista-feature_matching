"""Train Mista on MegaDepth.

Three-stage curriculum (set TRAIN_STAGE in src/config/default.py; see
docs/TRAINING.md):

  dense     : 0-300K iters. Only the coarse directional dense objective is
              optimised (exact-cell positives), stabilising the coarse pathway
              before any fine-level gradient touches it.
  joint     : 300K-800K iters. Fine objectives enabled (fine descriptor-
              similarity loss + wing-supervised sub-pixel losses); the
              complete network trains jointly.
  fine_only : 800K-1M iters. The dense pathway is frozen; only the fine
              cascade and the sub-pixel heads are updated, under the wing
              objectives, at a reduced learning rate.

Single-node DDP via mp.spawn. All values are hardcoded by design (no CLI);
data paths and checkpoints are configured below, everything else in
src/config/default.py.
"""

import os
import glob
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.config.default import (IMG_SIZE, DENSE_STRIDES, FINE_CONFIG,
                                FINE_STRIDES, SUBPIX_ON, SUBPIX_DESC_ON,
                                SUBPIX_PATCH, SUBPIX_R_PX, SUBPIX_DESC_R_PX,
                                SUBPIX_GATE_PX, SUBPIX_JITTER_CELLS,
                                SUBPIX_PRED_W, SUBPIX_CORR_TAU,
                                SUBPIX_WING_OMEGA, SUBPIX_WING_EPS,
                                COARSE_LOSS_W, FINE_LOSS_W, SUBPIX_LOSS_W,
                                SUBPIX_DESC_LOSS_W, TAU,
                                TRAIN_STAGE, BATCH_SIZE)
from src.datasets.megadepth import MegaDepthDataset
from src.losses.coarse_loss import dense_match_loss
from src.losses.fine_loss import fine_window_match_loss
from src.mista.model import Mista
from src.optimizers import build_optimizer, build_scheduler

# ----------------------------------------------------------------------
# Run configuration (edit here)
# ----------------------------------------------------------------------
MEGADEPTH_ROOT   = "/path/to/MegaDepth_v1"
SCENE_INFO_DIR   = "/path/to/megadepth_scene_info"   # training-scene .npz files
RESUME_FROM      = ""                # "" = from scratch; path = checkpoint
SAVE_LATEST      = "weights/mista_latest.pth"
SAVE_BACKUP      = "weights/mista_backup.pth"
SAVE_EVERY       = 250               # steps between checkpoint saves
NUM_EPOCHS       = 100000            # effectively "until stopped"
WORLD_SIZE       = 1                 # GPUs on this node
NUM_WORKERS      = 4
PRINT_EVERY      = 1                 # steps between loss prints
MASTER_PORT      = "12355"

# Modules trainable in the fine_only stage: the native H/2 fine branch and
# the two sub-pixel heads. Everything else is frozen.
FINE_ONLY_TRAINABLE_PREFIXES = (
    "fine_up_2", "fine_mix_2", "fine_mix_2_res",
    "fine_stem_2", "fine_fuse_2", "fine_subpix_head",
) + (("fine_subpix_desc_head",) if SUBPIX_DESC_ON else ())


def setup(rank, world_size):
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", MASTER_PORT)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    dist.destroy_process_group()


def _load_checkpoint(model, path, device):
    sd = torch.load(path, map_location=device)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[ckpt] loaded {path}: missing={len(missing)} "
          f"unexpected={len(unexpected)}", flush=True)


def _configure_fine_only_trainable(model):
    """Freeze everything; unfreeze only the fine branch and sub-pixel heads."""
    for p in model.parameters():
        p.requires_grad_(False)
    trainable = []
    for name, p in model.named_parameters():
        if any(name == pre or name.startswith(pre + ".")
               for pre in FINE_ONLY_TRAINABLE_PREFIXES):
            p.requires_grad_(True)
            trainable.append(name)
    if not trainable:
        raise RuntimeError("fine_only: no parameters matched the trainable "
                           "prefixes.")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[freeze] trainable={n_train:,}/{n_all:,} parameters", flush=True)


def _freeze_fine_branch_for_dense(model):
    """dense stage: the fine branch and the sub-pixel heads have no loss, so
    their parameters are frozen. DDP then does not wait for gradients that
    never arrive. The joint stage starts a new run with them trainable."""
    frozen = 0
    for name, p in model.named_parameters():
        if name.startswith("fine_"):
            p.requires_grad_(False)
            frozen += p.numel()
    if frozen == 0:
        raise RuntimeError("dense: no fine-branch parameters found to freeze.")
    print(f"[freeze] dense stage: {frozen:,} fine-branch parameters frozen",
          flush=True)


def _set_fine_only_train_mode(model):
    """Keep frozen BatchNorm/dropout in eval mode while the fine branch
    trains; model.train() alone would keep updating frozen BN statistics."""
    model.train()
    root = model.module if hasattr(model, "module") else model
    root.eval()
    for name in FINE_ONLY_TRAINABLE_PREFIXES:
        m = getattr(root, name, None)
        if m is not None:
            m.train()


def main(rank, world_size):
    setup(rank, world_size)
    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(3407 + rank)
    np.random.seed(3407 + rank)
    random.seed(3407 + rank)

    # ---- data ----
    scene_npzs = sorted(glob.glob(os.path.join(SCENE_INFO_DIR, "*.npz")))
    if not scene_npzs:
        raise FileNotFoundError(f"no scene .npz files under {SCENE_INFO_DIR}")
    entries = [(p, MEGADEPTH_ROOT) for p in scene_npzs]
    dataset = MegaDepthDataset(entries, apply_aug=True)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=True, drop_last=False)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE // world_size,
                        sampler=sampler, num_workers=NUM_WORKERS,
                        pin_memory=True, drop_last=True)

    # ---- model ----
    model = Mista(inputSize=IMG_SIZE, window_sizes=DENSE_STRIDES,
                  fine_config=FINE_CONFIG, fine_detach=False,
                  subpix_patch=SUBPIX_PATCH, subpix_r_px=SUBPIX_R_PX,
                  subpix_desc_r_px=SUBPIX_DESC_R_PX)
    if RESUME_FROM:
        _load_checkpoint(model, RESUME_FROM, device)
    elif TRAIN_STAGE != "dense":
        raise RuntimeError(f"TRAIN_STAGE={TRAIN_STAGE!r} requires RESUME_FROM "
                           "(the previous stage's checkpoint).")

    if TRAIN_STAGE == "dense":
        _freeze_fine_branch_for_dense(model)

    if TRAIN_STAGE == "fine_only":
        if not SUBPIX_ON or 2 not in FINE_STRIDES:
            raise RuntimeError("fine_only requires SUBPIX_ON=True and a "
                               "stride-2 FINE_CONFIG entry.")
        _configure_fine_only_trainable(model)

    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.to(device)
    model = DDP(model, device_ids=[rank], output_device=rank,
                find_unused_parameters=False)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(params)
    scheduler = build_scheduler(optimizer)

    use_fine = TRAIN_STAGE in ("joint", "fine_only") and bool(FINE_CONFIG)
    use_coarse_opt = TRAIN_STAGE in ("dense", "joint")
    spx_stride = min(FINE_STRIDES) if (SUBPIX_ON and FINE_STRIDES) else None

    step = 0
    for epoch in range(NUM_EPOCHS):
        sampler.set_epoch(epoch)
        if TRAIN_STAGE == "fine_only":
            _set_fine_only_train_mode(model)
        else:
            model.train()

        for i_, data_dict_input in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            data_dict_input = {k: (v.to(device) if isinstance(v, torch.Tensor)
                                   else v)
                               for k, v in data_dict_input.items()}
            data_dict_out = model(data_dict_input)
            total_loss = 0.0
            H, W = data_dict_input["inputData1"].shape[-2:]

            # ---- coarse directional dense loss (stride-8 full grid) ----
            for w in DENSE_STRIDES:
                for k in (f"gt_ab_a_idx_{w}", f"gt_ab_b_idx_{w}",
                          f"gt_ba_a_idx_{w}", f"gt_ba_b_idx_{w}"):
                    data_dict_out[k] = data_dict_input[k]
                data_dict_out[f"grid_hw_{w}"] = (H // w, W // w)
            gm_loss, gm_diag = dense_match_loss(
                data_dict_out, DENSE_STRIDES, tau=TAU, normalize=True,
                chunk=1024)
            if use_coarse_opt:
                total_loss = total_loss + COARSE_LOSS_W * gm_loss

            # ---- fine window loss + anchored sub-pixel wing losses ----
            fm_loss = sp_corr = sp_desc = None
            if use_fine:
                for fc in FINE_CONFIG:
                    s = int(fc["stride"])
                    for k in (f"gt_ab_a_idx_{s}", f"gt_ab_b_idx_{s}",
                              f"gt_ba_a_idx_{s}", f"gt_ba_b_idx_{s}"):
                        data_dict_out[k] = data_dict_input[k]
                    if SUBPIX_ON and s == spx_stride:
                        data_dict_out[f"gt_ab_xy_{s}"] = data_dict_input[f"gt_ab_xy_{s}"]
                        data_dict_out[f"gt_ba_xy_{s}"] = data_dict_input[f"gt_ba_xy_{s}"]
                    data_dict_out[f"grid_hw_{s}"] = (H // s, W // s)
                spx_head = spx_desc_head = spx_cfg = None
                if SUBPIX_ON:
                    root = model.module if hasattr(model, "module") else model
                    spx_head = root.fine_subpix_head
                    if SUBPIX_DESC_ON:
                        spx_desc_head = root.fine_subpix_desc_head
                    spx_cfg = {"stride": spx_stride, "patch": SUBPIX_PATCH,
                               "r_px": SUBPIX_R_PX, "gate_px": SUBPIX_GATE_PX,
                               "jitter_cells": SUBPIX_JITTER_CELLS,
                               "pred_w": SUBPIX_PRED_W,
                               "corr_tau": SUBPIX_CORR_TAU,
                               "omega": SUBPIX_WING_OMEGA,
                               "eps": SUBPIX_WING_EPS}
                fm_loss, sp_corr, sp_desc, fm_diag = fine_window_match_loss(
                    data_dict_out, FINE_CONFIG, tau=TAU, normalize=True,
                    subpix_head=spx_head, subpix_desc_head=spx_desc_head,
                    subpix_cfg=spx_cfg)
                if TRAIN_STAGE == "joint":
                    total_loss = total_loss + FINE_LOSS_W * fm_loss
                if SUBPIX_ON:
                    total_loss = total_loss + SUBPIX_LOSS_W * sp_corr
                    if SUBPIX_DESC_ON:
                        total_loss = total_loss + SUBPIX_DESC_LOSS_W * sp_desc

            total_loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1

            if rank == 0 and step % PRINT_EVERY == 0:
                lr = optimizer.param_groups[0]["lr"]
                parts = [f"step {step} lr={lr:.2e} loss={float(total_loss):.4f}",
                         f"coarse={float(gm_loss):.4f}"]
                for k, d in gm_diag.items():
                    parts.append(f"{k} AB_top1={d['ab_top1']*100:.1f}% "
                                 f"BA_top1={d['ba_top1']*100:.1f}%")
                if fm_loss is not None:
                    parts.append(f"fine={float(fm_loss):.4f}")
                if sp_corr is not None and SUBPIX_ON:
                    parts.append(f"spx_corr={float(sp_corr):.4f}")
                    if SUBPIX_DESC_ON:
                        parts.append(f"spx_desc={float(sp_desc):.4f}")
                print("  ".join(parts), flush=True)

            if rank == 0 and step % SAVE_EVERY == 0:
                os.makedirs(os.path.dirname(SAVE_LATEST) or ".", exist_ok=True)
                torch.save(model.state_dict(), SAVE_LATEST)
                if step % (2 * SAVE_EVERY) == 0:
                    torch.save(model.state_dict(), SAVE_BACKUP)

    cleanup()


if __name__ == "__main__":
    mp.spawn(main, args=(WORLD_SIZE,), nprocs=WORLD_SIZE, join=True)
