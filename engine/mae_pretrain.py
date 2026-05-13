# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""MAE pretraining engine.

Responsibilities:
- Build HSIMAE model (encoder + decoder)
- Build HSIMAEDataset with single-view augmentation
- Cosine LR schedule with warm-up (reuses engine.schedulers)
- AMP + gradient clipping
- Per-epoch checkpointing via engine.utils
- Logs: total loss, learning rate, throughput (img/s)

Notably simpler than pretrain.py (no teacher, no multi-crop, no DINO/iBOT loss):
  ┌─────────────────────────────────────────────────────────────┐
  │  batch (B, C, H, W)  ──►  HSIMAE.forward()                 │
  │                               ├─ encode (visible patches)   │
  │                               ├─ decode (all patches)       │
  │                               └─ MSE loss (masked only)     │
  │  loss.backward() → clip_grad → step → log                   │
  └─────────────────────────────────────────────────────────────┘
"""

import math
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .utils import AverageMeter, save_checkpoint
from .schedulers import cosine_scheduler


# ---------------------------------------------------------------------------
# Parameter groups
# ---------------------------------------------------------------------------

def build_mae_param_groups(model: nn.Module, weight_decay: float):
    """Exclude biases, LayerNorm weights, and positional/mask embeddings from WD.

    Following common practice:
    - Decoder mask_token and pos_embed → no decay
    - Encoder pos_embed → no decay
    - Everything else with ndim == 1 (biases, LN) → no decay
    """
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay_keys = ("pos_embed", "mask_token", ".bias")
        if p.ndim <= 1 or any(k in n for k in no_decay_keys):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay,    "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch_mae(
    epoch,
    model,
    loader,
    optimizer,
    scaler,
    lr_schedule,
    wd_schedule,
    args,
    logger,
):
    """Run one epoch of MAE pretraining.

    Args:
        epoch       : current epoch index (0-based)
        model       : HSIMAE instance
        loader      : DataLoader yielding (B, C, H, W) tensors
        optimizer   : AdamW
        scaler      : GradScaler (may be a no-op if AMP disabled)
        lr_schedule : np.ndarray length == total_iters
        wd_schedule : np.ndarray length == total_iters
        args        : namespace with .mask_ratio, .amp, .clip_grad, .print_freq,
                                      .device
        logger      : logging.Logger

    Returns:
        average loss over the epoch (float)
    """
    model.train()
    meter = AverageMeter()
    iters_per_ep = len(loader)
    t0 = time.time()
    n_img_seen = 0

    for it, x in enumerate(loader):
        global_it = epoch * iters_per_ep + it

        # -- schedule ---------------------------------------------------------
        for i, pg in enumerate(optimizer.param_groups):
            pg["lr"] = lr_schedule[global_it]
            if pg.get("weight_decay", 0) > 0:
                pg["weight_decay"] = wd_schedule[global_it]

        # -- to device --------------------------------------------------------
        dtype = torch.float16 if args.amp else torch.float32
        x = x.to(args.device, non_blocking=True, dtype=dtype)
        B = x.shape[0]

        # -- forward ----------------------------------------------------------
        with torch.cuda.amp.autocast(enabled=args.amp):
            loss, pred, mask = model(x, mask_ratio=args.mask_ratio)

        # -- backward ---------------------------------------------------------
        optimizer.zero_grad(set_to_none=True)
        if args.amp:
            scaler.scale(loss).backward()
            if args.clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            optimizer.step()

        # -- logging ----------------------------------------------------------
        meter.update(float(loss.detach()), B)
        n_img_seen += B

        if (it % args.print_freq) == 0:
            elapsed = time.time() - t0
            throughput = n_img_seen / max(elapsed, 1e-6)
            logger.info(
                f"Epoch[{epoch}] it[{it:04d}/{iters_per_ep}]  "
                f"loss={meter.avg:.4f}  "
                f"lr={optimizer.param_groups[0]['lr']:.2e}  "
                f"wd={optimizer.param_groups[0]['weight_decay']:.4f}  "
                f"tput={throughput:.1f} img/s"
            )

        # -- free computation graph before next DataLoader prefetch ----------
        del x, pred, mask, loss

    logger.info(
        f"Epoch[{epoch}] done  avg_loss={meter.avg:.4f}  "
        f"time={time.time() - t0:.1f}s"
    )
    return meter.avg


# ---------------------------------------------------------------------------
# Build & run
# ---------------------------------------------------------------------------

def build_and_train_mae(args, logger):
    """Entry point called by scripts/pretrain_mae_hsi.py."""
    from ..data.hsi_ssl_dataset import build_mae_dataset
    from ..models.hsi_mae import hsi_mae_small, hsi_mae_base, hsi_mae_tiny

    # ---- dataset ------------------------------------------------------------
    dataset = build_mae_dataset(
        file_list=args.file_list,
        patch_size=args.source_patch,
        out_size=args.img_size,
        multiplier=args.multiplier,
        spectral_aug=args.spectral_aug,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(args.device == "cuda"),
        drop_last=True,
        # default collate is fine; dataset returns a single tensor
    )
    logger.info(
        f"Dataset: {len(dataset)} samples  "
        f"({len(dataset.image_list)} scenes × {dataset.multiplier} crops)  "
        f"| {len(loader)} iters/epoch"
    )

    # ---- model --------------------------------------------------------------
    factory = {"tiny": hsi_mae_tiny, "small": hsi_mae_small, "base": hsi_mae_base}
    if args.arch not in factory:
        raise ValueError(f"Unknown arch '{args.arch}'. Choose from: {list(factory)}")

    model = factory[args.arch](
        in_channels=args.in_channels,
        img_size=args.img_size,
        patch_size=args.patch_size,
        norm_pix_loss=args.norm_pix_loss,
    ).to(args.device)

    # Log model size
    n_enc = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    n_dec = sum(p.numel() for p in model.decoder.parameters()) / 1e6
    logger.info(
        f"Model: MAE-{args.arch}  "
        f"encoder={n_enc:.1f}M params  decoder={n_dec:.1f}M params"
    )

    # ---- optimizer / scaler -------------------------------------------------
    params = build_mae_param_groups(model, args.weight_decay)
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95))
    scaler    = torch.cuda.amp.GradScaler(enabled=args.amp)

    # ---- schedules ----------------------------------------------------------
    iters_per_ep = len(loader)
    lr_schedule = cosine_scheduler(
        args.lr, args.min_lr, args.epochs, iters_per_ep,
        warmup_epochs=args.warmup_epochs,
    )
    wd_schedule = cosine_scheduler(
        args.weight_decay, args.weight_decay_end, args.epochs, iters_per_ep,
    )

    # ---- resume from checkpoint if requested --------------------------------
    start_epoch = args.start_epoch
    if args.resume:
        if os.path.isfile(args.resume):
            ckpt = torch.load(args.resume, map_location=args.device)
            model.load_state_dict(ckpt["net"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch = ckpt.get("epoch", 0)
            logger.info(f"Resumed from {args.resume} (epoch {start_epoch})")
        else:
            logger.warning(f"--resume path not found: {args.resume}")

    # ---- training loop ------------------------------------------------------
    os.makedirs(args.save_path, exist_ok=True)
    for epoch in range(start_epoch, args.epochs):
        avg_loss = train_one_epoch_mae(
            epoch, model, loader, optimizer, scaler,
            lr_schedule, wd_schedule, args, logger,
        )

        if (epoch + 1) % args.save_freq == 0 or (epoch + 1) == args.epochs:
            state = {
                "epoch":     epoch + 1,
                "net":       model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "loss":      avg_loss,
                "args":      vars(args),
            }
            save_checkpoint(state, is_best=False, save_path=args.save_path)
            logger.info(f"Checkpoint saved → {args.save_path}/epoch_{epoch + 1}.pth")
