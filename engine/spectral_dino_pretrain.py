# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""Training engine for Spectral-DINO pretraining.

DataLoader contract
───────────────────
The loader must yield batches of (x, band_ids) where:
    x        : (B, N, H, W)  float32 — full-band HSI patch, values in ~[0, 1]
    band_ids : (B, N) long   — original band indices 0 .. N-1

This is satisfied by HSIFullBandDataset / build_spectral_dino_dataset() below.

Curriculum schedule
───────────────────
The spectral crop width k is decayed from [k_min_init, k_max_init] to
[k_min_final, k_max_final] over curriculum_epochs epochs.  In between,
the crop strategy switches from 'contiguous' (easy, neighbouring bands)
to 'mixed' (harder, random + contiguous).  v6 uses smooth mixing probability.
"""

import os
import time
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .utils     import AverageMeter, save_checkpoint
from .schedulers import cosine_scheduler


# ────────────────────────────────────────────────────────────────────────────
# 1.  Dataset  —  yields (x_full, band_ids_full)
# ────────────────────────────────────────────────────────────────────────────

class HSIFullBandDataset(Dataset):
    """Wraps HSIMAEDataset to return (x_full, band_ids_full) pairs.

    We re-use the existing HSISSLDataset IO / padding / sub-patch logic by
    subclassing HSIMAEDataset.  The only difference is:
      • we return the FULL spectral tensor (no band subsetting here — that is
        done inside SpectralDINOModel.forward() via SpectralCrop)
      • we also return the full band_ids tensor [0, 1, ..., N-1]

    Args:
        file_list  : path to .txt listing image paths, OR a list of paths
        patch_size : random sub-patch extracted from raw scene (spatial)
        out_size   : spatial size fed to the model
        multiplier : virtual-dataset multiplier
        spectral_aug: whether to apply light spectral jitter + noise
    """

    def __init__(
        self,
        file_list,
        patch_size: int   = 512,
        out_size: int     = 64,
        multiplier: int   = 20,
        spectral_aug: bool= True,
    ):
        from ..data.hsi_ssl_dataset import HSIMAEDataset
        from ..data.transforms      import HSISingleViewTransform

        transform = HSISingleViewTransform(out_size=out_size, spectral_aug=spectral_aug)
        self._inner = HSIMAEDataset(
            file_list=file_list,
            patch_size=patch_size,
            multiplier=multiplier,
            transform=transform,
        )

    def __len__(self):
        return len(self._inner)

    def __getitem__(self, idx):
        x = self._inner[idx]          # (C, H, W) float tensor
        C = x.shape[0]
        band_ids = torch.arange(C, dtype=torch.long)   # (C,)
        return x, band_ids


def build_spectral_dino_dataset(
    file_list,
    patch_size: int   = 512,
    out_size: int     = 64,
    multiplier: int   = 20,
    spectral_aug: bool= True,
) -> HSIFullBandDataset:
    return HSIFullBandDataset(
        file_list=file_list,
        patch_size=patch_size,
        out_size=out_size,
        multiplier=multiplier,
        spectral_aug=spectral_aug,
    )


# collate: stack tensors normally; band_ids are all [0..C-1] so they are equal
def _collate_full_band(batch):
    xs, bids = zip(*batch)
    return torch.stack(xs, dim=0), torch.stack(bids, dim=0)


# ────────────────────────────────────────────────────────────────────────────
# 2.  Parameter groups
# ────────────────────────────────────────────────────────────────────────────

def build_param_groups(model: nn.Module, weight_decay: float):
    """Exclude bias, LayerNorm, band_pe (fixed), spatial_pe, cls_token from WD."""
    no_wd_keywords = ("bias", "norm", "band_pe", "spatial_pe", "cls_token")
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n for k in no_wd_keywords) or p.ndim <= 1:
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay,    "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


# ────────────────────────────────────────────────────────────────────────────
# 3.  Curriculum schedule helper
# ────────────────────────────────────────────────────────────────────────────

def _compute_curriculum_k(
    epoch: int,
    k_min_init: int, k_max_init: int,
    k_min_final: int, k_max_final: int,
    curriculum_start_epoch: int,
    curriculum_end_epoch: int,
) -> tuple:
    """Linearly interpolate k_min/k_max between init and final values."""
    if epoch < curriculum_start_epoch:
        return k_min_init, k_max_init
    if epoch >= curriculum_end_epoch:
        return k_min_final, k_max_final
    progress = (epoch - curriculum_start_epoch) / max(
        curriculum_end_epoch - curriculum_start_epoch, 1
    )
    k_min = int(round(k_min_init + progress * (k_min_final - k_min_init)))
    k_max = int(round(k_max_init + progress * (k_max_final - k_max_init)))
    return k_min, k_max


# ────────────────────────────────────────────────────────────────────────────
# 4.  Training loop
# ────────────────────────────────────────────────────────────────────────────

def train_one_epoch_spectral_dino(
    epoch: int,
    model,
    loader,
    optimizer,
    scaler,
    lr_schedule,
    wd_schedule,
    ema_schedule,
    args,
    logger,
):
    """Single epoch of Spectral-DINO training.

    Args:
        epoch       : current epoch (0-indexed)
        model       : SpectralDINOModel
        loader      : DataLoader yielding (x, band_ids)
        optimizer   : AdamW
        scaler      : GradScaler
        lr_schedule : np.ndarray of length total_iters
        wd_schedule : np.ndarray of length total_iters
        ema_schedule: np.ndarray of length total_iters
        args        : namespace with .device, .amp, .clip_grad, .print_freq,
                                     .freeze_last_layer_epochs,
                                     all curriculum params
        logger      : logging.Logger
    Returns:
        average loss (float)
    """
    model.train()
    meter_total  = AverageMeter()
    meter_cls    = AverageMeter()
    meter_patch  = AverageMeter()
    meter_vicreg = AverageMeter()
    iters_per_ep = len(loader)
    t0 = time.time()

    for it, (x, band_ids) in enumerate(loader):
        global_it = epoch * iters_per_ep + it

        # ── Schedule LR / WD ─────────────────────────────────────────
        for pg in optimizer.param_groups:
            pg["lr"] = lr_schedule[global_it]
            if pg.get("weight_decay", 0) > 0:
                pg["weight_decay"] = wd_schedule[global_it]

        # ── To device ─────────────────────────────────────────────────
        # F7: use bfloat16 instead of float16 for spectral precision
        dtype  = torch.bfloat16 if args.amp else torch.float32
        x      = x.to(args.device, non_blocking=True, dtype=dtype)
        band_ids = band_ids.to(args.device, non_blocking=True)

        # ── Forward ───────────────────────────────────────────────────
        model.loss_fn.step_teacher_temp(global_it)
        with torch.amp.autocast('cuda', enabled=args.amp, dtype=torch.bfloat16):
            out = model(x, band_ids, epoch)
        loss = out["loss"]
        
        # Add vicreg penalty if requested
        if hasattr(args, 'vicreg_weight') and args.vicreg_weight > 0:
            loss = loss + args.vicreg_weight * out["loss_vicreg"]
            
        # KoLeo on student backbone CLS (pre-head, not L2-normalized)
        if hasattr(args, 'koleo_weight') and args.koleo_weight > 0:
            if hasattr(model, 'koleo_loss'):
                s_cls_bb_list = out.get("s_cls_bb_list", [])
                if s_cls_bb_list:
                    cls_for_koleo = torch.cat(s_cls_bb_list, dim=0)
                    loss_koleo = model.koleo_loss(cls_for_koleo)
                    loss = loss + args.koleo_weight * loss_koleo
                    out["loss_koleo"] = loss_koleo

        # ── Backward ──────────────────────────────────────────────────
        optimizer.zero_grad(set_to_none=True)
        if args.amp:
            scaler.scale(loss).backward()
            # Freeze last-layer gradients in first epochs (collapse prevention)
            if epoch < getattr(args, "freeze_last_layer_epochs", 1):
                for p in model.student_head.last_layer.parameters():
                    if p.grad is not None:
                        p.grad.zero_()
            if args.clip_grad > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if epoch < getattr(args, "freeze_last_layer_epochs", 1):
                for p in model.student_head.last_layer.parameters():
                    if p.grad is not None:
                        p.grad.zero_()
            if args.clip_grad > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            optimizer.step()

        # ── EMA teacher update ────────────────────────────────────────
        ema_m = float(ema_schedule[min(global_it, len(ema_schedule) - 1)])
        model.update_teacher(ema_m)

        # ── Meters ───────────────────────────────────────────────────
        B = x.shape[0]
        meter_total.update(float(loss.detach()),        B)
        if "loss_cls" in out:
            meter_cls.update(float(out["loss_cls"].detach() if torch.is_tensor(out["loss_cls"]) else out["loss_cls"]),   B)
        if "loss_patch" in out:
            meter_patch.update(float(out["loss_patch"].detach() if torch.is_tensor(out["loss_patch"]) else out["loss_patch"]), B)
        if "loss_vicreg" in out:
            meter_vicreg.update(float(out["loss_vicreg"].detach()), B)

        if it % args.print_freq == 0:
            elapsed     = time.time() - t0
            throughput  = (it + 1) * B / max(elapsed, 1e-6)
            k_min_cur   = model.spectral_crop.k_min
            k_max_cur   = model.spectral_crop.k_max
            
            # Health monitoring (F9: expanded metrics)
            eff_rank_str = ""
            proto_entropy_str = ""
            patch_rank_str = ""
            ts_cos_str = ""
            if "s_cls_bb_list" in out:
                with torch.no_grad():
                    s_cls_batch = torch.cat([sc.detach() for sc in out["s_cls_bb_list"]])
                    s_cls_norm = torch.nn.functional.normalize(s_cls_batch, dim=-1)
                    try:
                        _, S_vals, _ = torch.svd_lowrank(s_cls_norm, q=min(32, s_cls_norm.shape[0]))
                        S_probs = S_vals / S_vals.sum()
                        eff_rank = torch.exp(-(S_probs * torch.log(S_probs + 1e-10)).sum())
                        eff_rank_str = f"cR={eff_rank:.1f} "
                    except:
                        pass
                    # F9: patch token rank
                    if "s_patch_list" in out and out["s_patch_list"]:
                        try:
                            sp = out["s_patch_list"][0].detach().reshape(-1, out["s_patch_list"][0].shape[-1])
                            sp = torch.nn.functional.normalize(sp.float(), dim=-1)
                            _, pS, _ = torch.svd_lowrank(sp, q=min(32, sp.shape[0]))
                            pp = pS / pS.sum()
                            pr = torch.exp(-(pp * torch.log(pp + 1e-10)).sum())
                            patch_rank_str = f"pR={pr:.1f} "
                        except:
                            pass
                    # F9: teacher-student cosine similarity
                    if "ts_cosine" in out:
                        ts_cos_str = f"ts={out['ts_cosine']:.3f} "
                    if "t_cls_list" in out:
                        t_cls_cat = torch.cat(out["t_cls_list"])
                        t_probs = torch.nn.functional.softmax(t_cls_cat / model.loss_fn.ttemp, dim=-1).mean(dim=0)
                        proto_entropy = -(t_probs * torch.log(t_probs + 1e-8)).sum()
                        proto_entropy_str = f"ent={proto_entropy:.2f} "

            logger.info(
                f"Epoch[{epoch}] it[{it:04d}/{iters_per_ep}]  "
                f"loss={meter_total.avg:.4f}  cls={meter_cls.avg:.4f}  "
                f"patch={meter_patch.avg:.4f}  vicreg={meter_vicreg.avg:.4f}  "
                f"k=[{k_min_cur},{k_max_cur}]  "
                f"ema={ema_m:.5f}  lr={optimizer.param_groups[0]['lr']:.2e}  "
                f"{eff_rank_str}{patch_rank_str}{ts_cos_str}{proto_entropy_str}"
                f"cnorm={out.get('center_norm', 0.0):.3f}  tput={throughput:.1f} img/s"
            )

        del x, band_ids, out, loss

    logger.info(
        f"Epoch[{epoch}] done  avg_loss={meter_total.avg:.4f}  "
        f"time={time.time() - t0:.1f}s"
    )
    return meter_total.avg


# ────────────────────────────────────────────────────────────────────────────
# 5.  Build & run entry point
# ────────────────────────────────────────────────────────────────────────────

def build_and_train_spectral_dino(args, logger):
    """Called by scripts/pretrain_spectral_dino_hsi.py."""
    from ..models.spectral_dino_v7 import build_spectral_dino_v7 as build_spectral_dino_v6

    # Provide default wavelengths (400-2500nm, linear spacing) if not given.
    # In a real scenario, load the exact physical wavelengths from the ENVI header.
    default_wavelengths = np.linspace(400, 2500, args.in_channels)

    # ── Dataset & loader ─────────────────────────────────────────────
    dataset = build_spectral_dino_dataset(
        file_list   = args.file_list,
        patch_size  = args.source_patch,
        out_size    = args.img_size,
        multiplier  = args.multiplier,
        spectral_aug= args.spectral_aug,
    )
    loader = DataLoader(
        dataset,
        batch_size  = args.batch_size,
        shuffle     = True,
        num_workers = args.num_workers,
        pin_memory  = (args.device == "cuda"),
        drop_last   = True,
        collate_fn  = _collate_full_band,
    )
    logger.info(
        f"Dataset: {len(dataset)} samples  "
        f"({len(dataset._inner.image_list)} scenes × {args.multiplier} crops)  "
        f"| {len(loader)} iters/epoch"
    )

    # ── Model ────────────────────────────────────────────────────────
    model = build_spectral_dino_v6(
        n_bands            = args.in_channels,
        img_size           = args.img_size,
        patch_size         = args.patch_size,
        arch               = args.arch,
        proj_hidden        = args.proj_hidden,
        proj_out           = args.proj_out,
        k_min              = args.k_min_init,
        k_max              = args.k_max_init,
        wavelengths_nm     = default_wavelengths,
        use_spatial_crop   = getattr(args, 'use_spatial_crop', False),
        teacher_temp_warmup= getattr(args, 'warmup_teacher_temp', 0.04),
        teacher_temp       = getattr(args, 'teacher_temp', 0.07),
        warmup_teacher_epochs = getattr(args, 'warmup_teacher_epochs', 30),
        iters_per_epoch    = len(loader),
        mask_ratio         = getattr(args, 'mask_ratio', (0.1, 0.5)),
        teacher_k_ratio    = getattr(args, 'teacher_k_ratio', 1.0),
    ).to(args.device)
    
    if getattr(args, 'koleo_weight', 0) > 0:
        from ..losses import KoLeoLoss
        model.koleo_loss = KoLeoLoss().to(args.device)

    n_student = sum(p.numel() for p in model.student_enc.parameters()) / 1e6
    n_head    = sum(p.numel() for p in model.student_head.parameters()) / 1e6
    logger.info(
        f"Model: SpectralDINO-v6-{args.arch}  "
        f"encoder={n_student:.1f}M  head={n_head:.1f}M  "
        f"(teacher is an EMA copy — no extra params)"
    )

    # ── Optimizer & scaler ───────────────────────────────────────────
    param_groups = build_param_groups(model, args.weight_decay)
    optimizer    = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    scaler       = torch.cuda.amp.GradScaler(enabled=args.amp)

    # ── Schedules ────────────────────────────────────────────────────
    iters_per_ep = len(loader)
    lr_schedule  = cosine_scheduler(
        args.lr, args.min_lr, args.epochs, iters_per_ep,
        warmup_epochs=args.warmup_epochs,
    )
    wd_schedule  = cosine_scheduler(
        args.weight_decay, args.weight_decay_end, args.epochs, iters_per_ep,
    )
    # EMA momentum: cosine ramp from base (e.g. 0.996) → 1.0
    total_iters  = args.epochs * iters_per_ep
    ema_schedule = 1.0 - (1.0 - args.ema_momentum_base) * (
        np.cos(np.pi * np.arange(total_iters) / total_iters) * 0.5 + 0.5
    )   # shape (total_iters,)

    # ── Resume ───────────────────────────────────────────────────────
    start_epoch = args.start_epoch
    if getattr(args, "resume", "") and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=args.device)
        model.student_enc.load_state_dict(ckpt["student_enc"])
        model.teacher_enc.load_state_dict(ckpt["teacher_enc"])
        model.student_head.load_state_dict(ckpt["student_head"])
        if "teacher_head" in ckpt:
            model.teacher_head.load_state_dict(ckpt["teacher_head"])
        if "loss_fn" in ckpt:
            model.loss_fn.load_state_dict(ckpt["loss_fn"])
        if "scaler" in ckpt and ckpt["scaler"] is not None and args.amp:
            scaler.load_state_dict(ckpt["scaler"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0)
        logger.info(f"Resumed from {args.resume} (epoch {start_epoch})")

    # ── Training loop ────────────────────────────────────────────────
    os.makedirs(args.save_path, exist_ok=True)
    for epoch in range(start_epoch, args.epochs):

        # Curriculum: update spectral crop difficulty
        k_min, k_max = _compute_curriculum_k(
            epoch,
            args.k_min_init,  args.k_max_init,
            args.k_min_final, args.k_max_final,
            curriculum_start_epoch = getattr(args, "curriculum_start", args.warmup_epochs),
            curriculum_end_epoch   = getattr(args, "curriculum_end",   args.epochs),
        )
        model.spectral_crop.set_k_range(k_min, k_max)

        # F8: Smooth curriculum transition (mixing probability ramp)
        curriculum_progress = max(0.0, (epoch - args.warmup_epochs)) / max(
            args.epochs - args.warmup_epochs, 1)
        mix_prob = min(1.0, curriculum_progress)
        model.spectral_crop.set_mix_prob(mix_prob)
        if epoch % 10 == 0:
            logger.info(f"[Curriculum] epoch {epoch}: mix_prob={mix_prob:.2f}")

        avg_loss = train_one_epoch_spectral_dino(
            epoch, model, loader, optimizer, scaler,
            lr_schedule, wd_schedule, ema_schedule, args, logger,
        )

        if (epoch + 1) % args.save_freq == 0 or (epoch + 1) == args.epochs:
            state = {
                "epoch":       epoch + 1,
                "student_enc": model.student_enc.state_dict(),
                "teacher_enc": model.teacher_enc.state_dict(),
                "student_head":model.student_head.state_dict(),
                "teacher_head":model.teacher_head.state_dict(),
                "loss_fn":     model.loss_fn.state_dict(),
                "scaler":      scaler.state_dict() if args.amp else None,
                "optimizer":   optimizer.state_dict(),
                "loss":        avg_loss,
                "args":        vars(args),
            }
            ckpt_path = os.path.join(args.save_path, f"epoch_{epoch + 1}.pth")
            torch.save(state, ckpt_path)
            logger.info(f"Checkpoint saved → {ckpt_path}")
