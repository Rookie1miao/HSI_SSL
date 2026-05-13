# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""DINOv3-style pretraining loop for HSI ViT.

Responsibilities:
- build student/teacher (teacher is EMA of student, no grad)
- per-iter: multi-crop forward, DINO CLS loss, optional iBOT patch loss,
  optional KoLeo regularizer
- lr/wd/teacher-momentum/teacher-temp cosine schedules
- AMP + gradient clipping
- checkpointing via utils.utils.save_checkpoint
"""

import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .utils import AverageMeter, save_checkpoint
from .schedulers import cosine_scheduler
from ..losses import DINOLoss, iBOTLoss, KoLeoLoss, random_block_masking


# -------------------------------- helpers -----------------------------------


def build_teacher(student_factory_fn=None, student=None):
    """Build a teacher that is a structural clone of the student.

    To avoid the torch.nn.utils.weight_norm + deepcopy incompatibility we
    ALWAYS require a factory function.  The shallow-copy fallback has been
    removed because it caused the teacher and student to share parameter
    objects, making `requires_grad = False` affect the student as well.
    """
    assert student is not None, "student must be provided"
    assert student_factory_fn is not None, (
        "student_factory_fn is required. Pass a callable that builds a fresh "
        "MultiCropWrapper with the same architecture as the student."
    )
    teacher = student_factory_fn()
    teacher.load_state_dict(student.state_dict(), strict=True)
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()
    return teacher


@torch.no_grad()
def ema_update(student, teacher, momentum):
    for ps, pt in zip(student.parameters(), teacher.parameters()):
        pt.data.mul_(momentum).add_(ps.data, alpha=1.0 - momentum)


def _assert_token_grid(views, patch_size):
    # all global views must have the same spatial size
    s = views[0].shape[-1]
    assert all(v.shape[-1] == s for v in views), "global views must have equal size"
    g = s // patch_size
    return g, g


# ------------------------------- main loop ----------------------------------


def train_one_epoch(
    epoch,
    student,
    teacher,
    dino_loss,
    ibot_loss,
    koleo_loss,
    loader,
    optimizer,
    scaler,
    lr_schedule,
    wd_schedule,
    mom_schedule,
    args,
    logger,
):
    student.train()
    teacher.eval()
    meter = AverageMeter()
    iters_per_ep = len(loader)
    t0 = time.time()

    for it, views in enumerate(loader):
        global_it = epoch * iters_per_ep + it

        # -- schedule ---------------------------------------------------------
        for i, pg in enumerate(optimizer.param_groups):
            pg["lr"] = lr_schedule[global_it]
            if pg.get("weight_decay", 0) > 0:
                pg["weight_decay"] = wd_schedule[global_it]

        # -- teacher temp warmup (Bug 4 fix) ----------------------------------
        dino_loss.step_teacher_temp(global_it)

        # -- to device --------------------------------------------------------
        # Fix Bug 5: keep inputs as float32; let autocast manage precision
        # internally.  Manually casting to float16 here would reduce the
        # numerical precision of early layers (PatchEmbed conv).
        views = [v.to(args.device, non_blocking=True) for v in views]
        globals_only = views[: args.n_global]

        # -- masks (iBOT) -----------------------------------------------------
        use_ibot = args.ibot_weight > 0
        masks = None
        if use_ibot:
            Hp, Wp = _assert_token_grid(globals_only, student.backbone.patch_size)
            B = globals_only[0].shape[0]
            masks = [
                random_block_masking(B, (Hp, Wp), args.mask_ratio, device=args.device)
                for _ in globals_only
            ]

        # -- forward ----------------------------------------------------------
        with torch.cuda.amp.autocast(enabled=args.amp):
            # Bug 1 fix: teacher also receives masks (DINOv3 style).
            # Both teacher and student see the same masked views; student's
            # masked tokens are replaced by mask_token, teacher's as well.
            # The iBOT loss then supervises student at masked positions using
            # teacher's output (which has access only to masked context too).
            with torch.no_grad():
                t_out = teacher(
                    globals_only,
                    n_global=args.n_global,
                    return_patch_tokens=use_ibot,
                    masks=masks,               # <-- Bug 1 fix
                )
            s_out = student(
                views,
                n_global=args.n_global,
                return_patch_tokens=use_ibot,
                masks=masks,
            )

            # DINO CLS loss
            loss_dino = dino_loss(s_out["cls"], t_out["cls"])
            loss = loss_dino
            logs = {"loss_dino": float(loss_dino.detach())}

            # iBOT patch loss (global views, masked positions only)
            if use_ibot:
                s_patch = s_out["patch_tokens"]   # list of V_g (B, N, D)
                t_patch = t_out["patch_tokens"]
                loss_ibot = ibot_loss(s_patch, t_patch, masks)
                loss = loss + args.ibot_weight * loss_ibot
                logs["loss_ibot"] = float(loss_ibot.detach())

            # KoLeo on student backbone CLS — Bug 2 fix: use ALL global views
            if args.koleo_weight > 0:
                # Concatenate CLS embeddings across all global views so that the
                # nearest-neighbour repulsion acts on a larger, more diverse set.
                cls_for_koleo = torch.cat(
                    s_out["backbone_cls"][: args.n_global], dim=0
                )
                loss_koleo = koleo_loss(cls_for_koleo)
                loss = loss + args.koleo_weight * loss_koleo
                logs["loss_koleo"] = float(loss_koleo.detach())

        # -- backward ---------------------------------------------------------
        optimizer.zero_grad(set_to_none=True)
        if args.amp:
            scaler.scale(loss).backward()

            # freeze last-layer gradients in epoch 0 (standard DINO trick)
            if epoch < 1:
                for n, p in student.head.last_layer.named_parameters():
                    if p.grad is not None:
                        p.grad.zero_()
                if hasattr(student, "patch_head") and student.patch_head is not None:
                    for n, p in student.patch_head.last_layer.named_parameters():
                        if p.grad is not None:
                            p.grad.zero_()

            if args.clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()

            if epoch < 1:
                for n, p in student.head.last_layer.named_parameters():
                    if p.grad is not None:
                        p.grad.zero_()
                if hasattr(student, "patch_head") and student.patch_head is not None:
                    for n, p in student.patch_head.last_layer.named_parameters():
                        if p.grad is not None:
                            p.grad.zero_()

            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip_grad)
            optimizer.step()

        # -- EMA teacher ------------------------------------------------------
        ema_update(student, teacher, mom_schedule[global_it])

        meter.update(float(loss.detach()), globals_only[0].size(0))

        if (it % args.print_freq) == 0:
            logger.info(
                f"Epoch[{epoch}] it[{it:04d}/{iters_per_ep}] "
                f"loss={meter.avg:.4f} lr={optimizer.param_groups[0]['lr']:.2e} "
                f"mom={mom_schedule[global_it]:.4f} "
                f"t_temp={dino_loss.teacher_temp:.4f} "
                + " ".join(f"{k}={v:.3f}" for k, v in logs.items())
            )

        # Release computation graph before DataLoader prefetches next batch
        del views, globals_only, s_out, t_out, loss, loss_dino
        if use_ibot:
            del s_patch, t_patch, loss_ibot, masks
        if args.koleo_weight > 0:
            del loss_koleo, cls_for_koleo

    logger.info(f"Epoch[{epoch}] done  avg_loss={meter.avg:.4f}  time={time.time() - t0:.1f}s")
    return meter.avg


# --------------------------- param group helpers ----------------------------


def build_param_groups(model, weight_decay):
    """No weight-decay on biases, LayerNorm, and position embeddings / cls / register tokens."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            p.ndim <= 1
            or n.endswith(".bias")
            or "pos_embed" in n
            or "cls_token" in n
            or "register_tokens" in n
            or "mask_token" in n
        ):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


# ----------------------------- build & run ---------------------------------


def build_and_train(args, logger):
    from ..data import build_ssl_dataset
    from ..data.hsi_ssl_dataset import _collate_multicrop
    from ..models import hsi_vit_small, hsi_vit_base, DINOHead, MultiCropWrapper

    # ---- dataset --------------------------------------------------------
    dataset = build_ssl_dataset(
        file_list=args.file_list,
        patch_size=args.source_patch,
        global_size=args.global_size,
        local_size=args.local_size,
        n_local=args.n_local,
        multiplier=args.multiplier,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(args.num_workers > 0),   # pin_memory only helps with async workers
        drop_last=True,
        collate_fn=_collate_multicrop,
        persistent_workers=(args.num_workers > 0),  # avoid worker re-spawn overhead
    )

    # ---- model ----------------------------------------------------------
    factory = {"vit_small": hsi_vit_small, "vit_base": hsi_vit_base}[args.arch]

    def _build_wrapper():
        backbone = factory(
            in_channels=args.in_channels,
            img_size=args.global_size,
            patch_size=args.patch_size,
            num_register_tokens=args.num_registers,
        )
        head_ = DINOHead(
            in_dim=backbone.embed_dim,
            out_dim=args.out_dim,
            hidden_dim=2048, bottleneck_dim=256, nlayers=3,
        )
        patch_head_ = None
        if args.ibot_weight > 0:
            patch_head_ = DINOHead(
                in_dim=backbone.embed_dim,
                out_dim=args.patch_out_dim,
                hidden_dim=2048, bottleneck_dim=256, nlayers=3,
            )
        return MultiCropWrapper(backbone, head_, patch_head_)

    student = _build_wrapper().to(args.device)
    # Fix Bug 6: always use factory fn; shallow-copy fallback removed.
    teacher = build_teacher(
        student_factory_fn=lambda: _build_wrapper().to(args.device),
        student=student,
    )

    # ---- losses ---------------------------------------------------------
    iters_per_ep = len(loader)
    warmup_iters = args.warmup_epochs * iters_per_ep

    dino_loss = DINOLoss(
        out_dim=args.out_dim,
        n_global_views=args.n_global,
        teacher_temp_final=args.teacher_temp,
        teacher_temp_warmup=args.teacher_temp_warmup,
        warmup_iters=warmup_iters,
    ).to(args.device)

    ibot_loss = iBOTLoss(args.patch_out_dim).to(args.device) if args.ibot_weight > 0 else None
    koleo_loss = KoLeoLoss().to(args.device) if args.koleo_weight > 0 else None

    # ---- optimizer ------------------------------------------------------
    params = build_param_groups(student, args.weight_decay)
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95))
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    # ---- schedules ------------------------------------------------------
    lr_schedule = cosine_scheduler(
        args.lr, args.min_lr, args.epochs, iters_per_ep, warmup_epochs=args.warmup_epochs
    )
    wd_schedule = cosine_scheduler(
        args.weight_decay, args.weight_decay_end, args.epochs, iters_per_ep
    )
    mom_schedule = cosine_scheduler(
        args.teacher_momentum, 1.0, args.epochs, iters_per_ep
    )

    # ---- train ----------------------------------------------------------
    os.makedirs(args.save_path, exist_ok=True)
    for epoch in range(args.start_epoch, args.epochs):
        avg = train_one_epoch(
            epoch, student, teacher,
            dino_loss, ibot_loss, koleo_loss,
            loader, optimizer, scaler,
            lr_schedule, wd_schedule, mom_schedule,
            args, logger,
        )

        if (epoch + 1) % args.save_freq == 0 or (epoch + 1) == args.epochs:
            state = {
                "epoch": epoch + 1,
                "net": student.state_dict(),
                "teacher": teacher.state_dict(),
                "optimizer": optimizer.state_dict(),
                "prec1": avg,
                "seed": args.seed,
            }
            save_checkpoint(state, is_best=False, save_path=args.save_path)
