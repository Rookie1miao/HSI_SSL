#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""Entry point for Spectral-DINO HSI pretraining.

Usage (from project root)::

    # Default: ViT-Small, 251 bands, 50%→30% spectral crop curriculum
    python scripts/pretrain_spectral_dino_hsi.py --amp

    # Full run with VICReg variance penalty
    python scripts/pretrain_spectral_dino_hsi.py \\
        --file_list ./dataset/Qingpu_HSI_unsup.txt \\
        --in_channels 251  --img_size 64  --patch_size 8 \\
        --arch small \\
        --k_min_init 126  --k_max_init 201 \\
        --k_min_final 75  --k_max_final 126 \\
        --vicreg_weight 1.0 \\
        --epochs 200  --batch_size 16  --amp

What this learns
────────────────
The student must reconstruct the teacher's full-spectral representation
from only a random spectral subset.  This forces the encoder to learn
physically grounded spectral correlations (e.g. red-edge slope ↔ NIR
plateau for vegetation), which are exactly the discriminative cues needed
to distinguish crop species with very few labelled ground-truth points.
"""

import argparse
import importlib
import logging
import os
import random
import sys

# Prevent Windows Sysmem Fallback (VRAM fragmentation)
# Note: expandable_segments is removed because it is not supported on some Windows PyTorch builds.


import numpy as np
import torch
import torch.backends.cudnn as cudnn

# ── Package resolution (handles HSI_ssl vs hsi_ssl dir name) ───────────────
_here      = os.path.dirname(os.path.abspath(__file__))
_proj_root = os.path.dirname(os.path.dirname(_here))
sys.path.insert(0, _proj_root)

_pkg_name = None
for _e in os.listdir(_proj_root):
    if _e.lower() == "hsi_ssl" and os.path.isdir(os.path.join(_proj_root, _e)):
        _pkg_name = _e
        break
if _pkg_name is None:
    raise RuntimeError("Cannot find hsi_ssl package.  Run: pip install -e .")

_eng = importlib.import_module(f"{_pkg_name}.engine.spectral_dino_pretrain")
build_and_train_spectral_dino = _eng.build_and_train_spectral_dino


# ────────────────────────────────────────────────────────────────────────────
# Argument parser
# ────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Spectral-DINO HSI Pretraining",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Data ──────────────────────────────────────────────────────────
    p.add_argument("--file_list",    default="./dataset/Qingpu_HSI_unsup.txt")
    p.add_argument("--in_channels",  type=int, default=251,
                   help="Total number of spectral bands (N).")
    p.add_argument("--img_size",     type=int, default=64,
                   help="Spatial size of the patch fed to the model.")
    p.add_argument("--source_patch", type=int, default=512,
                   help="Larger random sub-patch extracted from raw scene.")
    p.add_argument("--multiplier",   type=int, default=20,
                   help="Virtual dataset multiplier (each scene × multiplier).")
    p.add_argument("--num_workers",  type=int, default=16)
    p.add_argument("--no_spectral_aug", action="store_true",
                   help="Disable light spectral jitter/noise augmentation.")

    # ── Model ─────────────────────────────────────────────────────────
    p.add_argument("--arch",        default="small", choices=["tiny","small","base"],
                   help="SpectralViT size (tiny=192d, small=384d, base=768d).")
    p.add_argument("--patch_size",  type=int, default=8,
                   help="Spatial patch size in pixels.")
    p.add_argument("--proj_hidden", type=int, default=2048,
                   help="Projection head hidden dim.")
    p.add_argument("--proj_out",    type=int, default=4096,
                   help="Projection head output dim (DINO prototype space).")
    p.add_argument("--n_student_crops", type=int, default=2,
                   help="Number of independent spectral crops per sample per step.")
    p.add_argument("--use_spatial_crop", action="store_true",
                   help="Enable true iBOT/DINO spatial multi-crop mode (requires MultiCrop dataset setup).")

    # ── Spectral crop curriculum ───────────────────────────────────────
    p.add_argument("--k_min_init",  type=int, default=126,
                   help="Initial minimum kept bands (≈50%% of N=251).")
    p.add_argument("--k_max_init",  type=int, default=201,
                   help="Initial maximum kept bands (≈80%%).")
    p.add_argument("--k_min_final", type=int, default=75,
                   help="Final minimum kept bands after curriculum (≈30%%).")
    p.add_argument("--k_max_final", type=int, default=126,
                   help="Final maximum kept bands after curriculum (≈50%%).")
    p.add_argument("--curriculum_start", type=int, default=None,
                   help="Epoch to begin k reduction (default=warmup_epochs).")
    p.add_argument("--curriculum_end",   type=int, default=None,
                   help="Epoch at which k reaches final values (default=epochs).")

    # ── DINO loss & collapse prevention ───────────────────────────────
    p.add_argument("--student_temp",          type=float, default=0.1)
    p.add_argument("--teacher_temp",          type=float, default=0.07)
    p.add_argument("--warmup_teacher_temp",   type=float, default=0.04)
    p.add_argument("--warmup_teacher_epochs", type=int,   default=30)
    p.add_argument("--center_momentum",       type=float, default=0.99,
                   help="EMA momentum for teacher centering (higher=more stable).")
    p.add_argument("--vicreg_weight",  type=float, default=0.0,
                   help="Weight for VICReg variance penalty. 0=disabled, try 1.0.")
    p.add_argument("--koleo_weight",   type=float, default=0.0,
                   help="Weight for KoLeo uniform-spread loss. 0=disabled, try 0.1.")
    p.add_argument("--mask_ratio_min", type=float, default=0.1,
                   help="iBOT minimum spatial mask ratio.")
    p.add_argument("--mask_ratio_max", type=float, default=0.5,
                   help="iBOT maximum spatial mask ratio.")
    p.add_argument("--teacher_k_ratio", type=float, default=1.0,
                   help="1.0. do not change this parameter")
    p.add_argument("--freeze_last_layer_epochs", type=int, default=1,
                   help="Freeze last_layer gradients for this many epochs.")

    # ── EMA teacher ────────────────────────────────────────────────────
    p.add_argument("--ema_momentum_base",  type=float, default=0.996,
                   help="Starting EMA momentum (cosine-ramped to 1.0).")

    # ── Optimisation ──────────────────────────────────────────────────
    p.add_argument("--epochs",           type=int,   default=200)
    p.add_argument("--start_epoch",      type=int,   default=0)
    p.add_argument("--warmup_epochs",    type=int,   default=10)
    p.add_argument("--batch_size",       type=int,   default=8)
    p.add_argument("--base_lr",          type=float, default=5e-4,
                   help="Base LR (auto-scaled by batch_size/256).")
    p.add_argument("--min_lr",           type=float, default=1e-6)
    p.add_argument("--weight_decay",     type=float, default=0.04)
    p.add_argument("--weight_decay_end", type=float, default=0.4)
    p.add_argument("--clip_grad",        type=float, default=3.0)
    p.add_argument("--amp",              action="store_true", default=True)

    # ── I/O ───────────────────────────────────────────────────────────
    p.add_argument("--resume",     default="")
    p.add_argument("--save_path",  default="./checkpoints/spectral_dino_hsi")
    p.add_argument("--save_freq",  type=int, default=10)
    p.add_argument("--print_freq", type=int, default=10)
    p.add_argument("--seed",       type=int, default=2022)
    p.add_argument("--device",     default="cuda")

    return p.parse_args()


# ────────────────────────────────────────────────────────────────────────────
# Logging
# ────────────────────────────────────────────────────────────────────────────

def setup_logging(save_path: str) -> logging.Logger:
    os.makedirs(save_path, exist_ok=True)
    fmt = "%(asctime)s  %(message)s"
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=fmt)
    fh = logging.FileHandler(os.path.join(save_path, "spectral_dino_log.txt"))
    fh.setFormatter(logging.Formatter(fmt))
    logging.getLogger().addHandler(fh)
    return logging.getLogger()


# ────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Derived fields
    args.spectral_aug = not args.no_spectral_aug

    # Fill curriculum defaults that depend on other args
    if args.curriculum_start is None:
        args.curriculum_start = args.warmup_epochs
    if args.curriculum_end is None:
        args.curriculum_end = args.epochs

    # Auto LR scaling (DINO convention)
    args.lr = args.base_lr * args.batch_size / 256

    # Mask ratio tuple
    args.mask_ratio = (args.mask_ratio_min, args.mask_ratio_max)

    if not torch.cuda.is_available():
        args.device = "cpu"
        args.amp    = False

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        cudnn.benchmark = True

    logger = setup_logging(args.save_path)
    logger.info("=" * 72)
    logger.info("Spectral-DINO HSI Pretraining")
    logger.info("=" * 72)
    logger.info(f"args = {args}")

    build_and_train_spectral_dino(args, logger)


if __name__ == "__main__":
    main()
