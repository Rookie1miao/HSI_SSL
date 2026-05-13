# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""Smoke test for the full DINO pipeline on a tiny random HSI image.

Runs entirely on CPU, no external data needed. Exercises:
- HSIMultiCropTransform
- HSISSLDataset (with in-memory fake file list)
- HSIViT backbone + DINOHead + MultiCropWrapper
- DINOLoss + iBOTLoss + KoLeoLoss
- One optimizer step
"""

import os
import sys
import tempfile
import importlib

import numpy as np
import torch


def _resolve_pkg():
    """Resolve the hsi_ssl package regardless of directory name case.

    Returns the actual package name to use in importlib.import_module().
    """
    here = os.path.dirname(os.path.abspath(__file__))
    pkg_dir = os.path.dirname(here)                  # e.g. l:\HSI_PROJECT\HSI_ssl
    proj_root = os.path.dirname(pkg_dir)              # e.g. l:\HSI_PROJECT
    sys.path.insert(0, proj_root)

    # Try standard import first (works after pip install -e .)
    try:
        importlib.import_module("hsi_ssl")
        return "hsi_ssl"
    except ModuleNotFoundError:
        pass

    # Detect actual directory name (handles HSI_ssl vs hsi_ssl case)
    for entry in os.listdir(proj_root):
        if entry.lower() == "hsi_ssl" and os.path.isdir(os.path.join(proj_root, entry)):
            return entry

    raise RuntimeError(
        "Cannot find hsi_ssl package. "
        "Ensure you are running from the project directory."
    )


def _import_attrs(module_path, *names):
    """Import a module and return a tuple of named attributes."""
    mod = importlib.import_module(module_path)
    return tuple(getattr(mod, n) for n in names)


def main():
    pkg = _resolve_pkg()

    HSISSLDataset, _collate_multicrop = _import_attrs(
        f"{pkg}.data.hsi_ssl_dataset", "HSISSLDataset", "_collate_multicrop")
    HSIMultiCropTransform = _import_attrs(
        f"{pkg}.data.transforms", "HSIMultiCropTransform")[0]
    hsi_vit_small, DINOHead, MultiCropWrapper = _import_attrs(
        f"{pkg}.models", "hsi_vit_small", "DINOHead", "MultiCropWrapper")
    DINOLoss, iBOTLoss, KoLeoLoss, random_block_masking = _import_attrs(
        f"{pkg}.losses", "DINOLoss", "iBOTLoss", "KoLeoLoss", "random_block_masking")
    build_teacher, ema_update, build_param_groups = _import_attrs(
        f"{pkg}.engine.pretrain", "build_teacher", "ema_update", "build_param_groups")

    # ---- fake data -----------------------------------------------------
    C, H, W = 16, 160, 160  # small C/H/W for CPU
    tmpdir = tempfile.mkdtemp()
    fake_paths = []
    for i in range(2):
        arr = np.random.randn(H, W, C).astype(np.float32)
        p = os.path.join(tmpdir, f"fake_{i}.npy")
        np.save(p, arr)
        fake_paths.append(p)

    transform = HSIMultiCropTransform(
        global_size=64, local_size=32, n_local=2,
    )
    ds = HSISSLDataset(
        file_list=fake_paths,
        patch_size=128,
        pad_size=16,
        multiplier=1,
        transform=transform,
    )
    loader = torch.utils.data.DataLoader(
        ds, batch_size=2, shuffle=False, num_workers=0, collate_fn=_collate_multicrop,
    )
    views = next(iter(loader))
    print("views shapes:", [tuple(v.shape) for v in views])

    # ---- model ---------------------------------------------------------
    def _make():
        bb = hsi_vit_small(in_channels=C, img_size=64, patch_size=16, num_register_tokens=2)
        h = DINOHead(in_dim=bb.embed_dim, out_dim=1024)
        ph = DINOHead(in_dim=bb.embed_dim, out_dim=512)
        return MultiCropWrapper(bb, h, ph)

    student = _make()
    teacher = build_teacher(student_factory_fn=_make, student=student)

    # ---- losses --------------------------------------------------------
    dino = DINOLoss(out_dim=1024, n_global_views=2,
                    teacher_temp_final=0.04, teacher_temp_warmup=0.07, warmup_iters=10)
    ibot = iBOTLoss(out_dim=512)
    koleo = KoLeoLoss()

    # masks (B, N) for each global
    Hp = Wp = 64 // 16
    masks = [random_block_masking(views[0].shape[0], (Hp, Wp)) for _ in range(2)]

    # Bug 1 fix: teacher also receives masks
    with torch.no_grad():
        t_out = teacher(views[:2], n_global=2, return_patch_tokens=True, masks=masks)
    s_out = student(views, n_global=2, return_patch_tokens=True, masks=masks)

    # Bug 4 fix: step teacher temp before computing loss
    dino.step_teacher_temp(0)

    loss_dino = dino(s_out["cls"], t_out["cls"])
    loss_ibot = ibot(s_out["patch_tokens"], t_out["patch_tokens"], masks)
    # Bug 2 fix: KoLeo uses all global view backbone CLSes concatenated
    cls_for_koleo = torch.cat(s_out["backbone_cls"][:2], dim=0)
    loss_koleo = koleo(cls_for_koleo)
    loss = loss_dino + 1.0 * loss_ibot + 0.1 * loss_koleo
    print(f"loss_dino={float(loss_dino):.4f} loss_ibot={float(loss_ibot):.4f} loss_koleo={float(loss_koleo):.4f} total={float(loss):.4f}")

    params = build_param_groups(student, weight_decay=0.04)
    opt = torch.optim.AdamW(params, lr=1e-4)
    opt.zero_grad()
    loss.backward()
    opt.step()

    # teacher EMA
    ema_update(student, teacher, momentum=0.996)

    # second step to ensure loss is finite
    masks2 = [random_block_masking(views[0].shape[0], (Hp, Wp)) for _ in range(2)]
    s_out2 = student(views, n_global=2, return_patch_tokens=True, masks=masks2)
    with torch.no_grad():
        t_out2 = teacher(views[:2], n_global=2, return_patch_tokens=True, masks=masks2)
    dino.step_teacher_temp(1)
    loss2 = dino(s_out2["cls"], t_out2["cls"])
    print(f"after 1 step, loss_dino={float(loss2):.4f}")
    assert torch.isfinite(loss2), "loss became non-finite"
    print("smoke test passed.")


if __name__ == "__main__":
    main()
