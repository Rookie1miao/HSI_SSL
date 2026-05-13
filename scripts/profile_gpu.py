# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""GPU Profiling script for DINOv3 HSI.

This script runs a few iterations of the training loop using torch.profiler
to monitor operator execution times, memory usage, and GPU utilization.
It will print a table of the top time-consuming operations and save a trace
file that can be viewed in TensorBoard or Edge/Chrome tracing.

Usage:
    python scripts/profile_gpu.py
    tensorboard --logdir=./profiler_logs
"""

import os
import sys
import torch
from torch.profiler import profile, record_function, ProfilerActivity
import importlib

# Ensure modules can be imported
_here = os.path.dirname(os.path.abspath(__file__))
_proj_root = os.path.dirname(_here)
_parent = os.path.dirname(_proj_root)
sys.path.insert(0, _parent)

_pkg_name = os.path.basename(_proj_root)

data_mod = importlib.import_module(f"{_pkg_name}.data")
build_ssl_dataset = data_mod.build_ssl_dataset

data_hsi_ssl_mod = importlib.import_module(f"{_pkg_name}.data.hsi_ssl_dataset")
_collate_multicrop = data_hsi_ssl_mod._collate_multicrop

models_mod = importlib.import_module(f"{_pkg_name}.models")
hsi_vit_small = models_mod.hsi_vit_small
DINOHead = models_mod.DINOHead
MultiCropWrapper = models_mod.MultiCropWrapper

losses_mod = importlib.import_module(f"{_pkg_name}.losses")
DINOLoss = losses_mod.DINOLoss
iBOTLoss = losses_mod.iBOTLoss
KoLeoLoss = losses_mod.KoLeoLoss
random_block_masking = losses_mod.random_block_masking

engine_mod = importlib.import_module(f"{_pkg_name}.engine.pretrain")
build_teacher = engine_mod.build_teacher
build_param_groups = engine_mod.build_param_groups
_assert_token_grid = engine_mod._assert_token_grid

def profile_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type != "cuda":
        print("Warning: Profiling on CPU. GPU metrics will not be available.")

    # Simulation Config (matches your typical run)
    batch_size = 8
    num_workers = 4
    amp = True
    in_channels = 251
    global_size = 224
    local_size = 96
    n_global = 2
    n_local = 6
    patch_size = 16

    print("Setting up dataset and models...")
    dataset = build_ssl_dataset(
        file_list="./dataset/Qingpu_HSI_unsup.txt",
        patch_size=512,
        global_size=global_size,
        local_size=local_size,
        n_local=n_local,
        multiplier=1,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(num_workers > 0),
        drop_last=True,
        collate_fn=_collate_multicrop,
    )

    def _build_wrapper():
        backbone = hsi_vit_small(
            in_channels=in_channels,
            img_size=global_size,
            patch_size=patch_size,
            num_register_tokens=4,
        )
        head_ = DINOHead(in_dim=backbone.embed_dim, out_dim=65536)
        patch_head_ = DINOHead(in_dim=backbone.embed_dim, out_dim=8192)
        return MultiCropWrapper(backbone, head_, patch_head_)

    student = _build_wrapper().to(device)
    teacher = build_teacher(
        student_factory_fn=lambda: _build_wrapper().to(device),
        student=student,
    )

    dino_loss = DINOLoss(out_dim=65536, n_global_views=n_global).to(device)
    ibot_loss = iBOTLoss(8192).to(device)
    koleo_loss = KoLeoLoss().to(device)

    params = build_param_groups(student, 0.04)
    optimizer = torch.optim.AdamW(params, lr=5e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    student.train()
    teacher.eval()

    print("\nStarting profiler (warmup: 1 step, active profiling: 3 steps)...")
    
    # Configure PyTorch Profiler
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler('./profiler_logs'),
        record_shapes=True,
        profile_memory=True,
        with_stack=True
    ) as prof:
        
        for it, views in enumerate(loader):
            if it >= 5:  # wait(1) + warmup(1) + active(3) = 5 steps total
                break
                
            print(f"Executing step {it}...")
            
            with record_function("01_data_transfer"):
                views = [v.to(device, non_blocking=True) for v in views]
                globals_only = views[: n_global]

            with record_function("02_mask_generation"):
                Hp, Wp = _assert_token_grid(globals_only, student.backbone.patch_size)
                B = globals_only[0].shape[0]
                masks = [
                    random_block_masking(B, (Hp, Wp), [0.1, 0.5], device=device)
                    for _ in globals_only
                ]

            with record_function("03_forward_pass"):
                with torch.cuda.amp.autocast(enabled=amp):
                    with torch.no_grad():
                        t_out = teacher(globals_only, n_global=n_global, return_patch_tokens=True, masks=masks)
                    s_out = student(views, n_global=n_global, return_patch_tokens=True, masks=masks)

            with record_function("04_compute_loss"):
                with torch.cuda.amp.autocast(enabled=amp):
                    loss_dino = dino_loss(s_out["cls"], t_out["cls"])
                    loss_ibot = ibot_loss(s_out["patch_tokens"], t_out["patch_tokens"], masks)
                    cls_for_koleo = torch.cat(s_out["backbone_cls"][: n_global], dim=0)
                    loss_koleo = koleo_loss(cls_for_koleo)
                    loss = loss_dino + loss_ibot + 0.1 * loss_koleo

            with record_function("05_backward_pass"):
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0)
                scaler.step(optimizer)
                scaler.update()

            prof.step()

    print("\n" + "="*50)
    print("PROFILING COMPLETE")
    print("="*50)
    
    # Print summary sorting by CUDA time
    print("\nTop 15 operations by CUDA Time:")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
    
    # Print summary sorting by CPU time
    print("\nTop 15 operations by CPU Time:")
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))
    
    print("\n" + "-"*50)
    print("Detailed trace saved to: ./profiler_logs")
    print("To view the graphical timeline, run:")
    print("  tensorboard --logdir=./profiler_logs")
    print("Then open http://localhost:6006 in your browser and click the 'PROFILE' tab.")
    print("-"*50)


if __name__ == "__main__":
    profile_model()
