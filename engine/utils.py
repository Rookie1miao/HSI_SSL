# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""Minimal self-contained utilities (lifted from utils/utils.py to avoid
PatchOut dependency)."""
import os
import shutil

import torch


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(1, self.count)


def save_checkpoint(state, is_best, save_path):
    epoch = state["epoch"]
    file_path = os.path.join(save_path, f"epoch_{epoch}.pth")
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    torch.save(state, file_path)
    if is_best:
        best_path = os.path.join(save_path, "model_best.pth.tar")
        shutil.copyfile(file_path, best_path)


def load_pretrained_model(model, pretrained_dict):
    """Partial load (safe for weight_norm)."""
    model_dict = model.state_dict()
    pretrained_dict = {k.replace("_orig_mod.", ""): v for k, v in pretrained_dict.items()}
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    return model
