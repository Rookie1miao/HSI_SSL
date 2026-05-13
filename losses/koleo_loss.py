# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""KoLeo regularizer (DINOv2 / DINOv3).

Encourages uniform spread of batch embeddings on the hypersphere by maximizing
the log-distance to each sample's nearest neighbour.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class KoLeoLoss(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        """x : (B, D).  Returns scalar loss."""
        x = F.normalize(x, dim=-1, p=2)
        # pairwise distances (squared)
        dots = x @ x.t()  # (B, B), range [-1, 1]
        # avoid picking self as NN
        dots = dots - 2 * torch.eye(x.size(0), device=x.device)
        nn_dots, _ = dots.max(dim=-1)
        # angular distance = 2(1 - cos)
        dist = (2.0 * (1.0 - nn_dots)).clamp_min(self.eps)
        loss = -torch.log(dist + self.eps).mean()
        return loss
