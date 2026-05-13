# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""DINO projection head: MLP -> l2-norm -> weight-normed linear classifier."""

import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F

# weight_norm remains at torch.nn.utils for stable attribute access (weight_g, weight_v)
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=UserWarning, message=".*weight_norm is deprecated.*")
    from torch.nn.utils import weight_norm


class DINOHead(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        hidden_dim=2048,
        bottleneck_dim=256,
        nlayers=3,
        use_bn=False,
        norm_last_layer=True,
    ):
        super().__init__()
        nlayers = max(nlayers, 1)
        if nlayers == 1:
            self.mlp = nn.Linear(in_dim, bottleneck_dim)
        else:
            layers = [nn.Linear(in_dim, hidden_dim)]
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.GELU())
            for _ in range(nlayers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if use_bn:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_dim, bottleneck_dim))
            self.mlp = nn.Sequential(*layers)

        self.apply(self._init_weights)
        self.last_layer = weight_norm(nn.Linear(bottleneck_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1.0)
        if norm_last_layer:
            self.last_layer.weight_g.requires_grad = False

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # x may be (B, D) or (B, N, D); flatten tokens to 2D for BN compatibility
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.reshape(-1, orig_shape[-1])
        x = self.mlp(x)
        x = F.normalize(x, dim=-1, p=2)
        x = self.last_layer(x)
        if len(orig_shape) == 3:
            x = x.reshape(orig_shape[0], orig_shape[1], -1)
        return x
