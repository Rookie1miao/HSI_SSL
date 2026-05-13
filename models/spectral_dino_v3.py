# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""Spatio-Spectral DINO + iBOT for Hyperspectral Imagery.

Architecture
────────────
1. Factorized attention: spectral-first, then spatial.
2. Shared register bank across both attention stages.
3. Learnable spectral attention pooling (replaces mean pooling).
4. No CLS token inside attention blocks — CLS is derived via spatial mean
   pooling after spectral pooling.
5. iBOT-style masked patch prediction with learnable mask_token.
6. Teacher receives larger spectral crops; student receives smaller ones.
"""

import math
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ..losses.masking import random_block_masking
except ImportError:
    from losses.masking import random_block_masking


# ──────────────────────────────────────────────────────────────────────────
# 1. Wavelength PE & Spectral Crop
# ──────────────────────────────────────────────────────────────────────────

def build_wavelength_pe(wavelengths_nm: np.ndarray, dim: int) -> torch.Tensor:
    N = len(wavelengths_nm)
    wl = torch.tensor(wavelengths_nm, dtype=torch.float32)
    wl = (wl - wl.min()) / (wl.max() - wl.min() + 1e-8)
    pe = torch.zeros(N, dim)
    pos = wl.unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[:dim // 2])
    return pe


class InstanceSpectralCrop:
    """Variable-length spectral cropping with curriculum support."""

    def __init__(self, n_bands: int, k_min: int, k_max: int):
        self.n_bands = n_bands
        self.k_min = k_min
        self.k_max = k_max
        self.strategy = "contiguous"

    def set_k_range(self, k_min, k_max):
        self.k_min = max(1, k_min)
        self.k_max = min(self.n_bands, k_max)

    def set_strategy(self, strategy):
        self.strategy = strategy

    def __call__(self, x_list: list, k_min_override=None, k_max_override=None):
        """Crop spectral bands for each sample independently.

        Args:
            x_list: list of tensors, each (B, N, H, W)
            k_min_override/k_max_override: optional overrides for teacher crops
        Returns:
            crops_list: crops_list[view_idx] = list of B tensors (k_b, H, W)
            band_ids_list: list of B tensors (k_b,)
        """
        B = x_list[0].shape[0]
        device = x_list[0].device
        crops_list = [[] for _ in range(len(x_list))]
        band_ids_list = []

        kmin = k_min_override if k_min_override is not None else self.k_min
        kmax = k_max_override if k_max_override is not None else self.k_max

        for b in range(B):
            k = np.random.randint(kmin, kmax + 1)
            k = min(k, self.n_bands)
            if self.strategy == "mixed" and np.random.rand() > 0.5:
                b_ids_np = np.random.choice(self.n_bands, k, replace=False)
                b_ids_np.sort()
                b_ids = torch.tensor(b_ids_np, dtype=torch.long, device=device)
            else:
                start = np.random.randint(0, self.n_bands - k + 1)
                b_ids = torch.arange(start, start + k, dtype=torch.long, device=device)
            band_ids_list.append(b_ids)
            for v_idx, x in enumerate(x_list):
                crops_list[v_idx].append(x[b, b_ids])

        return crops_list, band_ids_list


# ──────────────────────────────────────────────────────────────────────────
# 2. Core Blocks
# ──────────────────────────────────────────────────────────────────────────

class SpectralAttentionPool(nn.Module):
    """Learnable attention pooling across the spectral (K) dimension."""

    def __init__(self, dim):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, 1, dim) * 0.02)

    def forward(self, x, pad_mask=None):
        # x: (B, K, S, D) → (B, S, D)
        attn = (self.query * x).sum(dim=-1)  # (B, K, S)
        if pad_mask is not None:
            attn = attn.masked_fill(pad_mask.unsqueeze(-1), float('-inf'))
        attn = F.softmax(attn, dim=1)  # softmax over K
        return (attn.unsqueeze(-1) * x).sum(dim=1)  # (B, S, D)


class _SDPAttention(nn.Module):
    def __init__(self, dim, heads, drop=0.):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.drop = drop

    def forward(self, x, attn_mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.drop if self.training else 0.0
        )
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class FactorizedBlock(nn.Module):
    """Spectral-first factorized block with shared registers."""

    def __init__(self, dim, heads, mlp_ratio=4., drop=0., num_registers=4):
        super().__init__()
        self.num_registers = num_registers

        self.norm1_se = nn.LayerNorm(dim)
        self.attn_se = _SDPAttention(dim, heads, drop)

        self.norm1_sp = nn.LayerNorm(dim)
        self.attn_sp = _SDPAttention(dim, heads, drop)

        if num_registers > 0:
            self.registers = nn.Parameter(torch.zeros(1, 1, num_registers, dim))
            nn.init.trunc_normal_(self.registers, std=0.02)

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim), nn.Dropout(drop),
        )

    def forward(self, x, pad_mask=None):
        # x: (B, K, S, D)
        B, K, S, D = x.shape

        # ── 1. SPECTRAL ATTENTION ──
        x_se = x.transpose(1, 2).reshape(B * S, K, D)
        x_se_norm = self.norm1_se(x_se)

        if self.num_registers > 0:
            r = self.registers.expand(B * S, -1, -1, -1).reshape(B * S, self.num_registers, D)
            x_se_norm = torch.cat([r, x_se_norm], dim=1)

        if pad_mask is not None:
            pm = pad_mask.unsqueeze(1).expand(B, S, K).reshape(B * S, K)
            if self.num_registers > 0:
                pm_reg = torch.zeros(B * S, self.num_registers, dtype=torch.bool, device=x.device)
                pm = torch.cat([pm_reg, pm], dim=1)
            attn_mask = (~pm).unsqueeze(1).unsqueeze(2)
        else:
            attn_mask = None

        x_se_out = self.attn_se(x_se_norm, attn_mask)
        if self.num_registers > 0:
            x_se_out = x_se_out[:, self.num_registers:]

        x_se_out = x_se_out.reshape(B, S, K, D).transpose(1, 2)
        if pad_mask is not None:
            x_se_out = x_se_out * (~pad_mask).view(B, K, 1, 1).float()
        x = x + x_se_out

        # ── 2. SPATIAL ATTENTION ──
        x_sp = x.reshape(B * K, S, D)
        x_sp_norm = self.norm1_sp(x_sp)

        if self.num_registers > 0:
            r = self.registers.expand(B * K, -1, -1, -1).reshape(B * K, self.num_registers, D)
            x_sp_norm = torch.cat([r, x_sp_norm], dim=1)

        x_sp_out = self.attn_sp(x_sp_norm)
        if self.num_registers > 0:
            x_sp_out = x_sp_out[:, self.num_registers:]

        x_sp_out = x_sp_out.reshape(B, K, S, D)
        if pad_mask is not None:
            x_sp_out = x_sp_out * (~pad_mask).view(B, K, 1, 1).float()
        x = x + x_sp_out

        # ── 3. MLP (masked input to avoid pad token leakage) ──
        if pad_mask is not None:
            mf = (~pad_mask).view(B, K, 1, 1).float()
            x = x + self.mlp(self.norm2(x) * mf) * mf
        else:
            x = x + self.mlp(self.norm2(x))

        return x


# ──────────────────────────────────────────────────────────────────────────
# 3. Encoder
# ──────────────────────────────────────────────────────────────────────────

ARCH_CFG = {
    "tiny":  dict(dim=192, depth=12, heads=3),
    "small": dict(dim=384, depth=12, heads=6),
    "base":  dict(dim=768, depth=12, heads=12),
}


class SpatioSpectralViT(nn.Module):
    """Factorized ViT for HSI. No CLS token inside blocks."""

    def __init__(self, arch="small", n_bands=251, patch_size=8,
                 img_size=64, wavelengths_nm=None, num_registers=4):
        super().__init__()
        cfg = ARCH_CFG[arch]
        dim, depth, heads = cfg["dim"], cfg["depth"], cfg["heads"]
        self.embed_dim = dim
        self.patch_size = patch_size
        self.img_size = img_size

        self.patch_embed = nn.Conv2d(1, dim, kernel_size=patch_size, stride=patch_size)

        wl = wavelengths_nm if wavelengths_nm is not None else np.linspace(400, 2500, n_bands)
        self.register_buffer("wavelength_pe", build_wavelength_pe(wl, dim))

        n_patches = (img_size // patch_size) ** 2
        self.spatial_pe = nn.Parameter(torch.zeros(1, n_patches, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, dim))

        self.blocks = nn.ModuleList(
            [FactorizedBlock(dim, heads, num_registers=num_registers) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.spectral_pool = SpectralAttentionPool(dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.spatial_pe, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, band_indices, pad_mask=None, spatial_mask=None):
        """
        Args:
            x: (B, K, H, W)
            band_indices: (B, K) long
            pad_mask: (B, K) bool, True = padded band
            spatial_mask: (B, S) bool, True = masked patch (iBOT)
        Returns:
            cls_feat: (B, D) — backbone CLS (mean over spatial)
            patch_feat: (B, S, D) — backbone patch features
        """
        B, K, H, W = x.shape
        D = self.embed_dim

        # Patchify each band independently
        x_flat = x.reshape(B * K, 1, H, W)
        patches = self.patch_embed(x_flat).flatten(2).transpose(1, 2)  # (B*K, S, D)
        S = patches.shape[1]
        tokens = patches.reshape(B, K, S, D)

        # Add positional encodings
        sp_pe = self.spatial_pe[:, :S, :].reshape(1, 1, S, D)
        wl_pe = torch.stack([self.wavelength_pe[band_indices[b]] for b in range(B)])
        wl_pe = wl_pe.unsqueeze(2)  # (B, K, 1, D)
        tokens = tokens + sp_pe + wl_pe

        # iBOT masking: replace masked spatial positions with mask_token
        if spatial_mask is not None:
            mt = self.mask_token.expand(B, K, S, D)
            sm = spatial_mask.reshape(B, 1, S, 1).expand(B, K, S, D)
            tokens = torch.where(sm, mt, tokens)

        # Attention blocks (no CLS token) — use gradient checkpointing
        for blk in self.blocks:
            if self.training and torch.is_grad_enabled():
                tokens = torch.utils.checkpoint.checkpoint(
                    blk, tokens, pad_mask, use_reentrant=False)
            else:
                tokens = blk(tokens, pad_mask)
        tokens = self.norm(tokens)

        # Spectral pooling: (B, K, S, D) → (B, S, D)
        patch_feat = self.spectral_pool(tokens, pad_mask)

        # CLS: mean pool over spatial patches
        cls_feat = patch_feat.mean(dim=1)  # (B, D)

        return cls_feat, patch_feat


# ──────────────────────────────────────────────────────────────────────────
# 4. Projection Head
# ──────────────────────────────────────────────────────────────────────────

class iBOTHead(nn.Module):
    def __init__(self, in_dim=384, hidden_dim=2048, out_dim=4096):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
        )
        self.last_layer = nn.Linear(hidden_dim, out_dim, bias=False)
        nn.utils.parametrizations.weight_norm(self.last_layer)
        for p in self.last_layer.parametrizations.weight:
            if hasattr(p, 'weight_g'):
                p.weight_g.requires_grad = False

    def forward(self, x):
        x = self.mlp(x)
        x = self.last_layer(x)
        x = F.normalize(x, dim=-1, p=2)
        return x


# ──────────────────────────────────────────────────────────────────────────
# 5. Loss (DINO CLS + iBOT masked patch)
# ──────────────────────────────────────────────────────────────────────────

class SpatioSpectral_iBOT_Loss(nn.Module):
    def __init__(self, out_dim, student_temp=0.1,
                 teacher_temp_final=0.07, teacher_temp_warmup=0.04,
                 warmup_iters=30, center_m=0.99):
        super().__init__()
        self.stemp = student_temp
        self.ttemp = teacher_temp_warmup
        self.teacher_temp_final = teacher_temp_final
        self.teacher_temp_warmup = teacher_temp_warmup
        self.warmup_iters = max(1, warmup_iters)
        self.center_m = center_m
        self.register_buffer("center_cls", torch.zeros(1, out_dim))
        self.register_buffer("center_patch", torch.zeros(1, out_dim))

    def step_teacher_temp(self, global_iter):
        if global_iter >= self.warmup_iters:
            self.ttemp = self.teacher_temp_final
        else:
            frac = global_iter / self.warmup_iters
            self.ttemp = self.teacher_temp_warmup + frac * (
                self.teacher_temp_final - self.teacher_temp_warmup)

    def forward(self, s_cls_list, s_patch_list, t_cls_list, t_patch_list,
                masks_list=None):
        """
        Args:
            s_cls_list: list of (B, D_out) student CLS head outputs
            s_patch_list: list of (B, S, D_out) student patch head outputs
            t_cls_list: list of (B, D_out) teacher CLS head outputs
            t_patch_list: list of (B, S, D_out) teacher patch head outputs
            masks_list: list of (B, S) bool or None. True = masked position.
        """
        loss_cls = 0.
        loss_patch = 0.
        n_cls, n_patch = 0, 0

        for i, (t_cls, t_patch) in enumerate(zip(t_cls_list, t_patch_list)):
            t_cls_prob = F.softmax(
                (t_cls - self.center_cls) / self.ttemp, dim=-1
            ).detach()
            t_patch_prob = F.softmax(
                (t_patch - self.center_patch) / self.ttemp, dim=-1
            ).detach()

            for j, (s_cls, s_patch) in enumerate(zip(s_cls_list, s_patch_list)):
                if i == j:
                    continue

                # CLS loss (standard DINO)
                loss_cls += -(t_cls_prob * F.log_softmax(
                    s_cls / self.stemp, dim=-1)).sum(-1).mean()
                n_cls += 1

                # Patch loss (iBOT: only at masked positions)
                if s_patch.shape[1] != t_patch.shape[1]:
                    continue

                if masks_list is not None and masks_list[j] is not None:
                    mask = masks_list[j]  # (B, S) bool
                    if mask.any():
                        s_masked = s_patch[mask]       # (M, D_out)
                        t_masked = t_patch_prob[mask]   # (M, D_out)
                        l = -(t_masked * F.log_softmax(
                            s_masked / self.stemp, dim=-1)).sum(-1).mean()
                        loss_patch += l
                        n_patch += 1
                else:
                    # No mask: dense distillation fallback
                    l = -(t_patch_prob * F.log_softmax(
                        s_patch / self.stemp, dim=-1)).sum(-1).mean()
                    loss_patch += l
                    n_patch += 1

        loss_cls = loss_cls / max(n_cls, 1)
        loss_patch = (loss_patch / max(n_patch, 1)
                      if n_patch > 0
                      else torch.tensor(0.0, device=s_cls_list[0].device))

        t_cls_all = torch.cat(t_cls_list)
        t_patch_all = torch.cat(t_patch_list)
        self._update_center(t_cls_all, t_patch_all)

        return {
            "loss": loss_cls + loss_patch,
            "loss_cls": loss_cls,
            "loss_patch": loss_patch,
        }

    @torch.no_grad()
    def _update_center(self, t_cls, t_patch):
        self.center_cls = (self.center_cls * self.center_m
                           + t_cls.mean(dim=0, keepdim=True) * (1 - self.center_m))
        self.center_patch = (self.center_patch * self.center_m
                             + t_patch.mean(dim=(0, 1), keepdim=True) * (1 - self.center_m))


# ──────────────────────────────────────────────────────────────────────────
# 6. Model Wrapper
# ──────────────────────────────────────────────────────────────────────────

def _ema(student, teacher, m):
    with torch.no_grad():
        for ps, pt in zip(student.parameters(), teacher.parameters()):
            pt.data.mul_(m).add_((1 - m) * ps.data)


class SpectralDINOModelV3(nn.Module):
    def __init__(self, arch="small", n_bands=251, patch_size=8, img_size=64,
                 wavelengths_nm=None, proj_hidden=2048, proj_out=4096,
                 k_min=126, k_max=201, use_spatial_crop=False,
                 teacher_temp_warmup=0.04, teacher_temp=0.07,
                 warmup_teacher_epochs=30, iters_per_epoch=1,
                 mask_ratio=(0.1, 0.5),
                 teacher_k_ratio=0.9):
        super().__init__()
        self.use_spatial_crop = use_spatial_crop
        self.n_bands = n_bands
        self.mask_ratio = mask_ratio
        # Teacher sees at least teacher_k_ratio of bands
        self.teacher_k_min = max(k_max, int(n_bands * teacher_k_ratio))
        self.teacher_k_max = n_bands

        self.spectral_crop = InstanceSpectralCrop(n_bands, k_min, k_max)

        self.student_enc = SpatioSpectralViT(
            arch, n_bands, patch_size, img_size=img_size,
            wavelengths_nm=wavelengths_nm)
        self.teacher_enc = copy.deepcopy(self.student_enc)
        self.student_head = iBOTHead(self.student_enc.embed_dim, proj_hidden, proj_out)
        self.teacher_head = copy.deepcopy(self.student_head)

        for p in self.teacher_enc.parameters():
            p.requires_grad = False
        for p in self.teacher_head.parameters():
            p.requires_grad = False

        self.loss_fn = SpatioSpectral_iBOT_Loss(
            proj_out,
            teacher_temp_warmup=teacher_temp_warmup,
            teacher_temp_final=teacher_temp,
            warmup_iters=warmup_teacher_epochs * iters_per_epoch,
        )

        self._grid_h = img_size // patch_size
        self._grid_w = img_size // patch_size

    @torch.no_grad()
    def update_teacher(self, momentum):
        _ema(self.student_enc, self.teacher_enc, momentum)
        _ema(self.student_head, self.teacher_head, momentum)

    def _pad_and_forward(self, enc, head, crops_list, band_ids_list,
                         spatial_mask=None):
        """Pad variable-length spectral crops and run encoder+head."""
        B = len(crops_list)
        K_max = max(c.shape[0] for c in crops_list)
        _, H, W = crops_list[0].shape
        device = crops_list[0].device

        x_pad = torch.zeros(B, K_max, H, W, device=device)
        b_ids_pad = torch.zeros(B, K_max, dtype=torch.long, device=device)
        pad_mask = torch.ones(B, K_max, dtype=torch.bool, device=device)

        for b in range(B):
            k = crops_list[b].shape[0]
            x_pad[b, :k] = crops_list[b]
            b_ids_pad[b, :k] = band_ids_list[b]
            pad_mask[b, :k] = False

        # Cast to model dtype
        if next(enc.parameters()).dtype == torch.float16:
            x_pad = x_pad.half()

        cls_bb, patch_bb = enc(x_pad, b_ids_pad, pad_mask, spatial_mask)
        cls_head = head(cls_bb)
        patch_head = head(patch_bb)
        return cls_bb, patch_bb, cls_head, patch_head

    def forward(self, x, band_ids=None, epoch=None):
        """
        Args:
            x: (B, N, H, W) full-band HSI patch
            band_ids: (B, N) long, original band indices
            epoch: current epoch (unused, kept for API compat)
        Returns:
            dict with losses, backbone features for KoLeo/VICReg
        """
        B, N = x.shape[0], x.shape[1]
        device = x.device

        if band_ids is None:
            band_ids = torch.arange(N, device=device).unsqueeze(0).expand(B, N)

        # ── Teacher: larger spectral crops (no masking, no grad) ──
        with torch.no_grad():
            t_crops, t_bids = self.spectral_crop(
                [x, x],
                k_min_override=self.teacher_k_min,
                k_max_override=self.teacher_k_max,
            )
            t_cls_list, t_patch_list = [], []
            t_cls_bb_list = []
            for v in range(2):
                _, _, tc_h, tp_h = self._pad_and_forward(
                    self.teacher_enc, self.teacher_head,
                    t_crops[v], t_bids)
                t_cls_list.append(tc_h)
                t_patch_list.append(tp_h)

        # ── Student: smaller spectral crops + iBOT masking ──
        s_crops, s_bids = self.spectral_crop([x, x])

        # Generate iBOT spatial masks (shared across views)
        masks = random_block_masking(
            B, (self._grid_h, self._grid_w),
            mask_ratio=self.mask_ratio, device=device,
        )  # (B, S) bool

        s_cls_list, s_patch_list = [], []
        s_cls_bb_list = []
        masks_list = []
        for v in range(2):
            sc_bb, sp_bb, sc_h, sp_h = self._pad_and_forward(
                self.student_enc, self.student_head,
                s_crops[v], s_bids,
                spatial_mask=masks,
            )
            s_cls_list.append(sc_h)
            s_patch_list.append(sp_h)
            s_cls_bb_list.append(sc_bb)
            masks_list.append(masks)

        # ── Losses ──
        losses = self.loss_fn(
            s_cls_list, s_patch_list,
            t_cls_list, t_patch_list,
            masks_list=masks_list,
        )

        # VICReg variance on backbone features (pre-head, pre-normalization)
        loss_vicreg = torch.tensor(0.0, device=device)
        for sc_bb in s_cls_bb_list:
            std = sc_bb.std(dim=0)
            loss_vicreg = loss_vicreg + F.relu(1.0 - std).mean()
        loss_vicreg = loss_vicreg / max(len(s_cls_bb_list), 1)
        losses["loss_vicreg"] = loss_vicreg

        # Expose backbone CLS for KoLeo (applied in engine)
        losses["s_cls_bb_list"] = s_cls_bb_list
        # Expose head outputs for health monitoring
        losses["s_cls_list"] = s_cls_list
        losses["t_cls_list"] = t_cls_list

        return losses


def build_spectral_dino_v3(**kwargs):
    return SpectralDINOModelV3(**kwargs)
