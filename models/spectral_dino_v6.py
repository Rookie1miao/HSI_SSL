"""Spatio-Spectral DINO+iBOT v6 for Hyperspectral Imagery.

Fixes over v3 (based on CVPR-level review):
  F1. Teacher always sees 100% bands (no stochastic crop).
  F2. Wavelength-conditioned patch embedding (FiLM) instead of band-agnostic Conv2d.
  F3. Explicit [CLS] token to decouple CLS-loss and patch-loss gradients.
  F4. Register state carried across spectral→spatial attention phases.
  F5. Position-conditioned SpectralAttentionPool query.
  F6. VICReg on pre-L2-norm head output (not backbone).
  F7. bfloat16 guard for wavelength PE computation.
  F8. Smooth curriculum transition (mixing probability, not hard switch).
  F9. Extra health metrics: patch rank, T-S cosine similarity.
"""

import math, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ..losses.masking import random_block_masking
except ImportError:
    from losses.masking import random_block_masking

# ── Wavelength PE ──────────────────────────────────────────────────────────

def build_wavelength_pe(wavelengths_nm: np.ndarray, dim: int) -> torch.Tensor:
    """Always computed in float32 for precision (F7)."""
    N = len(wavelengths_nm)
    wl = torch.tensor(wavelengths_nm, dtype=torch.float32)
    wl = (wl - wl.min()) / (wl.max() - wl.min() + 1e-8)
    pe = torch.zeros(N, dim)
    pos = wl.unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[:dim // 2])
    return pe


# ── Spectral Crop ─────────────────────────────────────────────────────────

class InstanceSpectralCrop:
    def __init__(self, n_bands, k_min, k_max):
        self.n_bands = n_bands
        self.k_min = k_min
        self.k_max = k_max
        self.mix_prob = 0.0  # F8: smooth transition

    def set_k_range(self, k_min, k_max):
        self.k_min = max(1, k_min)
        self.k_max = min(self.n_bands, k_max)

    def set_mix_prob(self, p):
        """F8: smooth curriculum. p=0 → all contiguous, p=1 → all mixed."""
        self.mix_prob = max(0.0, min(1.0, p))

    def __call__(self, x_list, k_min_override=None, k_max_override=None):
        B = x_list[0].shape[0]
        device = x_list[0].device
        crops_list = [[] for _ in range(len(x_list))]
        band_ids_list = []
        kmin = k_min_override if k_min_override is not None else self.k_min
        kmax = k_max_override if k_max_override is not None else self.k_max

        for b in range(B):
            k = np.random.randint(kmin, kmax + 1)
            k = min(k, self.n_bands)
            if np.random.rand() < self.mix_prob:
                ids = np.random.choice(self.n_bands, k, replace=False)
                ids.sort()
                b_ids = torch.tensor(ids, dtype=torch.long, device=device)
            else:
                start = np.random.randint(0, self.n_bands - k + 1)
                b_ids = torch.arange(start, start + k, dtype=torch.long, device=device)
            band_ids_list.append(b_ids)
            for v, x in enumerate(x_list):
                crops_list[v].append(x[b, b_ids])
        return crops_list, band_ids_list


# ── Core Blocks ───────────────────────────────────────────────────────────

class SpectralAttentionPool(nn.Module):
    """F5: Position-conditioned query for per-location spectral aggregation."""
    def __init__(self, dim, n_patches):
        super().__init__()
        self.query_proj = nn.Linear(dim, dim)
        self.scale = dim ** -0.5

    def forward(self, x, pad_mask=None, spatial_pe=None):
        # x: (B, K, S, D), spatial_pe: (1, S, D)
        if spatial_pe is not None:
            q = self.query_proj(spatial_pe).unsqueeze(1)  # (1, 1, S, D)
        else:
            q = self.query_proj(x.mean(dim=1, keepdim=True))  # fallback
        attn = (q * x).sum(dim=-1) * self.scale  # (B, K, S)
        if pad_mask is not None:
            attn = attn.masked_fill(pad_mask.unsqueeze(-1), float('-inf'))
        attn = F.softmax(attn, dim=1)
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
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.drop if self.training else 0.0)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class FactorizedBlock(nn.Module):
    """F4: Register state carried across spectral→spatial phases."""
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
            self.reg_bridge = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim), nn.Dropout(drop),
        )

    def forward(self, x, pad_mask=None):
        B, K, S, D = x.shape
        NR = self.num_registers

        # ── SPECTRAL ATTENTION ──
        x_se = x.transpose(1, 2).reshape(B * S, K, D)
        x_se_norm = self.norm1_se(x_se)
        if NR > 0:
            r = self.registers.expand(B * S, -1, -1, -1).reshape(B * S, NR, D)
            x_se_norm = torch.cat([r, x_se_norm], dim=1)
        if pad_mask is not None:
            pm = pad_mask.unsqueeze(1).expand(B, S, K).reshape(B * S, K)
            if NR > 0:
                pm = torch.cat([torch.zeros(B * S, NR, dtype=torch.bool, device=x.device), pm], dim=1)
            attn_mask = (~pm).unsqueeze(1).unsqueeze(2)
        else:
            attn_mask = None
        x_se_out = self.attn_se(x_se_norm, attn_mask)

        # F4: extract post-spectral register state for spatial phase
        if NR > 0:
            reg_post_se = x_se_out[:, :NR]  # (B*S, NR, D) — carries spectral context
            x_se_out = x_se_out[:, NR:]
        x_se_out = x_se_out.reshape(B, S, K, D).transpose(1, 2)
        if pad_mask is not None:
            x_se_out = x_se_out * (~pad_mask).view(B, K, 1, 1).float()
        x = x + x_se_out

        # ── SPATIAL ATTENTION ──
        x_sp = x.reshape(B * K, S, D)
        x_sp_norm = self.norm1_sp(x_sp)
        if NR > 0:
            # F4: bridge spectral register state into spatial phase
            reg_bridged = self.reg_bridge(reg_post_se)  # (B*S, NR, D)
            # Average over S to get (B, NR, D), then expand for B*K
            reg_spatial = reg_bridged.reshape(B, S, NR, D).mean(dim=1)  # (B, NR, D)
            reg_spatial = reg_spatial.unsqueeze(1).expand(B, K, NR, D).reshape(B * K, NR, D)
            x_sp_norm = torch.cat([reg_spatial, x_sp_norm], dim=1)
        x_sp_out = self.attn_sp(x_sp_norm)
        if NR > 0:
            x_sp_out = x_sp_out[:, NR:]
        x_sp_out = x_sp_out.reshape(B, K, S, D)
        if pad_mask is not None:
            x_sp_out = x_sp_out * (~pad_mask).view(B, K, 1, 1).float()
        x = x + x_sp_out

        # ── MLP ──
        if pad_mask is not None:
            mf = (~pad_mask).view(B, K, 1, 1).float()
            x = x + self.mlp(self.norm2(x) * mf) * mf
        else:
            x = x + self.mlp(self.norm2(x))
        return x


# ── Encoder ───────────────────────────────────────────────────────────────

ARCH_CFG = {
    "tiny":  dict(dim=192, depth=12, heads=3),
    "small": dict(dim=384, depth=12, heads=6),
    "base":  dict(dim=768, depth=12, heads=12),
}

class SpatioSpectralViT(nn.Module):
    """F2: Wavelength-conditioned embedding. F3: Explicit CLS token."""
    def __init__(self, arch="small", n_bands=251, patch_size=8,
                 img_size=64, wavelengths_nm=None, num_registers=4):
        super().__init__()
        cfg = ARCH_CFG[arch]
        dim, depth, heads = cfg["dim"], cfg["depth"], cfg["heads"]
        self.embed_dim = dim
        self.patch_size = patch_size
        self.img_size = img_size

        # F2: wavelength-conditioned patch embedding via FiLM
        self.patch_embed = nn.Conv2d(1, dim, kernel_size=patch_size, stride=patch_size)
        self.wl_film_gamma = nn.Linear(dim, dim)
        self.wl_film_beta = nn.Linear(dim, dim)

        wl = wavelengths_nm if wavelengths_nm is not None else np.linspace(400, 2500, n_bands)
        self.register_buffer("wavelength_pe", build_wavelength_pe(wl, dim))

        n_patches = (img_size // patch_size) ** 2
        self.spatial_pe = nn.Parameter(torch.zeros(1, n_patches, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, dim))

        # F3: explicit CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))

        self.blocks = nn.ModuleList(
            [FactorizedBlock(dim, heads, num_registers=num_registers) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.spectral_pool = SpectralAttentionPool(dim, n_patches)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.spatial_pe, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, band_indices, pad_mask=None, spatial_mask=None):
        """
        Returns:
            cls_feat: (B, D) — CLS token output (decoupled from patches)
            patch_feat: (B, S, D) — spatial patch features
        """
        B, K, H, W = x.shape
        D = self.embed_dim

        # F7: force float32 for PE lookup regardless of AMP
        with torch.amp.autocast('cuda', enabled=False):
            wl_pe = torch.stack([self.wavelength_pe[band_indices[b]] for b in range(B)])

        # Patchify + FiLM conditioning (F2)
        x_flat = x.reshape(B * K, 1, H, W)
        patches = self.patch_embed(x_flat).flatten(2).transpose(1, 2)  # (B*K, S, D)
        S = patches.shape[1]
        tokens = patches.reshape(B, K, S, D)

        # FiLM: modulate patch features with wavelength info
        gamma = self.wl_film_gamma(wl_pe).unsqueeze(2)  # (B, K, 1, D)
        beta = self.wl_film_beta(wl_pe).unsqueeze(2)
        tokens = tokens * (1 + gamma) + beta

        # Spatial PE
        sp_pe = self.spatial_pe[:, :S, :].reshape(1, 1, S, D)
        tokens = tokens + sp_pe

        # iBOT masking
        if spatial_mask is not None:
            mt = self.mask_token.expand(B, K, S, D)
            sm = spatial_mask.reshape(B, 1, S, 1).expand(B, K, S, D)
            tokens = torch.where(sm, mt, tokens)

        # Factorized blocks with gradient checkpointing
        for blk in self.blocks:
            if self.training and torch.is_grad_enabled():
                tokens = torch.utils.checkpoint.checkpoint(blk, tokens, pad_mask, use_reentrant=False)
            else:
                tokens = blk(tokens, pad_mask)
        tokens = self.norm(tokens)

        # Spectral pooling: (B, K, S, D) → (B, S, D)
        patch_feat = self.spectral_pool(tokens, pad_mask, self.spatial_pe[:, :S, :])

        # F3: CLS via explicit token attending to patch features
        cls_tok = self.cls_token.expand(B, 1, D)
        # Cross-attention: CLS queries patches
        cls_feat = cls_tok + F.scaled_dot_product_attention(
            cls_tok.unsqueeze(1), patch_feat.unsqueeze(1), patch_feat.unsqueeze(1)
        ).squeeze(1)
        cls_feat = cls_feat.squeeze(1)  # (B, D)

        return cls_feat, patch_feat


# ── Projection Head ───────────────────────────────────────────────────────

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

    def forward(self, x, return_pre_norm=False):
        """F6: optionally return pre-L2-norm features for VICReg."""
        h = self.mlp(x)
        proj = self.last_layer(h)
        normed = F.normalize(proj, dim=-1, p=2)
        if return_pre_norm:
            return normed, proj
        return normed


# ── Loss ──────────────────────────────────────────────────────────────────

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

    def forward(self, s_cls_list, s_patch_list, t_cls_list, t_patch_list, masks_list=None):
        loss_cls, loss_patch = 0., 0.
        n_cls, n_patch = 0, 0
        for i, (t_cls, t_patch) in enumerate(zip(t_cls_list, t_patch_list)):
            t_cls_prob = F.softmax((t_cls - self.center_cls) / self.ttemp, dim=-1).detach()
            t_patch_prob = F.softmax((t_patch - self.center_patch) / self.ttemp, dim=-1).detach()
            for j, (s_cls, s_patch) in enumerate(zip(s_cls_list, s_patch_list)):
                if i == j:
                    continue
                loss_cls += -(t_cls_prob * F.log_softmax(s_cls / self.stemp, dim=-1)).sum(-1).mean()
                n_cls += 1
                if s_patch.shape[1] != t_patch.shape[1]:
                    continue
                if masks_list is not None and masks_list[j] is not None:
                    mask = masks_list[j]
                    if mask.any():
                        loss_patch += -(t_patch_prob[mask] * F.log_softmax(
                            s_patch[mask] / self.stemp, dim=-1)).sum(-1).mean()
                        n_patch += 1
                else:
                    loss_patch += -(t_patch_prob * F.log_softmax(
                        s_patch / self.stemp, dim=-1)).sum(-1).mean()
                    n_patch += 1
        loss_cls = loss_cls / max(n_cls, 1)
        loss_patch = loss_patch / max(n_patch, 1) if n_patch > 0 else torch.tensor(0.0, device=s_cls_list[0].device)
        self._update_center(torch.cat(t_cls_list), torch.cat(t_patch_list))
        return {"loss": loss_cls + loss_patch, "loss_cls": loss_cls, "loss_patch": loss_patch}

    @torch.no_grad()
    def _update_center(self, t_cls, t_patch):
        self.center_cls = self.center_cls * self.center_m + t_cls.mean(0, keepdim=True) * (1 - self.center_m)
        self.center_patch = self.center_patch * self.center_m + t_patch.mean((0, 1), keepdim=True) * (1 - self.center_m)


# ── Model Wrapper ─────────────────────────────────────────────────────────

def _ema(student, teacher, m):
    with torch.no_grad():
        for ps, pt in zip(student.parameters(), teacher.parameters()):
            pt.data.mul_(m).add_((1 - m) * ps.data)

class SpectralDINOModelV6(nn.Module):
    def __init__(self, arch="small", n_bands=251, patch_size=8, img_size=64,
                 wavelengths_nm=None, proj_hidden=2048, proj_out=4096,
                 k_min=126, k_max=201, use_spatial_crop=False,
                 teacher_temp_warmup=0.04, teacher_temp=0.07,
                 warmup_teacher_epochs=30, iters_per_epoch=1,
                 mask_ratio=(0.1, 0.5), teacher_k_ratio=1.0):
        super().__init__()
        self.n_bands = n_bands
        self.mask_ratio = mask_ratio
        self.use_spatial_crop = use_spatial_crop

        # F1: Teacher always sees ALL bands
        self.teacher_k_min = n_bands
        self.teacher_k_max = n_bands

        self.spectral_crop = InstanceSpectralCrop(n_bands, k_min, k_max)
        self.student_enc = SpatioSpectralViT(arch, n_bands, patch_size, img_size, wavelengths_nm)
        self.teacher_enc = copy.deepcopy(self.student_enc)
        self.student_head = iBOTHead(self.student_enc.embed_dim, proj_hidden, proj_out)
        self.teacher_head = copy.deepcopy(self.student_head)
        for p in self.teacher_enc.parameters():
            p.requires_grad = False
        for p in self.teacher_head.parameters():
            p.requires_grad = False
        self.loss_fn = SpatioSpectral_iBOT_Loss(
            proj_out, teacher_temp_warmup=teacher_temp_warmup,
            teacher_temp_final=teacher_temp,
            warmup_iters=warmup_teacher_epochs * iters_per_epoch)
        self._grid_h = img_size // patch_size
        self._grid_w = img_size // patch_size

    @torch.no_grad()
    def update_teacher(self, momentum):
        _ema(self.student_enc, self.teacher_enc, momentum)
        _ema(self.student_head, self.teacher_head, momentum)

    def _pad_and_forward(self, enc, head, crops_list, band_ids_list, spatial_mask=None):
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
        cls_bb, patch_bb = enc(x_pad, b_ids_pad, pad_mask, spatial_mask)
        # F6: get pre-norm features for VICReg
        cls_head, cls_pre_norm = head(cls_bb, return_pre_norm=True)
        patch_head = head(patch_bb)
        return cls_bb, patch_bb, cls_head, patch_head, cls_pre_norm

    def forward(self, x, band_ids=None, epoch=None):
        B, N = x.shape[0], x.shape[1]
        device = x.device
        if band_ids is None:
            band_ids = torch.arange(N, device=device).unsqueeze(0).expand(B, N)

        # F1: Teacher sees ALL bands (no crop, no mask, no grad)
        with torch.no_grad():
            t_crops, t_bids = self.spectral_crop(
                [x, x], k_min_override=self.teacher_k_min, k_max_override=self.teacher_k_max)
            t_cls_list, t_patch_list = [], []
            for v in range(2):
                _, _, tc_h, tp_h, _ = self._pad_and_forward(
                    self.teacher_enc, self.teacher_head, t_crops[v], t_bids)
                t_cls_list.append(tc_h)
                t_patch_list.append(tp_h)

        # Student: spectral crop + iBOT masking
        s_crops, s_bids = self.spectral_crop([x, x])
        masks = random_block_masking(
            B, (self._grid_h, self._grid_w), mask_ratio=self.mask_ratio, device=device)

        s_cls_list, s_patch_list, s_cls_bb_list, s_pre_norm_list = [], [], [], []
        masks_list = []
        for v in range(2):
            sc_bb, _, sc_h, sp_h, sc_pre = self._pad_and_forward(
                self.student_enc, self.student_head, s_crops[v], s_bids, spatial_mask=masks)
            s_cls_list.append(sc_h)
            s_patch_list.append(sp_h)
            s_cls_bb_list.append(sc_bb)
            s_pre_norm_list.append(sc_pre)
            masks_list.append(masks)

        losses = self.loss_fn(s_cls_list, s_patch_list, t_cls_list, t_patch_list, masks_list)

        # F6: VICReg on pre-L2-norm head output (not backbone, not normalized)
        loss_vicreg = torch.tensor(0.0, device=device)
        for sc_pre in s_pre_norm_list:
            std = sc_pre.std(dim=0)
            loss_vicreg = loss_vicreg + F.relu(1.0 - std).mean()
        losses["loss_vicreg"] = loss_vicreg / max(len(s_pre_norm_list), 1)

        # F9: Teacher-Student cosine similarity for health monitoring
        with torch.no_grad():
            ts_cos = F.cosine_similarity(
                t_cls_list[0].detach(), s_cls_list[0].detach(), dim=-1).mean()
        losses["ts_cosine"] = ts_cos
        losses["s_cls_bb_list"] = s_cls_bb_list
        losses["s_cls_list"] = s_cls_list
        losses["t_cls_list"] = t_cls_list
        # F9: expose patch features for patch-rank monitoring
        losses["s_patch_list"] = s_patch_list
        return losses


def build_spectral_dino_v6(**kwargs):
    return SpectralDINOModelV6(**kwargs)
