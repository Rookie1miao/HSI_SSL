# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""iBOT patch-level distillation loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class iBOTLoss(nn.Module):
    def __init__(
        self,
        out_dim,
        student_temp=0.1,
        teacher_temp=0.04,
        center_momentum=0.9,
    ):
        super().__init__()
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self, student_patch_list, teacher_patch_list, mask_list):
        """
        Each list has V_g tensors.
        student_patch : (B, N, D)
        teacher_patch : (B, N, D)
        mask          : (B, N) bool, True = masked (student must predict here)

        NOTE: teacher_patch is produced from the same masked view as student
        (DINOv3 style). We update the center ONLY from unmasked positions so
        that mask_token embeddings do not corrupt the EMA center.
        """
        total_loss = 0.0
        n_terms = 0
        # Accumulate unmasked teacher tokens across all global views for center EMA
        unmasked_teacher_tokens = []

        for s_p, t_p, m in zip(student_patch_list, teacher_patch_list, mask_list):
            # center + softmax teacher
            t = F.softmax((t_p - self.center) / self.teacher_temp, dim=-1).detach()
            s = F.log_softmax(s_p / self.student_temp, dim=-1)
            loss_per_patch = -(t * s).sum(dim=-1)  # (B, N)
            m_f = m.float()
            # avoid div by zero when nothing is masked
            denom = m_f.sum(dim=-1).clamp_min(1.0)
            loss = (loss_per_patch * m_f).sum(dim=-1) / denom
            total_loss = total_loss + loss.mean()
            n_terms += 1

            # Collect UNMASKED teacher tokens for center update.
            # ~m selects positions that were NOT replaced by mask_token,
            # i.e. positions where teacher produced a genuine context embedding.
            # t_p: (B, N, D),  ~m: (B, N)  =>  unmasked: (n_unmasked, D)
            unmasked = t_p.detach()[~m]
            if unmasked.numel() > 0:
                unmasked_teacher_tokens.append(unmasked)

        total_loss = total_loss / max(1, n_terms)

        # Update center using only clean (unmasked) teacher representations
        with torch.no_grad():
            if unmasked_teacher_tokens:
                all_t = torch.cat(unmasked_teacher_tokens, dim=0)
                batch_center = all_t.mean(dim=0, keepdim=True)
                self.center.mul_(self.center_momentum).add_(
                    batch_center * (1.0 - self.center_momentum)
                )

        return total_loss
