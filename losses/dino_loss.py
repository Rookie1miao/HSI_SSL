# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""DINO self-distillation loss.

Student: softmax with low temp. Teacher: softmax with high->low temp + centering.
Loss = - sum_i sum_j teacher_i(x_j) * log student_i(x'_j),  for i != j global pairs
and all (teacher_global, student_local) pairs.

Teacher temperature warmup:
    teacher_temp starts at `teacher_temp_warmup` and linearly decays to
    `teacher_temp_final` over `warmup_iters` iterations. After warmup it
    remains at `teacher_temp_final`.  The caller should call
        loss.step_teacher_temp(global_iter)
    once per iteration (before or after backward, doesn't matter).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOLoss(nn.Module):
    def __init__(
        self,
        out_dim,
        n_global_views=2,
        student_temp=0.1,
        teacher_temp_final=0.04,
        teacher_temp_warmup=0.04,
        warmup_iters=0,
        center_momentum=0.99,
    ):
        super().__init__()
        self.student_temp = student_temp
        self.teacher_temp_final = teacher_temp_final
        self.teacher_temp_warmup = teacher_temp_warmup
        self.warmup_iters = max(1, warmup_iters)
        # current teacher temperature — updated externally via step_teacher_temp()
        self.teacher_temp = teacher_temp_warmup
        self.center_momentum = center_momentum
        self.n_global_views = n_global_views
        self.register_buffer("center", torch.zeros(1, out_dim))

    # ------------------------------------------------------------------
    def step_teacher_temp(self, global_iter: int):
        """Linear warmup from teacher_temp_warmup -> teacher_temp_final.

        Should be called once per training iteration with the current
        global iteration index (0-based).
        """
        if global_iter >= self.warmup_iters:
            self.teacher_temp = self.teacher_temp_final
        else:
            frac = global_iter / self.warmup_iters
            self.teacher_temp = (
                self.teacher_temp_warmup
                + frac * (self.teacher_temp_final - self.teacher_temp_warmup)
            )

    # ------------------------------------------------------------------
    def forward(self, student_logits_list, teacher_logits_list):
        """
        student_logits_list : list of V tensors (B, out_dim)  (all views)
        teacher_logits_list : list of V_g tensors (B, out_dim) (global only)
        """
        student_out = [s / self.student_temp for s in student_logits_list]
        teacher_out = [
            F.softmax((t - self.center) / self.teacher_temp, dim=-1).detach()
            for t in teacher_logits_list
        ]

        total_loss = 0.0
        n_terms = 0
        for t_idx, t in enumerate(teacher_out):
            for s_idx, s in enumerate(student_out):
                if s_idx == t_idx and s_idx < self.n_global_views:
                    # skip same-view global-global pair
                    continue
                loss = -(t * F.log_softmax(s, dim=-1)).sum(dim=-1).mean()
                total_loss = total_loss + loss
                n_terms += 1

        total_loss = total_loss / max(1, n_terms)

        # update center with concatenated teacher outputs (raw logits)
        with torch.no_grad():
            batch_center = torch.cat(teacher_logits_list, dim=0).mean(dim=0, keepdim=True)
            self.center.mul_(self.center_momentum).add_(
                batch_center * (1.0 - self.center_momentum)
            )

        return total_loss
