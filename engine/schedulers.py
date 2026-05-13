# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""Cosine schedules with linear warmup, used for lr / wd / teacher momentum."""

import numpy as np


def cosine_scheduler(
    base_value,
    final_value,
    epochs,
    niter_per_ep,
    warmup_epochs=0,
    start_warmup_value=0.0,
):
    total_iters = epochs * niter_per_ep
    warmup_iters = min(warmup_epochs * niter_per_ep, total_iters)

    warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters) if warmup_iters > 1 else np.array([])

    iters = np.arange(total_iters - warmup_iters)
    cos = final_value + 0.5 * (base_value - final_value) * (
        1.0 + np.cos(np.pi * iters / max(1, len(iters)))
    ) if len(iters) > 0 else np.array([])
    schedule = np.concatenate((warmup_schedule, cos))
    assert len(schedule) == total_iters
    return schedule
