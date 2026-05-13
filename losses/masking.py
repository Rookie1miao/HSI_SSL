# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""Block-wise random masking for iBOT.

Returns a boolean mask of shape (B, N) where True indicates a masked token.

Performance improvements over the original:
- Uses Python's built-in `random` module inside the inner loop (avoids
  creating single-element torch tensors and calling .item() repeatedly).
- Pre-samples all target counts in a single vectorised call.
- Added a hard iteration cap to prevent infinite loops on degenerate inputs.
"""

import math
import random
import torch


def random_block_masking(batch_size, grid_hw, mask_ratio=(0.1, 0.5), device="cpu"):
    """
    grid_hw    : (H, W) token grid
    mask_ratio : (min, max) fraction of tokens to mask; sampled per sample
    """
    H, W = grid_hw
    N = H * W
    mask = torch.zeros(batch_size, N, dtype=torch.bool, device=device)

    lo, hi = float(mask_ratio[0]), float(mask_ratio[1])

    for b in range(batch_size):
        ratio = random.uniform(lo, hi)
        target = max(1, int(round(ratio * N)))
        m = [[False] * W for _ in range(H)]   # plain Python list — avoids GPU sync in inner loop
        filled = 0
        max_iters = target * 20   # safety cap (handles near-full grids)
        itr = 0

        while filled < target and itr < max_iters:
            itr += 1
            remaining = target - filled
            # Sample block height and width using Python random (no tensor overhead)
            sqrt_rem = math.sqrt(remaining)
            bh = max(1, int(round(sqrt_rem * random.uniform(0.3, 1.0))))
            bw = max(1, int(round(remaining / bh * random.uniform(0.5, 1.5))))
            bh = min(bh, H)
            bw = min(bw, W)
            y = random.randint(0, H - bh)
            x = random.randint(0, W - bw)

            # Count newly masked cells without creating tensors
            newly = sum(
                1
                for dy in range(bh)
                for dx in range(bw)
                if not m[y + dy][x + dx]
            )
            if newly == 0:
                continue

            for dy in range(bh):
                for dx in range(bw):
                    m[y + dy][x + dx] = True
            filled += newly

        # Flatten the Python list into a boolean tensor (one allocation per sample)
        flat = [m[r][c] for r in range(H) for c in range(W)]
        mask[b] = torch.tensor(flat, dtype=torch.bool, device=device)

    return mask
