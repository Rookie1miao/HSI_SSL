# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""Efficient forward over multiple crop sizes.

Groups crops by spatial shape so we only do one backbone forward per unique size.
"""

import torch
import torch.nn as nn


class MultiCropWrapper(nn.Module):
    """Wrap a backbone so it accepts a list of tensors of different sizes.

    Args:
        backbone: returns either a tensor (cls token) or a dict with 'cls'
                  and 'patch_tokens' keys.
        head:     projection head applied to CLS tokens.
        patch_head: optional iBOT head for patch tokens (only applied to
                    global views).
    """

    def __init__(self, backbone, head, patch_head=None):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.patch_head = patch_head

    def _forward_backbone(self, x, masks=None):
        out = self.backbone.forward_features(x, masks=masks) if hasattr(self.backbone, "forward_features") else None
        if out is None:
            # fallback: backbone returns just CLS
            cls = self.backbone(x, masks=masks) if masks is not None else self.backbone(x)
            return {"cls": cls, "patch_tokens": None}
        return out

    def forward(self, x_list, n_global=2, return_patch_tokens=False, masks=None):
        """x_list : list of tensors, each (B, C, Hi, Wi).  Returns dict.

        masks : list of length n_global (or None).  Each element is either a
                (B, N) bool tensor (True = masked) or None.  Only the first
                n_global views can have a non-None mask; local views never
                receive masks.
        """
        if not isinstance(x_list, (list, tuple)):
            x_list = [x_list]

        # group by shape to batch forward
        shapes = [t.shape[-1] for t in x_list]
        unique, inverse = torch.unique(
            torch.tensor(shapes), return_inverse=True
        )
        inverse = inverse.tolist()
        unique = unique.tolist()

        # per-group output
        cls_out_per_view = [None] * len(x_list)
        backbone_cls_per_view = [None] * len(x_list)
        patch_out_per_view = [None] * len(x_list)

        for gi, s in enumerate(unique):
            idxs = [i for i, iv in enumerate(inverse) if iv == gi]
            batched = torch.cat([x_list[i] for i in idxs], dim=0)

            # Build batched masks — ONLY for global views (idx < n_global).
            # Local views never receive masks; we pass masks=None for them
            # so the backbone does a clean forward without mask substitution.
            batched_masks = None
            if masks is not None:
                # Check if ANY view in this group is a global view with a real mask
                global_idxs_in_group = [i for i in idxs if i < n_global and masks[i] is not None]
                if global_idxs_in_group:
                    # All views in this group should have the same spatial size.
                    # Build a concatenated mask tensor for this group;
                    # global views use their mask, local views (idx >= n_global) get zeros.
                    ref_mask = masks[global_idxs_in_group[0]]
                    N = ref_mask.shape[1]
                    B0 = x_list[idxs[0]].shape[0]
                    valid_masks = []
                    for i in idxs:
                        if i < n_global and masks[i] is not None:
                            valid_masks.append(masks[i])
                        else:
                            # Local view or unmasked global: no masking
                            valid_masks.append(
                                torch.zeros(x_list[i].shape[0], N,
                                            dtype=torch.bool, device=batched.device)
                            )
                    batched_masks = torch.cat(valid_masks, dim=0)

            feats = self._forward_backbone(batched, masks=batched_masks)
            cls = feats["cls"]
            # project CLS via head
            cls_proj = self.head(cls)

            # split back by per-view batch size
            sizes = [x_list[i].shape[0] for i in idxs]
            cls_splits = torch.split(cls_proj, sizes, dim=0)
            backbone_cls_splits = torch.split(cls, sizes, dim=0)

            patch_splits = None
            if self.patch_head is not None and feats.get("patch_tokens") is not None:
                patch_proj = self.patch_head(feats["patch_tokens"])
                patch_splits = torch.split(patch_proj, sizes, dim=0)

            for j, i in enumerate(idxs):
                cls_out_per_view[i] = cls_splits[j]
                backbone_cls_per_view[i] = backbone_cls_splits[j]
                if patch_splits is not None:
                    patch_out_per_view[i] = patch_splits[j]

        result = {"cls": cls_out_per_view, "backbone_cls": backbone_cls_per_view}
        if return_patch_tokens:
            # Only return patch tokens for global views
            result["patch_tokens"] = patch_out_per_view[:n_global]
        return result
