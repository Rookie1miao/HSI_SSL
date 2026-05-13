#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""Preprocessing: crop a large ENVI-format HSI scene into N .npy patches.

The Qingpu HSI image is a single ENVI BSQ file (int16) at ~30 GB.
This script uses np.memmap to avoid loading the whole file into RAM,
randomly crops patches, and saves them as (H, W, C) float32 .npy files
compatible with the existing HSISSLDataset.

Usage:
    python scripts/prepare_envi_patches.py \
        --dat_path Qingpu_HSI_dataset/Qingpu_HSI_image.dat \
        --hdr_path Qingpu_HSI_dataset/Qingpu_HSI_image.hdr \
        --out_dir ./data/train/image \
        --patch_size 512 \
        --num_patches 500 \
        --file_list ./dataset/Qingpu_HSI_unsup.txt
"""

import os
import argparse
import numpy as np


def read_envi_header(hdr_path):
    """Parse a minimal ENVI .hdr file, return dict."""
    info = {}
    with open(hdr_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("{"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                info[k.strip().lower()] = v.strip()
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dat_path", default="Qingpu_HSI_dataset/Qingpu_HSI_image.dat",
                        help="Path to ENVI .dat binary file")
    parser.add_argument("--hdr_path", default="Qingpu_HSI_dataset/Qingpu_HSI_image.hdr",
                        help="Path to ENVI .hdr header")
    parser.add_argument("--gt_dat", default=None,
                        help="Optional GT .dat for filtering background pixels")
    parser.add_argument("--gt_hdr", default=None,
                        help="Optional GT .hdr header")
    parser.add_argument("--out_dir", default="./data/train/image",
                        help="Output directory for .npy patches")
    parser.add_argument("--patch_size", type=int, default=512,
                        help="Spatial size of each output patch")
    parser.add_argument("--num_patches", type=int, default=500,
                        help="Number of random patches to extract")
    parser.add_argument("--file_list", default="./dataset/Qingpu_HSI_unsup.txt",
                        help="Output file list path")
    parser.add_argument("--min_valid_ratio", type=float, default=0.0,
                        help="Minimum ratio of valid (non-background) pixels per patch. "
                             "Only used if GT is provided. Set 0 to accept all patches.")
    args = parser.parse_args()

    # ---- parse header ---------------------------------------------------
    hdr = read_envi_header(args.hdr_path)
    rows = int(hdr["lines"])
    cols = int(hdr["samples"])
    bands = int(hdr["bands"])
    dtype = {1: np.uint8, 2: np.int16, 3: np.int32, 4: np.float32,
             5: np.float64, 12: np.uint16, 13: np.uint32}.get(int(hdr.get("data type", 2)), np.int16)

    print(f"Image  : {rows} rows x {cols} cols x {bands} bands, dtype={dtype}")

    # memmap the image (BSQ: (bands, rows, cols))
    img = np.memmap(args.dat_path, dtype=dtype, mode="r",
                    shape=(bands, rows, cols))

    # load GT if provided
    gt = None
    if args.gt_dat and args.gt_hdr:
        gt_hdr = read_envi_header(args.gt_hdr)
        gt_rows = int(gt_hdr["lines"])
        gt_cols = int(gt_hdr["samples"])
        gt_dtype = np.uint8  # classification images are usually byte
        gt = np.memmap(args.gt_dat, dtype=gt_dtype, mode="r",
                       shape=(gt_rows, gt_cols))
        print(f"GT     : {gt_rows}x{gt_cols} (filter ratio={args.min_valid_ratio})")

    # ---- extract patches ------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    files = []
    ps = args.patch_size
    n_done = 0
    attempts = 0
    max_attempts = args.num_patches * 50  # safety valve

    while n_done < args.num_patches and attempts < max_attempts:
        attempts += 1
        # random top-left coordinate
        y = np.random.randint(0, max(1, rows - ps + 1))
        x = np.random.randint(0, max(1, cols - ps + 1))

        # check GT validity if provided
        if gt is not None and args.min_valid_ratio > 0:
            patch_gt = gt[y:y + ps, x:x + ps]
            valid = (patch_gt > 0).sum() / (ps * ps)
            if valid < args.min_valid_ratio:
                continue

        # crop: BSQ format -> (bands, H, W) -> transpose to (H, W, C)
        patch = img[:, y:y + ps, x:x + ps].astype(np.float32)
        patch = np.transpose(patch, (1, 2, 0))  # (H, W, C)

        fname = f"patch_{n_done:05d}.npy"
        out_path = os.path.join(args.out_dir, fname)
        np.save(out_path, patch)
        files.append(fname)
        n_done += 1

        if n_done % 100 == 0:
            print(f"  {n_done}/{args.num_patches} patches saved...")

    print(f"Saved {n_done} patches to {args.out_dir}")

    # ---- write file list ------------------------------------------------
    os.makedirs(os.path.dirname(args.file_list), exist_ok=True)
    with open(args.file_list, "w") as f:
        for fname in files:
            img_path = os.path.join(args.out_dir, fname).replace("\\", "/")
            f.write(f"{fname.split('.')[0]} {img_path} none\n")
    print(f"File list: {args.file_list}")
    print("Done.")


if __name__ == "__main__":
    main()
