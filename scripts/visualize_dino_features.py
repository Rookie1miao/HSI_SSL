#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
Visualization of Spectral-DINO Representations.

Self-supervised Vision Transformers (like DINO/iBOT) are famous for learning
highly semantic patch representations without any labels. 

This script demonstrates this by extracting the patch features from the 
pretrained SpatioSpectralViT, computing a Principal Component Analysis (PCA) 
to reduce the high-dimensional features (e.g., 384d) down to 3 dimensions, 
and plotting them as an RGB image. 

In a well-trained model, pixels belonging to the same semantic class 
(e.g., same crop type, same material) will share similar colors in the PCA map.
"""

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

import sys
_here = os.path.dirname(os.path.abspath(__file__))
_proj_root = os.path.dirname(_here)
sys.path.insert(0, _proj_root)

from HSI_ssl.models.spectral_dino_v3 import build_spectral_dino_v3


def load_model(args, device):
    print(f"==> Building model: {args.arch} ...")
    model = build_spectral_dino_v3(
        n_bands=args.n_bands,
        img_size=args.img_size,
        patch_size=args.patch_size,
        arch=args.arch,
        proj_hidden=2048,  # Not used for visualization
        proj_out=4096,     # Not used for visualization
        wavelengths_nm=np.linspace(400, 2500, args.n_bands)
    )
    
    if args.checkpoint and os.path.isfile(args.checkpoint):
        print(f"==> Loading checkpoint: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        # Load student encoder
        if "student_enc" in ckpt:
            model.student_enc.load_state_dict(ckpt["student_enc"])
        else:
            print("Warning: 'student_enc' not found in checkpoint. Testing with random weights.")
    else:
        print("==> No checkpoint provided. Visualizing with RANDOM untrained weights.")
        print("    (Expect to see noise. Provide a trained checkpoint to see semantic clusters.)")

    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def extract_features(model, x_hsi):
    """
    x_hsi: (1, N, H, W) float tensor
    Returns: (H/P, W/P, D) numpy array of patch features
    """
    B, N, H, W = x_hsi.shape
    P = model.student_enc.patch_size
    
    # We use all bands for inference
    band_ids = torch.arange(N, device=x_hsi.device).unsqueeze(0).expand(B, N)
    
    # Forward pass through encoder only
    cls_feat, patch_feat = model.student_enc(x_hsi, band_ids)
    
    # patch_feat is (B, S, D)
    S = patch_feat.shape[1]
    D = patch_feat.shape[-1]
    
    # Reshape back to 2D spatial grid
    grid_h = H // P
    grid_w = W // P
    assert S == grid_h * grid_w, f"Token mismatch: S={S}, grid={grid_h}x{grid_w}"
    
    patch_2d = patch_feat[0].reshape(grid_h, grid_w, D)
    
    # Optional: upsample features back to original image size for smooth visualization
    # (D, grid_h, grid_w)
    patch_2d = patch_2d.permute(2, 0, 1).unsqueeze(0) 
    patch_upsampled = F.interpolate(patch_2d, size=(H, W), mode='bilinear', align_corners=False)
    patch_upsampled = patch_upsampled.squeeze(0).permute(1, 2, 0) # (H, W, D)
    
    return patch_upsampled.cpu().numpy()


def pca_visualization(features, save_path="pca_vis.png"):
    """
    Perform PCA to map D-dimensional features to 3D RGB space.
    """
    H, W, D = features.shape
    
    print(f"==> Performing PCA to reduce {D}d features to 3d RGB...")
    # Reshape to (N_pixels, D)
    features_flat = features.reshape(-1, D)
    
    # Apply PCA
    pca = PCA(n_components=3)
    pca.fit(features_flat)
    pca_features = pca.transform(features_flat)
    
    # Normalize each channel to [0, 1] for RGB visualization
    for i in range(3):
        min_val = pca_features[:, i].min()
        max_val = pca_features[:, i].max()
        pca_features[:, i] = (pca_features[:, i] - min_val) / (max_val - min_val + 1e-8)
        
    # Reshape back to image
    pca_img = pca_features.reshape(H, W, 3)
    
    # Plotting
    plt.figure(figsize=(10, 10))
    plt.imshow(pca_img)
    plt.axis('off')
    plt.title("DINO Patch Features (PCA - 3 Components)", fontsize=16)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"==> Visualization saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize Spectral-DINO features")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/spectral_dino_hsi/epoch_60.pth", help="Path to pre-trained checkpoint")
    parser.add_argument("--arch", type=str, default="small", help="Model arch: tiny, small, base")
    parser.add_argument("--n_bands", type=int, default=251, help="Number of spectral bands")
    parser.add_argument("--img_size", type=int, default=64, help="Spatial size")
    parser.add_argument("--patch_size", type=int, default=8, help="Patch size")
    parser.add_argument("--output", type=str, default="dino_pca_vis.png", help="Output image path")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load model
    model = load_model(args, device)
    
    # 2. Get data (Here we use random noise for demo. You should replace this with a real HSI scene!)
    print(f"==> Generating dummy HSI tensor ({args.n_bands} bands, {args.img_size}x{args.img_size})...")
    print("    [!] Replace this with loading a REAL HSI data patch for meaningful results.")
    
    # To make the random noise look slightly structured for the demo:
    # We create a simple 4-quadrant dummy image
    dummy_x = torch.randn(1, args.n_bands, args.img_size, args.img_size, device=device)
    hw2 = args.img_size // 2
    dummy_x[:, :, :hw2, :hw2] += 2.0    # Top-Left
    dummy_x[:, :, hw2:, hw2:] -= 2.0    # Bottom-Right
    dummy_x[:, :, :hw2, hw2:] += 0.5    # Top-Right
    
    # 3. Extract features
    print("==> Extracting features...")
    features = extract_features(model, dummy_x)
    
    # 4. Visualize
    pca_visualization(features, save_path=args.output)


if __name__ == "__main__":
    main()
