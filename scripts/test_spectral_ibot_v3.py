"""Smoke test for Spatio-Spectral iBOT v3."""
import sys, torch, numpy as np
sys.path.insert(0, 'L:\\HSI_PROJECT')
from HSI_ssl.models.spectral_dino_v3 import SpectralDINOModelV3

N, B, H, W, PS = 64, 2, 32, 32, 8
wl = np.linspace(400, 2500, N)

print("--- Testing Pseudo-DINO Mode (use_spatial_crop=False) ---")
model_no_spatial = SpectralDINOModelV3(
    arch="tiny", n_bands=N, patch_size=PS, wavelengths_nm=wl,
    proj_hidden=512, proj_out=1024, k_min=10, k_max=20,
    use_spatial_crop=False
).cuda()

x_single = torch.randn(B, N, H, W).cuda()
out1 = model_no_spatial(x_single)
print(f"[OK] Forward without spatial crop: Loss = {out1['loss'].item():.4f} "
      f"(CLS: {out1['loss_cls'].item():.4f}, Patch: {out1['loss_patch'].item():.4f})")
model_no_spatial.update_teacher(0.99)
print("[OK] Teacher EMA updated")

print("\n--- Testing True iBOT Mode (use_spatial_crop=True) ---")
model_spatial = SpectralDINOModelV3(
    arch="tiny", n_bands=N, patch_size=PS, wavelengths_nm=wl,
    proj_hidden=512, proj_out=1024, k_min=10, k_max=20,
    use_spatial_crop=True
).cuda()

# Create 2 global views (32x32) and 2 local views (16x16)
g1 = torch.randn(B, N, H, W).cuda()
g2 = torch.randn(B, N, H, W).cuda()
l1 = torch.randn(B, N, H//2, W//2).cuda()
l2 = torch.randn(B, N, H//2, W//2).cuda()
x_list = [g1, g2, l1, l2]

opt = torch.optim.AdamW(model_spatial.parameters(), lr=1e-4)

out2 = model_spatial(x_list)
print(f"[OK] Forward WITH spatial crop: Loss = {out2['loss'].item():.4f} "
      f"(CLS: {out2['loss_cls'].item():.4f}, Patch: {out2['loss_patch'].item():.4f})")

out2['loss'].backward()
opt.step()
print("[OK] Backward + Optim step passed")

print("\n=======================================================")
print("  SPATIO-SPECTRAL iBOT v3 SMOKE TEST PASSED")
print("=======================================================")
