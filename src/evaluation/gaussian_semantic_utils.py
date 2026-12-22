import torch

def stable_inverse_and_scales(cov3d, eps=1e-6):
    eigvals, _ = torch.linalg.eigh(cov3d.cpu())
    scales = torch.sqrt(eigvals.clamp_min(eps)).to(cov3d.device)

    eye = torch.eye(cov3d.shape[-1], device=cov3d.device, dtype=cov3d.dtype)
    inv_cov = torch.linalg.inv(cov3d + eye.unsqueeze(0) * eps)
    return scales, inv_cov
