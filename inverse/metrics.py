"""Evaluation metrics for inverse model experiments."""
import torch
import torch.nn.functional as F
import numpy as np


# ---------------------------------------------------------------------------
# Image metrics
# ---------------------------------------------------------------------------

def image_mse(x_hat: torch.Tensor, x: torch.Tensor) -> float:
    return F.mse_loss(x_hat, x).item()


def image_l1(x_hat: torch.Tensor, x: torch.Tensor) -> float:
    return F.l1_loss(x_hat, x).item()


def psnr(x_hat: torch.Tensor, x: torch.Tensor) -> float:
    mse = F.mse_loss(x_hat, x).item()
    if mse == 0:
        return float('inf')
    # images assumed in [-1, 1], range = 2
    return 10 * np.log10(4.0 / mse)


def ssim_simple(x_hat: torch.Tensor, x: torch.Tensor) -> float:
    """Simple SSIM approximation (per-image, mean over batch)."""
    # convert to [0,1]
    x_hat = (x_hat + 1) / 2
    x = (x + 1) / 2
    mu1, mu2 = x_hat.mean(), x.mean()
    sig1 = ((x_hat - mu1) ** 2).mean().sqrt()
    sig2 = ((x - mu2) ** 2).mean().sqrt()
    sig12 = ((x_hat - mu1) * (x - mu2)).mean()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = (2 * mu1 * mu2 + c1) * (2 * sig12 + c2) / \
           ((mu1 ** 2 + mu2 ** 2 + c1) * (sig1 ** 2 + sig2 ** 2 + c2))
    return ssim.item()


# ---------------------------------------------------------------------------
# Latent metrics
# ---------------------------------------------------------------------------

def latent_mse(z_hat: torch.Tensor, z: torch.Tensor) -> float:
    return F.mse_loss(z_hat, z).item()


def cosine_similarity(z_hat: torch.Tensor, z: torch.Tensor) -> float:
    z_hat_flat = z_hat.reshape(z_hat.shape[0], -1)
    z_flat = z.reshape(z.shape[0], -1)
    return F.cosine_similarity(z_hat_flat, z_flat, dim=1).mean().item()


def norm_error(z_hat: torch.Tensor, z: torch.Tensor) -> float:
    z_hat_flat = z_hat.reshape(z_hat.shape[0], -1)
    z_flat = z.reshape(z.shape[0], -1)
    return (z_hat_flat.norm(dim=1) - z_flat.norm(dim=1)).abs().mean().item()


# ---------------------------------------------------------------------------
# Latent statistics
# ---------------------------------------------------------------------------

def latent_stats(z_hat: torch.Tensor) -> dict:
    """Per-dimension and aggregate stats of the predicted latent."""
    flat = z_hat.reshape(z_hat.shape[0], -1).float()
    return {
        'latent_mean':    flat.mean().item(),
        'latent_std':     flat.std().item(),
        'latent_norm':    flat.norm(dim=1).mean().item(),
        'latent_dim_mean_max':  flat.mean(0).max().item(),
        'latent_dim_std_mean':  flat.std(0).mean().item(),
    }


# ---------------------------------------------------------------------------
# Compute all metrics for an experiment
# ---------------------------------------------------------------------------

def compute_metrics(z_hat, z_gt, x_hat, x_gt, has_latent_gt=True):
    """
    Compute full metric dict given batch tensors.

    Args:
        z_hat: predicted latent  (B, C, H, W)
        z_gt:  ground-truth latent (B, C, H, W)
        x_hat: reconstructed image (B, C, H, W)
        x_gt:  ground-truth image  (B, C, H, W)
        has_latent_gt: if False, skip latent recovery metrics
    Returns:
        dict of scalar metrics
    """
    m = {}
    m['image_mse']  = image_mse(x_hat, x_gt)
    m['image_l1']   = image_l1(x_hat, x_gt)
    m['psnr']       = psnr(x_hat, x_gt)
    m['ssim']       = ssim_simple(x_hat, x_gt)

    if has_latent_gt:
        m['latent_mse']  = latent_mse(z_hat, z_gt)
        m['cosine_sim']  = cosine_similarity(z_hat, z_gt)
        m['norm_error']  = norm_error(z_hat, z_gt)

    m.update(latent_stats(z_hat))
    return m
