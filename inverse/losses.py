"""Loss functions for inverse model experiments."""
import torch
import torch.nn.functional as F


def loss_lz(z_hat: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Latent MSE loss."""
    return F.mse_loss(z_hat, z)


def loss_lx(x_hat: torch.Tensor, x: torch.Tensor, loss_type: str = 'l2') -> torch.Tensor:
    """Image reconstruction loss. loss_type: 'l2' | 'l1' | 'l1_l2'"""
    if loss_type == 'l2':
        return F.mse_loss(x_hat, x)
    elif loss_type == 'l1':
        return F.l1_loss(x_hat, x)
    elif loss_type == 'l1_l2':
        return 0.5 * F.mse_loss(x_hat, x) + 0.5 * F.l1_loss(x_hat, x)
    else:
        raise ValueError(f"Unknown image loss type: {loss_type}")


def loss_kl(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL divergence KL( N(mu, sigma^2) || N(0, I) ), mean-reduced over batch."""
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


def compute_loss(cfg_loss, z_hat, z_gt, x_gt, x_hat, mu=None, logvar=None):
    """
    Compute total loss according to experiment config.

    Args:
        cfg_loss: loss config dict with keys:
            use_lz, use_lx, use_kl, image_loss_type, lambda_x, beta_kl
        z_hat: predicted latent (B, C, H, W)
        z_gt:  ground-truth latent (B, C, H, W)
        x_gt:  ground-truth image (B, C, H, W), pre-computed, no grad
        x_hat: reconstructed image from z_hat (B, C, H, W)
        mu, logvar: variational parameters (optional)
    Returns:
        total_loss, loss_dict
    """
    loss_dict = {}
    total = torch.tensor(0.0, device=z_hat.device)

    if cfg_loss.get('use_lz', False):
        lz = loss_lz(z_hat, z_gt)
        loss_dict['loss_lz'] = lz.item()
        total = total + lz

    if cfg_loss.get('use_lx', False):
        lx = loss_lx(x_hat, x_gt, loss_type=cfg_loss.get('image_loss_type', 'l2'))
        loss_dict['loss_lx'] = lx.item()
        total = total + cfg_loss.get('lambda_x', 1.0) * lx

    if cfg_loss.get('use_kl', False) and mu is not None and logvar is not None:
        lkl = loss_kl(mu, logvar)
        loss_dict['loss_kl'] = lkl.item()
        total = total + cfg_loss.get('beta_kl', 1e-4) * lkl

    loss_dict['loss_total'] = total.item()
    return total, loss_dict
