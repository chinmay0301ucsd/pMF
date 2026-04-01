"""Shared utilities: sampling loop, image I/O, logging."""
import os
import csv
import cv2
import numpy as np
import torch


def decode_latent(pmf_model, z, num_steps, omega, t_min, t_max, y):
    """
    Run the MeanFlow sampling loop starting from z.
    Gradients flow through z (wrap in torch.no_grad() at call site if not needed).

    Args:
        pmf_model: frozen pixelMeanFlow instance
        z: noise tensor (B, C, H, W)
        num_steps, omega, t_min, t_max: generation parameters
        y: class labels (B,) int32
    Returns:
        image tensor (B, C, H, W) in [-1, 1]
    """
    device = z.device
    dtype = pmf_model.dtype
    bsz = z.shape[0]

    z_t = z * pmf_model.noise_scale
    t_steps = torch.linspace(1.0, 0.0, num_steps + 1, dtype=dtype, device=device)
    omega_b = torch.tensor(omega,  dtype=dtype, device=device).expand(bsz)
    t_min_b = torch.tensor(t_min,  dtype=dtype, device=device).expand(bsz)
    t_max_b = torch.tensor(t_max,  dtype=dtype, device=device).expand(bsz)

    for i in range(num_steps):
        t_i = t_steps[i].expand(bsz)
        r_i = t_steps[i + 1].expand(bsz)
        u = pmf_model.u_fn(z_t, t_i, t_i - r_i, omega_b, t_min_b, t_max_b, y=y)[0]
        z_t = z_t - (t_i - r_i)[:, None, None, None] * u

    return z_t


def save_image_grid(images, path, nrow=8):
    """Save (B, C, H, W) tensor in [-1, 1] as a PNG grid."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    imgs = images.detach().cpu().float().numpy()
    imgs = ((imgs + 1) / 2 * 255).clip(0, 255).astype(np.uint8).transpose(0, 2, 3, 1)
    n, H, W, C = imgs.shape
    ncol = min(nrow, n)
    nrow_a = (n + ncol - 1) // ncol
    grid = np.zeros((nrow_a * H, ncol * W, C), dtype=np.uint8)
    for i, img in enumerate(imgs):
        r, c = divmod(i, ncol)
        grid[r*H:(r+1)*H, c*W:(c+1)*W] = img
    cv2.imwrite(path, grid[:, :, ::-1])


def save_triple_grid(x_gt, x_hat, path, nrow=8):
    """Save side-by-side grid: [x_gt | x_hat | |x_gt - x_hat|]."""
    diff = (x_gt - x_hat).abs()
    # normalise diff to [0,1] for visualisation
    diff_vis = diff / (diff.max() + 1e-8) * 2 - 1
    combined = torch.cat([x_gt, x_hat, diff_vis], dim=0)
    save_image_grid(combined, path, nrow=nrow)


class CSVLogger:
    """Lightweight CSV scalar logger."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self._headers_written = False

    def log(self, step, **kwargs):
        row = {'step': step, **kwargs}
        write_header = not self._headers_written and not os.path.exists(self.path)
        with open(self.path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if write_header:
                writer.writeheader()
                self._headers_written = True
            writer.writerow({k: f'{v:.6f}' if isinstance(v, float) else v
                             for k, v in row.items()})
