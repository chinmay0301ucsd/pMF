"""
train_reverse.py

Trains a reverse model: image → noise in one step.

Pipeline per iteration:
  1. Sample random noise z ~ N(0, I)
  2. Generate image x = frozen_pmf(z)          [no grad]
  3. z_pred = reverse_model(x)                  [grad flows here]
  4. Loss 1: MSE(z_pred, z)
  5. x_pred = frozen_pmf(z_pred)               [grad flows through z_pred]
  6. Loss 2: MSE(x_pred, x)
  7. total = loss1 + loss2  →  backprop reverse model only
"""

import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import pmfDiT as pmfDiT_module
from pmf import pixelMeanFlow


# ---------------------------------------------------------------------------
# Reverse model wrapper
# ---------------------------------------------------------------------------

class ReverseModel(nn.Module):
    """
    Wraps a pmfDiT network to predict a noise vector from a clean image in
    one forward pass.  Time conditioning is fixed: t=h=1, omega=t_min=0,
    t_max=1.  The first output head (u) is used as the predicted noise.
    """

    def __init__(self, net: pmfDiT_module.pmfDiT):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        device, dtype = x.device, x.dtype
        ones  = torch.ones(bsz,  dtype=dtype, device=device)
        zeros = torch.zeros(bsz, dtype=dtype, device=device)
        # fixed conditioning: t=1, h=1, omega=0, t_min=0, t_max=1
        u, _ = self.net(x, ones, ones, zeros, zeros, ones, y)
        return u  # (B, C, H, W) — predicted noise


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sampling_loop(pmf_model: pixelMeanFlow,
                   z: torch.Tensor,
                   num_steps: int, omega: float,
                   t_min: float, t_max: float,
                   y: torch.Tensor) -> torch.Tensor:
    """
    Run the MeanFlow sampling loop starting from z (no noise_scale applied
    inside — caller is responsible).  Returns final image tensor.
    Leaves the computation graph intact so gradients can flow through z.
    """
    device, dtype = z.device, pmf_model.dtype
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

    return z_t  # final decoded image


def save_image_grid(images: torch.Tensor, path: str, nrow: int = 8):
    """Save a (B, C, H, W) float tensor in [-1,1] as a grid PNG."""
    imgs = images.detach().cpu().float().numpy()
    imgs = ((imgs + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    imgs = imgs.transpose(0, 2, 3, 1)  # B H W C

    n = imgs.shape[0]
    ncol = min(nrow, n)
    nrow_actual = (n + ncol - 1) // ncol
    H, W, C = imgs.shape[1:]

    grid = np.zeros((nrow_actual * H, ncol * W, C), dtype=np.uint8)
    for idx, img in enumerate(imgs):
        r, c = divmod(idx, ncol)
        grid[r * H:(r + 1) * H, c * W:(c + 1) * W] = img

    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    cv2.imwrite(path, grid[:, :, ::-1])  # RGB → BGR


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    os.makedirs(args.workdir, exist_ok=True)
    img_dir   = os.path.join(args.workdir, 'images')
    ckpt_dir  = os.path.join(args.workdir, 'checkpoints')
    os.makedirs(img_dir,  exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # ---- frozen forward model ----
    print(f"Loading pre-trained model from {args.ckpt_path} ...")
    pmf = pixelMeanFlow(
        args.model,
        img_size=16 * int(args.model.split('_')[-1]),
    )
    ckpt = torch.load(args.ckpt_path, map_location='cpu')
    pmf.load_state_dict(ckpt, strict=False)
    pmf = pmf.to(device).eval()
    for p in pmf.parameters():
        p.requires_grad_(False)
    print("Forward model loaded and frozen.")

    img_size    = pmf.img_size
    img_channels = pmf.img_channels
    num_classes  = pmf.num_classes
    dtype        = pmf.dtype

    # ---- reverse model (same architecture, fresh weights) ----
    net_fn = getattr(pmfDiT_module, args.model)
    reverse_net = net_fn(
        input_size=img_size,
        in_channels=img_channels,
        num_classes=num_classes,
        eval_mode=False,
    )
    reverse_model = ReverseModel(reverse_net).to(device).train()
    print(f"Reverse model params: {sum(p.numel() for p in reverse_model.parameters()):,}")

    optimizer = torch.optim.Adam(reverse_model.parameters(), lr=args.lr)

    # ---- training loop ----
    loss1_log, loss2_log = [], []

    for step in range(1, args.num_iters + 1):
        optimizer.zero_grad()

        # 1. Sample noise and class labels
        z_gt = torch.randn(
            args.batch_size, img_channels, img_size, img_size,
            dtype=dtype, device=device
        )
        y = torch.randint(0, num_classes, (args.batch_size,),
                          dtype=torch.int32, device=device)

        # 2. Generate images from z_gt (no grad — this is our "dataset")
        with torch.no_grad():
            x_gt = _sampling_loop(pmf, z_gt, args.num_steps,
                                   args.cfg_omega, args.interval_min, args.interval_max, y)

        # 3. Predict noise from image
        z_pred = reverse_model(x_gt.to(dtype), y)

        # 4. Noise reconstruction loss
        loss1 = F.mse_loss(z_pred, z_gt)

        # 5. Decode predicted noise through the frozen model
        #    (grad flows through z_pred → x_pred for the consistency loss)
        x_pred = _sampling_loop(pmf, z_pred, args.num_steps,
                                 args.cfg_omega, args.interval_min, args.interval_max, y)

        # 6. Image consistency loss
        loss2 = F.mse_loss(x_pred, x_gt.detach())

        # 7. Backprop
        total_loss = loss1 + loss2
        total_loss.backward()
        optimizer.step()

        loss1_log.append(loss1.item())
        loss2_log.append(loss2.item())

        # ---- logging ----
        if step % args.log_interval == 0:
            avg1 = np.mean(loss1_log[-args.log_interval:])
            avg2 = np.mean(loss2_log[-args.log_interval:])
            print(f"[step {step:>6d}/{args.num_iters}]  "
                  f"loss_noise={avg1:.4f}  loss_image={avg2:.4f}  "
                  f"total={avg1+avg2:.4f}")

        # ---- image saving ----
        if step % args.img_interval == 0:
            with torch.no_grad():
                x_from_z_gt   = _sampling_loop(pmf, z_gt[:args.num_vis],
                                                args.num_steps, args.cfg_omega,
                                                args.interval_min, args.interval_max,
                                                y[:args.num_vis])
                x_from_z_pred = _sampling_loop(pmf, z_pred.detach()[:args.num_vis],
                                                args.num_steps, args.cfg_omega,
                                                args.interval_min, args.interval_max,
                                                y[:args.num_vis])

            gt_path   = os.path.join(img_dir, f'step{step:07d}_gt.png')
            pred_path = os.path.join(img_dir, f'step{step:07d}_pred.png')
            save_image_grid(x_from_z_gt,   gt_path,   nrow=args.num_vis)
            save_image_grid(x_from_z_pred, pred_path, nrow=args.num_vis)
            print(f"  Saved images → {gt_path}  |  {pred_path}")

        # ---- checkpoint ----
        if step % args.ckpt_interval == 0:
            ckpt_path = os.path.join(ckpt_dir, f'reverse_{step:07d}.pt')
            torch.save(reverse_model.state_dict(), ckpt_path)
            print(f"  Checkpoint saved → {ckpt_path}")

    # final checkpoint
    torch.save(reverse_model.state_dict(),
               os.path.join(ckpt_dir, 'reverse_final.pt'))
    print("Training complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def get_args():
    parser = argparse.ArgumentParser(description='Train reverse MeanFlow model')

    parser.add_argument('--workdir', type=str, required=True,
                        help='Output directory for logs, images, checkpoints')
    parser.add_argument('--ckpt-path', type=str, required=True,
                        help='Path to pre-trained pixelMeanFlow checkpoint')
    parser.add_argument('--model', default='pmfDiT_B_16', type=str,
                        choices=['pmfDiT_B_16', 'pmfDiT_B_32',
                                 'pmfDiT_L_16', 'pmfDiT_L_32',
                                 'pmfDiT_H_16', 'pmfDiT_H_32'])

    # Training
    parser.add_argument('--num-iters',  type=int,   default=100_000)
    parser.add_argument('--batch-size', type=int,   default=32)
    parser.add_argument('--lr',         type=float, default=1e-4)

    # Generation (used during training to produce images from noise)
    parser.add_argument('--num-steps',    type=int,   default=1)
    parser.add_argument('--cfg-omega',    type=float, default=7.5)
    parser.add_argument('--interval-min', type=float, default=0.1)
    parser.add_argument('--interval-max', type=float, default=0.8)

    # Logging
    parser.add_argument('--log-interval',  type=int, default=500,
                        help='Print loss every N steps')
    parser.add_argument('--img-interval',  type=int, default=5000,
                        help='Save image comparison every N steps')
    parser.add_argument('--ckpt-interval', type=int, default=10000,
                        help='Save checkpoint every N steps')
    parser.add_argument('--num-vis',       type=int, default=8,
                        help='Number of images to visualise per save')

    return parser.parse_args()


if __name__ == '__main__':
    train(get_args())
