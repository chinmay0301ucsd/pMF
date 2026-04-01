"""
train_inverse.py

Train an inverse model (image → latent) for a frozen pretrained MeanFlow generator.
Supports Exp1–Exp4 from EXP.md, controlled entirely via YAML config.

Usage:
    python train_inverse.py --config configs/exp1_lz.yaml
    python train_inverse.py --config configs/exp2_lz_lx.yaml --override loss.lambda_x=10.0
"""

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml

from inverse.dataset import ShardedPairDataset
from inverse.losses import compute_loss
from inverse.metrics import compute_metrics, latent_stats
from inverse.model import InverseModel
from inverse.utils import CSVLogger, decode_latent, save_triple_grid
from pmf import pixelMeanFlow


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_config(path, overrides=None):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if overrides:
        for kv in overrides:
            key, val = kv.split('=', 1)
            parts = key.split('.')
            node = cfg
            for p in parts[:-1]:
                node = node[p]
            # try to cast
            try:
                val = yaml.safe_load(val)
            except Exception:
                pass
            node[parts[-1]] = val
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_dist():
    """Initialize DDP if launched with torchrun, else no-op."""
    if 'LOCAL_RANK' in os.environ:
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl')
        return local_rank
    return 0


def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


# ---------------------------------------------------------------------------
# Validation pass
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_validation(pmf, inverse_model, cfg, device, step, out_dir):
    inverse_model.eval()
    n = cfg['validation']['num_val_samples']
    bsz = cfg['training']['batch_size']
    s = cfg['sampling']
    variational = cfg['inverse_model']['mode'] == 'variational'

    all_metrics = []
    for start in range(0, n, bsz):
        bsz_i = min(bsz, n - start)
        z_gt = torch.randn(bsz_i, pmf.img_channels, pmf.img_size, pmf.img_size,
                           dtype=pmf.dtype, device=device)
        y = torch.randint(0, pmf.num_classes, (bsz_i,), dtype=torch.int32, device=device)
        x_gt = decode_latent(pmf, z_gt, s['num_steps'], s['cfg_omega'],
                             s['interval_min'], s['interval_max'], y)

        out = inverse_model(x_gt.to(pmf.dtype), y)
        if variational:
            mu, logvar, z_hat = out
        else:
            z_hat = out

        x_hat = decode_latent(pmf, z_hat, s['num_steps'], s['cfg_omega'],
                              s['interval_min'], s['interval_max'], y)

        all_metrics.append(compute_metrics(z_hat, z_gt, x_hat, x_gt))

    # average across batches
    avg = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0]}
    inverse_model.train()
    return avg


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(cfg):
    local_rank = setup_dist()
    device = torch.device('cuda', local_rank) if torch.cuda.is_available() \
             else torch.device('cpu')
    set_seed(cfg['seed'] + local_rank)  # different seed per rank for data diversity

    exp_id   = cfg['experiment']['id']
    out_root = cfg['output']['root_dir']
    ckpt_dir = os.path.join(out_root, 'checkpoints')
    img_dir  = os.path.join(out_root, 'train_images')
    log_path = os.path.join(out_root, 'logs', 'train.csv')
    val_log  = os.path.join(out_root, 'logs', 'val.csv')
    if is_main():
        for d in [ckpt_dir, img_dir, os.path.dirname(log_path)]:
            os.makedirs(d, exist_ok=True)

    # ---- frozen generator ----
    gcfg = cfg['generator']
    pmf = pixelMeanFlow(gcfg['model_str'],
                        img_size=16 * int(gcfg['model_str'].split('_')[-1]))
    ckpt = torch.load(gcfg['checkpoint_path'], map_location='cpu')
    pmf.load_state_dict(ckpt, strict=False)
    pmf = pmf.to(device).eval()
    for p in pmf.parameters():
        p.requires_grad_(False)
    print(f"[{exp_id}] Generator loaded and frozen.")

    # ---- inverse model ----
    icfg = cfg['inverse_model']
    inverse_model = InverseModel(
        model_str=gcfg['model_str'],
        img_size=pmf.img_size,
        img_channels=pmf.img_channels,
        num_classes=pmf.num_classes,
        mode=icfg['mode'],
    ).to(device).train()
    if dist.is_initialized():
        inverse_model = DDP(inverse_model, device_ids=[local_rank])
    if is_main():
        raw = inverse_model.module if dist.is_initialized() else inverse_model
        print(f"[{exp_id}] Inverse model params: "
              f"{sum(p.numel() for p in raw.parameters()):,}")

    # ---- optimizer ----
    tcfg = cfg['training']
    opt_cls = torch.optim.AdamW if tcfg.get('optimizer', 'adamw') == 'adamw' \
              else torch.optim.Adam
    optimizer = opt_cls(inverse_model.parameters(),
                        lr=tcfg['lr'],
                        weight_decay=tcfg.get('weight_decay', 0.0))
    warmup_steps = tcfg.get('warmup_steps', 1000)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: min(1.0, s / warmup_steps)
    )

    s    = cfg['sampling']
    lcfg = cfg['loss']
    logcfg = cfg['logging']
    variational = icfg['mode'] == 'variational'

    train_logger = CSVLogger(log_path)
    val_logger   = CSVLogger(val_log)

    best_val_lx  = float('inf')
    best_val_lz  = float('inf')

    # ---- precomputed dataset (optional) ----
    data_cfg     = cfg.get('data', {})
    precomp_dir  = data_cfg.get('precomputed_dir', None)
    use_dataset  = precomp_dir is not None

    if use_dataset:
        dataset = ShardedPairDataset(precomp_dir, shuffle=True)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=tcfg['batch_size'],
            num_workers=data_cfg.get('num_workers', 4),
            pin_memory=True,
        )
        data_iter = iter(dataloader)
        if is_main():
            print(f"[{exp_id}] Using precomputed pairs from {precomp_dir}")
    else:
        if is_main():
            print(f"[{exp_id}] Generating pairs on-the-fly (no precomputed_dir set)")

    # ---- training loop ----
    for step in range(1, tcfg['num_steps'] + 1):
        optimizer.zero_grad()

        bsz = tcfg['batch_size']

        if use_dataset:
            try:
                z_gt, x_gt, y = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                z_gt, x_gt, y = next(data_iter)
            z_gt = z_gt.to(device)
            x_gt = x_gt.to(device)
            y    = y.to(device)
        else:
            z_gt = torch.randn(bsz, pmf.img_channels, pmf.img_size, pmf.img_size,
                               dtype=pmf.dtype, device=device)
            y = torch.randint(0, pmf.num_classes, (bsz,), dtype=torch.int32, device=device)
            with torch.no_grad():
                x_gt = decode_latent(pmf, z_gt, s['num_steps'], s['cfg_omega'],
                                     s['interval_min'], s['interval_max'], y)
        out = inverse_model(x_gt.to(pmf.dtype), y)
        if variational:
            mu, logvar, z_hat = out
        else:
            z_hat = out
            mu = logvar = None

        # compute x_hat only if needed
        if lcfg.get('use_lx', False):
            x_hat = decode_latent(pmf, z_hat, s['num_steps'], s['cfg_omega'],
                                  s['interval_min'], s['interval_max'], y)
        else:
            x_hat = x_gt  # unused, but needed for compute_loss signature

        if step <= 5 and is_main():
            print(f"[step {step}] x_gt nan={torch.isnan(x_gt).any().item()} "
                  f"z_gt nan={torch.isnan(z_gt).any().item()} "
                  f"z_hat nan={torch.isnan(z_hat).any().item()} "
                  f"z_hat range=[{z_hat.min().item():.2f}, {z_hat.max().item():.2f}]")

        total_loss, loss_dict = compute_loss(lcfg, z_hat, z_gt, x_gt, x_hat, mu, logvar)

        # latent stats
        lstats = latent_stats(z_hat.detach())

        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            inverse_model.parameters(),
            tcfg.get('grad_clip_norm', 1.0)
        )
        if torch.isnan(grad_norm) or torch.isinf(grad_norm):
            if is_main():
                print(f"[step {step}] NaN/Inf grad norm={grad_norm:.4f}, skipping step")
            optimizer.zero_grad()
            continue
        optimizer.step()
        scheduler.step()

        # ---- scalar logging ----
        if step % logcfg['scalar_every'] == 0 and is_main():
            row = {'step': step, **loss_dict, **lstats, 'grad_norm': grad_norm.item()}
            if variational:
                row['mu_mean'] = mu.detach().mean().item()
                row['std_mean'] = (0.5 * logvar).exp().detach().mean().item()
            train_logger.log(**row)
            print(f"[{exp_id}][{step:>7d}] " +
                  "  ".join(f"{k}={v:.4f}" for k, v in loss_dict.items()) +
                  f"  grad_norm={grad_norm:.4f}")

        # ---- image logging ----
        if step % logcfg['image_every'] == 0 and is_main():
            nv = logcfg['num_vis']
            with torch.no_grad():
                # always decode z_hat → x_hat for visualisation
                x_hat_vis = decode_latent(pmf, z_hat.detach()[:nv], s['num_steps'],
                                          s['cfg_omega'], s['interval_min'],
                                          s['interval_max'], y[:nv])
            path = os.path.join(img_dir, f'step{step:07d}.png')
            save_triple_grid(x_gt[:nv], x_hat_vis, path, nrow=nv)

        # ---- validation ----
        if step % logcfg['val_every'] == 0:
            raw_model = inverse_model.module if dist.is_initialized() else inverse_model
            vm = run_validation(pmf, raw_model, cfg, device, step, out_root)
            if is_main():
                val_logger.log(step=step, **vm)
                print(f"  [VAL] " + "  ".join(f"{k}={v:.4f}" for k, v in vm.items()))

                if vm.get('image_mse', float('inf')) < best_val_lx:
                    best_val_lx = vm['image_mse']
                    torch.save(raw_model.state_dict(),
                               os.path.join(ckpt_dir, 'best_lx.pt'))
                if 'latent_mse' in vm and vm['latent_mse'] < best_val_lz:
                    best_val_lz = vm['latent_mse']
                    torch.save(raw_model.state_dict(),
                               os.path.join(ckpt_dir, 'best_lz.pt'))

        # ---- checkpoint ----
        if step % logcfg['checkpoint_every'] == 0 and is_main():
            raw_model = inverse_model.module if dist.is_initialized() else inverse_model
            torch.save(raw_model.state_dict(),
                       os.path.join(ckpt_dir, f'ckpt_{step:07d}.pt'))
            torch.save(raw_model.state_dict(),
                       os.path.join(ckpt_dir, 'latest.pt'))

    if is_main():
        raw_model = inverse_model.module if dist.is_initialized() else inverse_model
        torch.save(raw_model.state_dict(), os.path.join(ckpt_dir, 'final.pt'))
        print(f"[{exp_id}] Training complete.")
    if dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='Path to YAML config')
    parser.add_argument('--override', nargs='*', default=[],
                        help='Override config values, e.g. loss.lambda_x=10.0')
    args = parser.parse_args()
    cfg = load_config(args.config, args.override)
    train(cfg)
