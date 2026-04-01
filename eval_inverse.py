"""
eval_inverse.py

Evaluate a trained inverse model on held-out samples. Runs:
  - Reconstruction metrics (all exps)
  - Latent statistics (all exps)
  - Interpolation test
  - Perturbation sensitivity test
  - Optimization refinement test (init from predicted latent vs. random)
  - Final summary table across all experiments

Usage:
    # Single experiment:
    python eval_inverse.py --config configs/exp1_lz.yaml --ckpt outputs/exp1/checkpoints/best_lx.pt

    # Summary table across all experiments:
    python eval_inverse.py --summary \
        --configs configs/exp1_lz.yaml configs/exp2_lz_lx.yaml configs/exp3_lx.yaml configs/exp4_lx_kl.yaml \
        --ckpts   outputs/exp1/checkpoints/best_lx.pt outputs/exp2/checkpoints/best_lx.pt \
                  outputs/exp3/checkpoints/best_lx.pt outputs/exp4/checkpoints/best_lx.pt

    # Exp0 optimization baseline (no --ckpt needed):
    python eval_inverse.py --config configs/exp0_opt_inversion.yaml --exp0
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from inverse.metrics import compute_metrics, latent_stats
from inverse.model import InverseModel
from inverse.utils import decode_latent, save_triple_grid, save_image_grid
from pmf import pixelMeanFlow
from train_inverse import load_config, set_seed


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_pmf(gcfg, device):
    pmf = pixelMeanFlow(gcfg['model_str'],
                        img_size=16 * int(gcfg['model_str'].split('_')[-1]))
    ckpt = torch.load(gcfg['checkpoint_path'], map_location='cpu')
    pmf.load_state_dict(ckpt, strict=False)
    pmf = pmf.to(device).eval()
    for p in pmf.parameters():
        p.requires_grad_(False)
    return pmf


def _load_inverse(cfg, pmf, ckpt_path, device):
    gcfg = cfg['generator']
    icfg = cfg['inverse_model']
    model = InverseModel(
        model_str=gcfg['model_str'],
        img_size=pmf.img_size,
        img_channels=pmf.img_channels,
        num_classes=pmf.num_classes,
        mode=icfg['mode'],
    ).to(device).eval()
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model


# ---------------------------------------------------------------------------
# Exp0: optimization-based inversion baseline
# ---------------------------------------------------------------------------

def run_exp0(cfg, device):
    set_seed(cfg['seed'])
    gcfg = cfg['generator']
    ocfg = cfg['optimization_baseline']
    s    = cfg['sampling']
    out_root = cfg['output']['root_dir']
    os.makedirs(out_root, exist_ok=True)

    pmf = _load_pmf(gcfg, device)

    n_test = ocfg['num_test_samples']
    bsz = 16
    all_metrics = []

    for start in range(0, n_test, bsz):
        bsz_i = min(bsz, n_test - start)
        z_gt = torch.randn(bsz_i, pmf.img_channels, pmf.img_size, pmf.img_size,
                           dtype=pmf.dtype, device=device)
        y = torch.randint(0, pmf.num_classes, (bsz_i,), dtype=torch.int32, device=device)
        with torch.no_grad():
            x_gt = decode_latent(pmf, z_gt, s['num_steps'], s['cfg_omega'],
                                 s['interval_min'], s['interval_max'], y)

        # optimize z_opt for each sample independently
        z_opt = torch.randn_like(z_gt).requires_grad_(True)
        optimizer = torch.optim.Adam([z_opt], lr=ocfg['lr'])
        for _ in range(ocfg['num_optimization_steps']):
            optimizer.zero_grad()
            x_opt = decode_latent(pmf, z_opt, s['num_steps'], s['cfg_omega'],
                                  s['interval_min'], s['interval_max'], y)
            loss = F.mse_loss(x_opt, x_gt)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            x_hat = decode_latent(pmf, z_opt.detach(), s['num_steps'], s['cfg_omega'],
                                  s['interval_min'], s['interval_max'], y)

        all_metrics.append(compute_metrics(z_opt.detach(), z_gt, x_hat, x_gt))
        print(f"  exp0 batch {start//bsz + 1}/{(n_test+bsz-1)//bsz}")

    avg = {k: float(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0]}
    with open(os.path.join(out_root, 'metrics.json'), 'w') as f:
        json.dump(avg, f, indent=2)
    print("Exp0 results:", json.dumps(avg, indent=2))
    return avg


# ---------------------------------------------------------------------------
# Core evaluation for Exp1-4
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_eval(cfg, ckpt_path, device):
    set_seed(cfg['seed'])
    gcfg = cfg['generator']
    ecfg = cfg['evaluation']
    s    = cfg['sampling']
    out_root = cfg['output']['root_dir']
    exp_id   = cfg['experiment']['id']

    for sub in ['test_images', 'interp_images', 'perturb_images']:
        os.makedirs(os.path.join(out_root, sub), exist_ok=True)

    pmf = _load_pmf(gcfg, device)
    inverse_model = _load_inverse(cfg, pmf, ckpt_path, device)
    variational = cfg['inverse_model']['mode'] == 'variational'

    n_test = ecfg['num_test_samples']
    bsz = cfg['training']['batch_size']
    all_metrics = []

    for start in range(0, n_test, bsz):
        bsz_i = min(bsz, n_test - start)
        z_gt = torch.randn(bsz_i, pmf.img_channels, pmf.img_size, pmf.img_size,
                           dtype=pmf.dtype, device=device)
        y = torch.randint(0, pmf.num_classes, (bsz_i,), dtype=torch.int32, device=device)
        x_gt = decode_latent(pmf, z_gt, s['num_steps'], s['cfg_omega'],
                             s['interval_min'], s['interval_max'], y)

        out = inverse_model(x_gt.to(pmf.dtype), y)
        z_hat = out[0] if variational else out
        x_hat = decode_latent(pmf, z_hat, s['num_steps'], s['cfg_omega'],
                              s['interval_min'], s['interval_max'], y)

        all_metrics.append(compute_metrics(z_hat, z_gt, x_hat, x_gt))

        if start == 0:
            nv = min(8, bsz_i)
            save_triple_grid(x_gt[:nv], x_hat[:nv],
                             os.path.join(out_root, 'test_images', 'sample.png'), nrow=nv)

    avg = {k: float(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0]}
    with open(os.path.join(out_root, 'metrics.json'), 'w') as f:
        json.dump(avg, f, indent=2)
    print(f"[{exp_id}] Test metrics:", json.dumps(avg, indent=2))

    # ---- Interpolation test ----
    if ecfg.get('run_interpolation', False):
        run_interpolation_test(pmf, inverse_model, cfg, device,
                               os.path.join(out_root, 'interp_images'))

    # ---- Perturbation test ----
    if ecfg.get('run_perturbation', False):
        run_perturbation_test(pmf, inverse_model, cfg, device,
                              os.path.join(out_root, 'perturb_images'))

    # ---- Optimization refinement test ----
    if ecfg.get('run_refinement_test', False):
        run_refinement_test(pmf, inverse_model, cfg, device, out_root)

    return avg


# ---------------------------------------------------------------------------
# Diagnostic tests
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_interpolation_test(pmf, inverse_model, cfg, device, out_dir):
    s = cfg['sampling']
    variational = cfg['inverse_model']['mode'] == 'variational'
    os.makedirs(out_dir, exist_ok=True)

    z1 = torch.randn(1, pmf.img_channels, pmf.img_size, pmf.img_size,
                     dtype=pmf.dtype, device=device)
    z2 = torch.randn(1, pmf.img_channels, pmf.img_size, pmf.img_size,
                     dtype=pmf.dtype, device=device)
    y  = torch.randint(0, pmf.num_classes, (1,), dtype=torch.int32, device=device)

    x1 = decode_latent(pmf, z1, s['num_steps'], s['cfg_omega'],
                       s['interval_min'], s['interval_max'], y)
    x2 = decode_latent(pmf, z2, s['num_steps'], s['cfg_omega'],
                       s['interval_min'], s['interval_max'], y)

    out1 = inverse_model(x1.to(pmf.dtype), y)
    out2 = inverse_model(x2.to(pmf.dtype), y)
    z1_hat = out1[0] if variational else out1
    z2_hat = out2[0] if variational else out2

    alphas = torch.linspace(0, 1, 10)
    interp_imgs = []
    for alpha in alphas:
        z_a = (1 - alpha) * z1_hat + alpha * z2_hat
        img = decode_latent(pmf, z_a, s['num_steps'], s['cfg_omega'],
                            s['interval_min'], s['interval_max'], y)
        interp_imgs.append(img)

    save_image_grid(torch.cat(interp_imgs, dim=0),
                    os.path.join(out_dir, 'interpolation.png'), nrow=10)
    print(f"  Interpolation grid saved to {out_dir}/interpolation.png")


@torch.no_grad()
def run_perturbation_test(pmf, inverse_model, cfg, device, out_dir):
    s = cfg['sampling']
    variational = cfg['inverse_model']['mode'] == 'variational'
    os.makedirs(out_dir, exist_ok=True)

    z = torch.randn(1, pmf.img_channels, pmf.img_size, pmf.img_size,
                    dtype=pmf.dtype, device=device)
    y = torch.randint(0, pmf.num_classes, (1,), dtype=torch.int32, device=device)
    x = decode_latent(pmf, z, s['num_steps'], s['cfg_omega'],
                      s['interval_min'], s['interval_max'], y)

    out = inverse_model(x.to(pmf.dtype), y)
    z_hat = out[0] if variational else out

    epsilons = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]
    imgs = []
    for eps in epsilons:
        z_perturbed = z_hat + eps * torch.randn_like(z_hat)
        img = decode_latent(pmf, z_perturbed, s['num_steps'], s['cfg_omega'],
                            s['interval_min'], s['interval_max'], y)
        imgs.append(img)

    save_image_grid(torch.cat(imgs, dim=0),
                    os.path.join(out_dir, 'perturbation.png'), nrow=len(epsilons))
    print(f"  Perturbation grid saved to {out_dir}/perturbation.png")


def run_refinement_test(pmf, inverse_model, cfg, device, out_root):
    """Compare optimization inversion from predicted init vs. random init."""
    s = cfg['sampling']
    variational = cfg['inverse_model']['mode'] == 'variational'
    n_samples = 50
    n_opt_steps = 200
    lr = 1e-2

    z_gt = torch.randn(n_samples, pmf.img_channels, pmf.img_size, pmf.img_size,
                       dtype=pmf.dtype, device=device)
    y = torch.randint(0, pmf.num_classes, (n_samples,), dtype=torch.int32, device=device)

    with torch.no_grad():
        x_gt = decode_latent(pmf, z_gt, s['num_steps'], s['cfg_omega'],
                             s['interval_min'], s['interval_max'], y)
        out = inverse_model(x_gt.to(pmf.dtype), y)
        z_pred_init = (out[0] if variational else out).clone()

    results = {}
    for init_mode, z_init in [('predicted', z_pred_init), ('random', torch.randn_like(z_pred_init))]:
        z_opt = z_init.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([z_opt], lr=lr)
        errors = []
        for _ in range(n_opt_steps):
            opt.zero_grad()
            x_opt = decode_latent(pmf, z_opt, s['num_steps'], s['cfg_omega'],
                                  s['interval_min'], s['interval_max'], y)
            loss = F.mse_loss(x_opt, x_gt)
            loss.backward()
            opt.step()
            errors.append(loss.item())
        results[init_mode] = {
            'final_mse': errors[-1],
            'convergence_step': int(np.argmin(np.array(errors) < errors[0] * 0.1) or n_opt_steps),
        }

    path = os.path.join(out_root, 'refinement_test.json')
    with open(path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Refinement test: {results}")


# ---------------------------------------------------------------------------
# Summary table across experiments
# ---------------------------------------------------------------------------

def print_summary_table(exp_ids, metrics_list):
    keys = ['image_mse', 'image_l1', 'psnr', 'ssim',
            'latent_mse', 'cosine_sim', 'norm_error', 'latent_norm']
    header = f"{'Exp':<8}" + "".join(f"{k:>14}" for k in keys)
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for exp_id, m in zip(exp_ids, metrics_list):
        row = f"{exp_id:<8}"
        for k in keys:
            val = m.get(k, float('nan'))
            row += f"{val:>14.4f}"
        print(row)
    print("=" * len(header) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    # single experiment
    parser.add_argument('--config', default=None)
    parser.add_argument('--ckpt',   default=None)
    parser.add_argument('--exp0',   action='store_true', help='Run Exp0 baseline')
    # summary across experiments
    parser.add_argument('--summary', action='store_true')
    parser.add_argument('--configs', nargs='*', default=[])
    parser.add_argument('--ckpts',   nargs='*', default=[])

    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.summary:
        assert len(args.configs) == len(args.ckpts), \
            "--configs and --ckpts must have the same length"
        all_metrics, all_ids = [], []
        for cfg_path, ckpt_path in zip(args.configs, args.ckpts):
            cfg = load_config(cfg_path)
            m = run_eval(cfg, ckpt_path, device)
            all_metrics.append(m)
            all_ids.append(cfg['experiment']['id'])

        # save summary
        summary = {eid: m for eid, m in zip(all_ids, all_metrics)}
        summary_path = './outputs/summary.json'
        os.makedirs('./outputs', exist_ok=True)
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        print_summary_table(all_ids, all_metrics)
        print(f"Summary saved to {summary_path}")

    elif args.exp0:
        cfg = load_config(args.config)
        run_exp0(cfg, device)

    else:
        assert args.config and args.ckpt, "--config and --ckpt are required"
        cfg = load_config(args.config)
        run_eval(cfg, args.ckpt, device)


if __name__ == '__main__':
    main()
