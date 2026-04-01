"""
precompute.py

Pre-compute (z, x, y) pairs using the frozen pixelMeanFlow generator and
save them as sharded .pt files for fast dataset-based training.

Storage estimate (float16):
    ~768 KB per pair  →  ~384 GB for 500 K pairs

Usage (single GPU):
    python precompute.py --ckpt weights/pMF-B-16.pt --out_dir data/pairs_500K

Usage (resume — counts existing shards and generates only remaining):
    python precompute.py --ckpt weights/pMF-B-16.pt --out_dir data/pairs_500K --resume

Usage (multi-GPU):
    torchrun --nproc_per_node=2 precompute.py \
        --ckpt weights/pMF-B-16.pt --out_dir data/pairs_500K --num_samples 500000
"""

import argparse
import glob
import os

import torch
import torch.distributed as dist

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from pmf import pixelMeanFlow
from inverse.utils import decode_latent


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------

def setup_dist():
    if 'LOCAL_RANK' in os.environ:
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl')
        return local_rank, dist.get_rank(), dist.get_world_size()
    return 0, 0, 1


def is_main(rank):
    return rank == 0


def count_existing_pairs(out_dir, shard_size):
    """Count total pairs already saved across all shards in out_dir."""
    shards = glob.glob(os.path.join(out_dir, 'shard_r*.pt'))
    return len(shards) * shard_size


def next_shard_index(out_dir, rank):
    """Return the next shard index to write for this rank."""
    existing = glob.glob(os.path.join(out_dir, f'shard_r{rank:02d}_*.pt'))
    if not existing:
        return 0
    indices = [int(os.path.basename(f).split('_')[2].split('.')[0]) for f in existing]
    return max(indices) + 1


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    local_rank, rank, world_size = setup_dist()
    device = torch.device('cuda', local_rank)

    # ---- load frozen generator ----
    pmf = pixelMeanFlow(args.model, img_size=16 * int(args.model.split('_')[-1]))
    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    pmf.load_state_dict(ckpt, strict=False)
    pmf = pmf.to(device).eval()
    for p in pmf.parameters():
        p.requires_grad_(False)
    if is_main(rank):
        print(f"Generator loaded: {args.model}  img_size={pmf.img_size}")

    os.makedirs(args.out_dir, exist_ok=True)
    shard_size = args.shard_size

    # ---- figure out how many pairs remain ----
    target = args.num_samples
    if args.resume:
        already_done = count_existing_pairs(args.out_dir, shard_size)
        remaining_total = max(0, target - already_done)
        if is_main(rank):
            print(f"Resume: {already_done:,} pairs already exist, "
                  f"{remaining_total:,} remaining to reach {target:,}")
    else:
        remaining_total = target

    if remaining_total <= 0:
        if is_main(rank):
            print("Target already reached. Nothing to do.")
        return

    # split remaining work across ranks
    per_rank = (remaining_total + world_size - 1) // world_size
    my_total = min(per_rank, remaining_total - rank * per_rank)

    if my_total <= 0:
        print(f"[rank {rank}] Nothing to do.")
        return

    # continue shard numbering from where this rank left off
    shard_start = next_shard_index(args.out_dir, rank) if args.resume else 0
    num_shards  = (my_total + shard_size - 1) // shard_size

    if is_main(rank):
        storage_gb = remaining_total * 2 * pmf.img_channels * pmf.img_size ** 2 * 2 / 1e9
        print(f"Generating {remaining_total:,} more pairs  |  "
              f"~{storage_gb:.1f} GB  |  "
              f"{world_size} GPU(s)  |  shard_size={shard_size}")

    pbar = tqdm(total=my_total, unit='pairs', desc=f'rank {rank}',
                position=rank) if tqdm is not None else None

    generated = 0
    for shard_idx in range(shard_start, shard_start + num_shards):
        n = min(shard_size, my_total - generated)

        z_list, x_list, y_list = [], [], []
        remaining = n

        while remaining > 0:
            bsz = min(args.batch_size, remaining)

            z = torch.randn(bsz, pmf.img_channels, pmf.img_size, pmf.img_size,
                            dtype=pmf.dtype, device=device)
            y = torch.randint(0, pmf.num_classes, (bsz,),
                              dtype=torch.int32, device=device)

            with torch.no_grad():
                x = decode_latent(pmf, z, args.num_steps, args.cfg_omega,
                                  args.interval_min, args.interval_max, y)

            z_list.append(z.half().cpu())
            x_list.append(x.half().cpu())
            y_list.append(y.cpu())
            if pbar is not None:
                pbar.update(bsz)
            remaining -= bsz

        shard = {
            'z': torch.cat(z_list, dim=0),
            'x': torch.cat(x_list, dim=0),
            'y': torch.cat(y_list, dim=0),
        }
        fname = os.path.join(args.out_dir, f'shard_r{rank:02d}_{shard_idx:05d}.pt')
        torch.save(shard, fname)

        generated += n
        if pbar is None:
            print(f"[rank {rank}] shard {shard_idx+1}  "
                  f"({generated:,}/{my_total:,})  →  {fname}")

    if pbar is not None:
        pbar.close()

    if dist.is_initialized():
        dist.barrier()

    if is_main(rank):
        total_shards = sum(1 for f in os.listdir(args.out_dir) if f.endswith('.pt'))
        total_pairs  = total_shards * shard_size
        print(f"\nDone. {total_shards} shards  (~{total_pairs:,} pairs) in {args.out_dir}")

    if dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt',        required=True,  help='Path to pMF checkpoint')
    p.add_argument('--out_dir',     required=True,  help='Output directory for shards')
    p.add_argument('--model',       default='pmfDiT_B_16')
    p.add_argument('--num_samples', type=int,   default=500_000)
    p.add_argument('--resume',      action='store_true',
                   help='Continue from existing shards, generate only remaining pairs')
    p.add_argument('--batch_size',  type=int,   default=128,
                   help='Batch size per GPU during generation')
    p.add_argument('--shard_size',  type=int,   default=5_000,
                   help='Pairs per shard file')
    # sampling params (should match training config)
    p.add_argument('--num_steps',    type=int,   default=1)
    p.add_argument('--cfg_omega',    type=float, default=7.5)
    p.add_argument('--interval_min', type=float, default=0.1)
    p.add_argument('--interval_max', type=float, default=0.8)
    return p.parse_args()


if __name__ == '__main__':
    main(get_args())
