"""Dataset for precomputed (z, x, y) pairs."""
import glob
import os
import random

import torch
from torch.utils.data import IterableDataset


class ShardedPairDataset(IterableDataset):
    """
    Streams (z, x, y) pairs from sharded .pt files produced by precompute.py.

    Each shard contains:
        'z': float16 (N, C, H, W)  — ground-truth noise
        'x': float16 (N, C, H, W)  — generated image
        'y': int32   (N,)           — class labels

    Shards are shuffled each epoch; within each shard samples are shuffled.
    Compatible with DistributedDataParallel via worker-level shard splitting.
    """

    def __init__(self, data_dir: str, shuffle: bool = True):
        super().__init__()
        self.shards = sorted(glob.glob(os.path.join(data_dir, '*.pt')))
        if not self.shards:
            raise FileNotFoundError(f"No .pt shards found in {data_dir}")
        self.shuffle = shuffle

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        shards = list(self.shards)
        if self.shuffle:
            random.shuffle(shards)

        # split shards across DataLoader workers
        if worker_info is not None:
            shards = shards[worker_info.id::worker_info.num_workers]

        for path in shards:
            shard = torch.load(path, map_location='cpu', weights_only=True)
            z = shard['z'].float()   # float16 → float32
            x = shard['x'].float()
            y = shard['y']
            n = z.shape[0]

            indices = list(range(n))
            if self.shuffle:
                random.shuffle(indices)

            for i in indices:
                if torch.isnan(x[i]).any() or torch.isnan(z[i]).any():
                    continue  # skip corrupted samples
                yield z[i], x[i], y[i]
