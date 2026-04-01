import matplotlib
matplotlib.use('Agg')
import torch
import matplotlib.pyplot as plt
import numpy as np

shard = torch.load('/work/hdd/bfaz/ctalegaonkar/pMF/data/pairs_1M/shard_r00_00000.pt',
                   map_location='cpu', weights_only=True)

z = shard['z'].float()
x = shard['x'].float()
y = shard['y']

print(f"Shard size : {z.shape[0]:,} pairs")
print(f"z  shape   : {z.shape}  dtype: {shard['z'].dtype}  range: [{z.min():.2f}, {z.max():.2f}]")
print(f"x  shape   : {x.shape}  dtype: {shard['x'].dtype}  range: [{x.min():.2f}, {x.max():.2f}]")
print(f"y  shape   : {y.shape}  unique classes: {y.unique().numel()}")


def to_rgb(t):
    img = t.numpy().transpose(1, 2, 0)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    return (img * 255).clip(0, 255).astype(np.uint8)


# ---- single pair ----
idx = 0
fig, axes = plt.subplots(1, 3, figsize=(14, 5))

axes[0].imshow(to_rgb(z[idx]))
axes[0].set_title(f'Noise z  (class {y[idx].item()})\nmean={z[idx].mean():.3f}  std={z[idx].std():.3f}')
axes[0].axis('off')

axes[1].imshow(to_rgb(x[idx]))
axes[1].set_title(f'Generated image x\nrange [{x[idx].min():.2f}, {x[idx].max():.2f}]')
axes[1].axis('off')

for c, col in enumerate(['r', 'g', 'b']):
    axes[2].hist(z[idx, c].numpy().ravel(), bins=60, alpha=0.5, color=col, label=f'ch{c}')
axes[2].set_title('Noise z — channel histograms')
axes[2].set_xlabel('value')
axes[2].legend()

plt.tight_layout()
plt.savefig('inspect_single_pair.png', dpi=150)
print("Saved inspect_single_pair.png")

# ---- grid of 8 pairs ----
n = 8
fig, axes = plt.subplots(2, n, figsize=(2.5 * n, 6))

for i in range(n):
    axes[0, i].imshow(to_rgb(z[i]))
    axes[0, i].set_title(f'z[{i}]', fontsize=8)
    axes[0, i].axis('off')
    axes[1, i].imshow(to_rgb(x[i]))
    axes[1, i].set_title(f'x[{i}]  y={y[i].item()}', fontsize=8)
    axes[1, i].axis('off')

axes[0, 0].set_ylabel('noise z', fontsize=9)
axes[1, 0].set_ylabel('image x', fontsize=9)
plt.suptitle('Precomputed (z, x) pairs — first 8 in shard', fontsize=11)
plt.tight_layout()
plt.savefig('inspect_grid.png', dpi=150)
print("Saved inspect_grid.png")
