import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from utils.torch_util import BatchGenerator


# ---------------------------------------------------------------------------
# Internal helper (Subskill 1)
# ---------------------------------------------------------------------------

def _extract_latent(model, image, label, num_steps, omega, t_min, t_max,
                    num_iters=100, lr=0.01):
    """
    Find the noise vector z that, when passed through the model sampling loop,
    reconstructs `image`. Optimizes z with Adam while keeping the model frozen.

    Args:
        model: pixelMeanFlow instance
        image: target image tensor of shape (1, C, H, W), normalized to [-1, 1]
        label: class label tensor of shape (1,), dtype int32
        num_steps, omega, t_min, t_max: generation parameters
        num_iters: number of Adam optimization iterations
        lr: Adam learning rate
    Returns:
        z: optimized noise vector (1, C, H, W), detached
    """
    device = image.device
    dtype = model.dtype

    z = torch.randn_like(image, dtype=dtype).requires_grad_(True)
    optimizer = torch.optim.Adam([z], lr=lr)

    omega_val = torch.tensor(omega, dtype=dtype, device=device)
    t_min_val = torch.tensor(t_min, dtype=dtype, device=device)
    t_max_val = torch.tensor(t_max, dtype=dtype, device=device)

    for _ in range(num_iters):
        optimizer.zero_grad()

        z_t = z * model.noise_scale
        bsz = z_t.shape[0]
        t_steps = torch.linspace(1.0, 0.0, num_steps + 1, dtype=dtype, device=device)
        omega_b = omega_val.expand(bsz)
        t_min_b = t_min_val.expand(bsz)
        t_max_b = t_max_val.expand(bsz)

        for i in range(num_steps):
            t_i = t_steps[i].expand(bsz)
            r_i = t_steps[i + 1].expand(bsz)
            u = model.u_fn(z_t, t_i, t_i - r_i, omega_b, t_min_b, t_max_b, y=label)[0]
            z_t = z_t - (t_i - r_i)[:, None, None, None] * u

        loss = F.mse_loss(z_t, image)
        loss.backward()
        optimizer.step()

    return z.detach()


# ---------------------------------------------------------------------------
# Public function 1 (Subskills 1 + 2)
# ---------------------------------------------------------------------------

def get_class_direction(model, class_id_a, class_id_b,
                        num_steps, omega, t_min, t_max,
                        n_images=100, batch_size=16, seed=42,
                        extract_iters=100, extract_lr=0.01):
    """
    Sample images from two classes, extract their latent noise vectors via
    optimization, and compute the direction between the per-class mean latents.

    Args:
        model: pixelMeanFlow instance (already on device, eval mode)
        class_id_a: integer class ID for the source class
        class_id_b: integer class ID for the target class
        num_steps, omega, t_min, t_max: generation / latent-extraction parameters
        n_images: number of images to sample per class (default 100)
        batch_size: generation batch size
        seed: base seed for image generation
        extract_iters: optimization iterations for _extract_latent
        extract_lr: learning rate for _extract_latent
    Returns:
        direction: (C, H, W) tensor — vector from mean_a to mean_b in latent space
        mean_a: (C, H, W) tensor — mean latent for class_id_a
        mean_b: (C, H, W) tensor — mean latent for class_id_b
    """
    device = next(model.parameters()).device
    dtype = model.dtype
    model.eval()

    def _collect_latents(class_id):
        latents = []
        label_1 = torch.tensor([class_id], dtype=torch.int32, device=device)

        # --- generate images for this class ---
        generated = []
        for start in range(0, n_images, batch_size):
            bsz = min(batch_size, n_images - start)
            seeds = (torch.arange(start, start + bsz) + seed * 10000).tolist()
            labels = torch.full((bsz,), class_id, dtype=torch.int32, device=device)
            rng = BatchGenerator(device=device, seeds=seeds)
            with torch.no_grad():
                imgs = model.generate(
                    n_sample=bsz,
                    rng=rng,
                    num_steps=num_steps,
                    omega=omega,
                    t_min=t_min,
                    t_max=t_max,
                    labels=labels,
                )
            generated.append(imgs)
        generated = torch.cat(generated, dim=0)  # (n_images, C, H, W)

        # --- extract latent for every generated image ---
        for img in generated:
            z = _extract_latent(
                model, img.unsqueeze(0), label_1,
                num_steps, omega, t_min, t_max,
                num_iters=extract_iters, lr=extract_lr,
            )
            latents.append(z.squeeze(0))  # (C, H, W)

        return torch.stack(latents)  # (n_images, C, H, W)

    latents_a = _collect_latents(class_id_a)
    latents_b = _collect_latents(class_id_b)

    mean_a = latents_a.mean(dim=0)
    mean_b = latents_b.mean(dim=0)
    direction = mean_b - mean_a

    return direction, mean_a, mean_b


# ---------------------------------------------------------------------------
# Public function 2 (Subskill 3)
# ---------------------------------------------------------------------------

def interpolate_classes(model, latent, direction, label,
                        num_steps, omega, t_min, t_max,
                        scales=None, output_dir='interpolation_outputs'):
    """
    Interpolate in latent space along `direction`, generate an image at each
    scale, and save results to `output_dir`.

    Args:
        model: pixelMeanFlow instance (already on device, eval mode)
        latent: starting noise vector, shape (C, H, W) or (1, C, H, W)
        direction: direction vector in latent space, same spatial shape as latent
        label: integer class label used during generation
        num_steps, omega, t_min, t_max: generation parameters
        scales: list/tensor of scale factors applied to `direction`;
                defaults to torch.linspace(0.0, 1.0, 10)
        output_dir: folder where interpolated images are saved
    """
    os.makedirs(output_dir, exist_ok=True)

    device = next(model.parameters()).device
    dtype = model.dtype
    model.eval()

    if scales is None:
        scales = torch.linspace(0.0, 1.0, 10).tolist()

    if latent.dim() == 3:
        latent = latent.unsqueeze(0)  # (1, C, H, W)

    latent = latent.to(device=device, dtype=dtype)
    direction = direction.to(device=device, dtype=dtype)
    label_t = torch.tensor([label], dtype=torch.int32, device=device)

    omega_val = torch.tensor(omega, dtype=dtype, device=device)
    t_min_val = torch.tensor(t_min, dtype=dtype, device=device)
    t_max_val = torch.tensor(t_max, dtype=dtype, device=device)

    for idx, scale in enumerate(scales):
        z_interp = latent + float(scale) * direction  # (1, C, H, W)

        z_t = z_interp * model.noise_scale
        bsz = z_t.shape[0]
        t_steps = torch.linspace(1.0, 0.0, num_steps + 1, dtype=dtype, device=device)
        omega_b = omega_val.expand(bsz)
        t_min_b = t_min_val.expand(bsz)
        t_max_b = t_max_val.expand(bsz)

        with torch.no_grad():
            for i in range(num_steps):
                t_i = t_steps[i].expand(bsz)
                r_i = t_steps[i + 1].expand(bsz)
                u = model.u_fn(z_t, t_i, t_i - r_i, omega_b, t_min_b, t_max_b,
                               y=label_t)[0]
                z_t = z_t - (t_i - r_i)[:, None, None, None] * u

        # Denormalize [-1,1] → [0,255] and save
        img = z_t[0].cpu().float().numpy().transpose(1, 2, 0)  # H W C
        img = (img + 1) / 2
        img = np.round(np.clip(img * 255, 0, 255)).astype(np.uint8)
        save_path = os.path.join(output_dir, f'interp_{idx:03d}_scale{float(scale):.2f}.png')
        cv2.imwrite(save_path, img[:, :, ::-1])  # RGB → BGR for cv2

    print(f"Saved {len(scales)} interpolated images to '{output_dir}'")
