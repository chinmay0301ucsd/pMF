"""
Inverse model: image → latent (z_hat), using the same pmfDiT architecture
as the forward model.

Accepts an optional class label y. If y is None, falls back to the null token
(unconditional). Pass y when the class is known for better reconstruction.

Deterministic mode:  forward(x, y) → z_hat
Variational mode:    forward(x, y) → (mu, logvar, z_hat)
  - u-head output is treated as mu
  - v-head output is treated as logvar
  - z_hat is sampled via the reparameterisation trick
"""
import torch
import torch.nn as nn

from models import pmfDiT as pmfDiT_module


class InverseModel(nn.Module):
    """
    Wraps a pmfDiT network to infer latent from image.
    Fixed conditioning: t = h = 1, omega = t_min = 0, t_max = 1.
    Class label: pass y for conditional inference, or None for unconditional (null token).
    """

    def __init__(
        self,
        model_str: str,
        img_size: int,
        img_channels: int,
        num_classes: int,
        mode: str = 'deterministic',   # 'deterministic' | 'variational'
    ):
        super().__init__()
        assert mode in ('deterministic', 'variational'), \
            f"mode must be 'deterministic' or 'variational', got {mode}"

        self.mode = mode
        self.num_classes = num_classes
        self.null_label = num_classes   # null token index = num_classes
        net_fn = getattr(pmfDiT_module, model_str)
        self.net = net_fn(
            input_size=img_size,
            in_channels=img_channels,
            num_classes=num_classes,
            eval_mode=True,
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor = None):
        """
        Args:
            x: image tensor (B, C, H, W)
            y: class labels (B,) int32. If None, uses null token (unconditional).
        Returns:
            deterministic: z_hat  (B, C, H, W)
            variational:   (mu, logvar, z_hat)  each (B, C, H, W)
        """
        bsz = x.shape[0]
        device, dtype = x.device, x.dtype
        ones  = torch.ones(bsz,  dtype=dtype, device=device)
        zeros = torch.zeros(bsz, dtype=dtype, device=device)
        if y is None:
            y = torch.full((bsz,), self.null_label, dtype=torch.int32, device=device)

        def _check(name, t):
            if torch.isnan(t).any() or torch.isinf(t).any():
                print(f"  [NaN/Inf] {name}: range=[{t.min().item():.3f}, {t.max().item():.3f}]")

        _check("x input", x)
        _check("ones", ones)
        _check("zeros", zeros)

        u, v = self.net(x, ones, ones, ones, zeros, ones, y)
        _check("u output", u)

        if self.mode == 'deterministic':
            return u  # z_hat

        # variational: u → mu, v → logvar
        mu, logvar = u, v
        std = (0.5 * logvar).exp()
        eps = torch.randn_like(mu)
        z_hat = mu + std * eps
        return mu, logvar, z_hat
