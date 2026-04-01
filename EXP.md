# Reverse-Inference Experiments for a Frozen Mean-Flow Generator

This document contains:
1. A **Claude-ready implementation prompt**
2. **YAML config templates** for all experiments
3. A full specification of losses, metrics, logging, checkpoints, and outputs

---

# 1. Claude-Ready Implementation Prompt

## Task

Implement a training and evaluation pipeline for learning inverse models of a **frozen pretrained mean-flow generator** `G`.

The generator maps latent noise vectors `z ~ N(0, I)` to images `x = G(z)`.

The goal is to compare multiple inverse-model training objectives to understand:
- whether exact latent recovery is possible or useful,
- whether image-consistent inversion is better than strict latent regression,
- whether prior-regularized inversion gives a more meaningful latent space.

The code should be clean, modular, and easy to extend.

---

## Core Setup

At every training step:
1. Sample latent `z ~ N(0, I)`
2. Generate image `x = G(z)` using the frozen pretrained mean-flow generator
3. Feed `x` into a trainable inverse network `E`
4. Depending on the experiment:
   - deterministic inverse outputs `z_hat`
   - variational inverse outputs `mu, logvar`, then sample `z_hat = mu + std * eps`
5. Decode predicted latent through the same frozen generator:
   - `x_hat = G(z_hat)`

The generator `G` must remain frozen throughout all experiments.

---

## Experiments to Implement

### Exp0: Optimization-based inversion baseline
This is an evaluation-only baseline, not a learned model.

Given a generated image `x = G(z)`, solve directly for a latent `z_opt` using optimization:

`z_opt = argmin ||G(z_opt) - x||^2`

This baseline is important for comparison against the learned inverse.

---

### Exp1: Latent-only inverse
Inverse network is deterministic and outputs `z_hat`.

Loss:

`L = L_z`

where:

`L_z = ||z_hat - z||^2`

Purpose:
- test whether direct latent regression alone can recover the original seed.

---

### Exp2: Latent + image inverse
Inverse network is deterministic and outputs `z_hat`.

Loss:

`L = L_z + lambda_x * L_x`

where:

`L_z = ||z_hat - z||^2`

`L_x = ||G(z_hat) - G(z)||^2`

Purpose:
- test whether image-space consistency helps exact latent recovery.

Make `lambda_x` configurable.
Suggested sweep:
- `0.1`
- `1.0`
- `10.0`

---

### Exp3: Image-only inverse
Inverse network is deterministic and outputs `z_hat`.

Loss:

`L = L_x`

where:

`L_x = ||G(z_hat) - G(z)||^2`

Purpose:
- learn a valid inverse latent without forcing it to equal the exact original latent.

---

### Exp4: Variational inverse
Inverse network outputs `mu, logvar`.
Sample:

`z_hat = mu + std * eps`

Loss:

`L = L_x + beta * L_kl`

where:

`L_x = ||G(z_hat) - G(z)||^2`

`L_kl = KL( N(mu, diag(sigma^2)) || N(0, I) )`

Equivalent KL formula using `mu, logvar`:

`L_kl = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))`

Purpose:
- learn a canonical prior-regularized latent that reconstructs the image while staying near the Gaussian prior.

Make `beta` configurable.
Suggested sweep:
- `1e-5`
- `1e-4`
- `1e-3`
- `1e-2`

---

## Implementation Requirements

### Generator
- Load a pretrained mean-flow generator `G`
- Freeze all parameters
- No optimizer should update `G`

### Inverse Network
Support two modes:

#### Deterministic mode
- input: image `x`
- output: latent `z_hat`

#### Variational mode
- input: image `x`
- output: `mu`, `logvar`
- sample latent with reparameterization trick

Architecture can be similar to the mean-flow model if convenient, but it should be modular.

---

## Loss Definitions

### Latent loss
`L_z = mean((z_hat - z)^2)`

### Image reconstruction loss
Default implementation:
`L_x = mean((x_hat - x)^2)`

Please make it easy to later swap between:
- L2
- L1
- or a weighted combination

### KL loss
For variational inverse only:
`L_kl = mean(-0.5 * sum(1 + logvar - mu^2 - exp(logvar), dim=latent_dim))`

---

## Training Requirements

### Training length
- Train each learned experiment for **100K iterations**

### Optimizer
- Use Adam or AdamW
- Learning rate configurable
- Suggested default: `1e-4`

### Batch size
- Configurable
- Keep implementation compatible with GPU memory constraints

### Checkpointing
Save:
- latest checkpoint
- best checkpoint by validation image reconstruction loss
- best checkpoint by validation latent loss where applicable

Checkpoint frequency:
- every `5000` iterations

### Logging frequency
- scalar logging every `100` iterations
- image logging every `1000` iterations
- validation every `2000` or `5000` iterations

---

## What to Log During Training

### Always log
- total loss

### Exp1
- `L_z`

### Exp2
- `L_z`
- `L_x`

### Exp3
- `L_x`

### Exp4
- `L_x`
- `L_kl`
- total loss

---

## Additional Latent Statistics to Log

For all learned experiments, log:
- mean of predicted latent dimensions
- std of predicted latent dimensions
- average latent norm `||z_hat||`
- cosine similarity between `z` and `z_hat` whenever ground-truth `z` is available

For Exp4 additionally log:
- mean of `mu`
- mean of `std`
- optional covariance summary if feasible

---

## Images to Save

At image logging intervals, save:
- ground-truth image `x = G(z)`
- reconstructed image `x_hat = G(z_hat)`
- absolute pixel difference `|x - x_hat|`

Save them as side-by-side grids.

For experiments with latent supervision, also log per-sample latent error when convenient.

---

## Evaluation Protocol

Use a held-out test set of random latent samples.
Suggested size:
- `1000` or `5000` samples

For each test sample:
1. sample `z ~ N(0, I)`
2. generate `x = G(z)`
3. infer `z_hat`
4. decode `x_hat = G(z_hat)`

For Exp4, also evaluate using the posterior mean `mu` as the deterministic latent representative if useful.

---

## Evaluation Metrics

### Reconstruction metrics (all experiments)
- image MSE
- image L1
- PSNR
- SSIM if convenient

### Latent recovery metrics (especially Exp1 and Exp2)
- latent MSE
- cosine similarity
- norm error `abs(||z|| - ||z_hat||)`

### Prior geometry metrics (especially Exp3 and Exp4)
- per-dimension mean of inferred latents
- per-dimension std of inferred latents
- latent norm histogram
- covariance diagnostics
- optional QQ plots against Gaussian
- optional PCA spectrum

---

## Additional Diagnostics to Implement

### 1. Interpolation test
Given two generated images:
- `x1 = G(z1)`
- `x2 = G(z2)`

Infer:
- `z1_hat = E(x1)`
- `z2_hat = E(x2)`

Interpolate in latent space:
- `z_alpha = (1 - alpha) * z1_hat + alpha * z2_hat`

Decode all interpolated latents and save interpolation grids.

Purpose:
- inspect smoothness and latent geometry.

---

### 2. Perturbation sensitivity test
For a test image, perturb inferred latent slightly and decode.

Purpose:
- inspect whether inferred latents lie in stable meaningful regions.

---

### 3. Optimization refinement from predicted latent
Use the learned inverse latent as initialization for optimization-based inversion.
Compare against random initialization.

Measure:
- final reconstruction error
- speed of convergence

Purpose:
- test whether the learned inverse is a useful initialization for exact inversion.

---

## Outputs and Folder Structure

Use a structure like:

```text
project_root/
  configs/
    exp1_lz.yaml
    exp2_lz_lx.yaml
    exp3_lx.yaml
    exp4_lx_kl.yaml

  checkpoints/
    exp1/
    exp2/
    exp3/
    exp4/

  logs/
    exp1/
    exp2/
    exp3/
    exp4/

  outputs/
    exp0/
    exp1/
    exp2/
    exp3/
    exp4/
      train_images/
      val_images/
      test_images/
      metrics.json
      summary.json
```

---

## Experiment Summary Table

Please ensure final evaluation produces a comparison table across experiments with at least:
- latent MSE
- cosine similarity
- image MSE
- image L1
- PSNR
- average latent norm
- any prior geometry statistics implemented

---

## Code Quality Requirements

- keep generator and inverse model code separate
- support experiment selection through config files
- avoid hardcoding experiment-specific logic where possible
- structure losses and metrics cleanly so new ablations can be added easily
- save all outputs reproducibly

---

## Minimal Success Criteria

The implementation is successful if it can:
1. train Exp1 through Exp4 for 100K iterations each,
2. run Exp0 optimization-based inversion baseline,
3. save checkpoints, loss curves, and image outputs,
4. evaluate all experiments on held-out random latent/image pairs,
5. output a final comparison summary table.

---

# 2. Experiment Tables

## Table A: Experiment Definitions

| Exp ID | Inverse Type | Total Loss | Notes |
|---|---|---|---|
| Exp0 | none | optimize `z` directly to minimize `||G(z)-x||^2` | baseline only |
| Exp1 | deterministic | `L = L_z` | exact latent regression |
| Exp2 | deterministic | `L = L_z + lambda_x * L_x` | latent + reconstruction |
| Exp3 | deterministic | `L = L_x` | image-only amortized inversion |
| Exp4 | variational | `L = L_x + beta * L_kl` | prior-regularized inversion |

## Table B: Loss Terms

| Loss | Formula | Used In |
|---|---|---|
| `L_z` | `||z_hat - z||^2` | Exp1, Exp2 |
| `L_x` | `||G(z_hat) - G(z)||^2` | Exp2, Exp3, Exp4 |
| `L_kl` | `KL(q(z|x) || N(0, I))` | Exp4 |

## Table C: Metrics

| Metric | Exp1 | Exp2 | Exp3 | Exp4 |
|---|---|---|---|---|
| latent MSE | yes | yes | optional | optional |
| cosine similarity | yes | yes | optional | optional |
| image MSE | yes | yes | yes | yes |
| image L1 | yes | yes | yes | yes |
| PSNR | yes | yes | yes | yes |
| latent mean/std stats | yes | yes | yes | yes |
| latent norm histogram | yes | yes | yes | yes |
| interpolation qualitative | yes | yes | yes | yes |
| optimization refinement test | yes | yes | yes | yes |

---

# 3. YAML Config Templates

Below are starter YAML templates. Adjust paths and model-specific details as needed.

## 3.1 Shared/Common Template

```yaml
project_name: meanflow_inverse
seed: 42

generator:
  checkpoint_path: /path/to/frozen_generator.ckpt
  frozen: true
  latent_dim: 512
  image_size: 256

inverse_model:
  architecture: inverse_backbone
  mode: deterministic   # deterministic or variational
  hidden_dim: 1024

training:
  num_steps: 100000
  batch_size: 16
  lr: 1.0e-4
  optimizer: adamw
  weight_decay: 0.0
  grad_clip_norm: 1.0
  device: cuda

logging:
  scalar_every: 100
  image_every: 1000
  checkpoint_every: 5000
  val_every: 5000
  num_visualization_samples: 8

validation:
  num_val_samples: 512

 evaluation:
  num_test_samples: 1000
  run_interpolation: true
  run_perturbation: true
  run_refinement_test: true

loss:
  image_loss_type: l2   # l1 or l2
  lambda_x: 1.0
  beta_kl: 1.0e-4

output:
  root_dir: ./outputs
  save_train_images: true
  save_val_images: true
  save_test_images: true
```

---

## 3.2 Exp1: Latent-Only Inverse

```yaml
project_name: exp1_lz
seed: 42

generator:
  checkpoint_path: /path/to/frozen_generator.ckpt
  frozen: true
  latent_dim: 512
  image_size: 256

inverse_model:
  architecture: inverse_backbone
  mode: deterministic
  hidden_dim: 1024

training:
  num_steps: 100000
  batch_size: 16
  lr: 1.0e-4
  optimizer: adamw
  weight_decay: 0.0
  grad_clip_norm: 1.0
  device: cuda

logging:
  scalar_every: 100
  image_every: 1000
  checkpoint_every: 5000
  val_every: 5000
  num_visualization_samples: 8

validation:
  num_val_samples: 512

 evaluation:
  num_test_samples: 1000
  run_interpolation: true
  run_perturbation: true
  run_refinement_test: true

experiment:
  id: exp1
  name: latent_only

loss:
  use_lz: true
  use_lx: false
  use_kl: false
  image_loss_type: l2
  lambda_x: 0.0
  beta_kl: 0.0

output:
  root_dir: ./outputs/exp1
```

---

## 3.3 Exp2: Latent + Image Inverse

```yaml
project_name: exp2_lz_lx
seed: 42

generator:
  checkpoint_path: /path/to/frozen_generator.ckpt
  frozen: true
  latent_dim: 512
  image_size: 256

inverse_model:
  architecture: inverse_backbone
  mode: deterministic
  hidden_dim: 1024

training:
  num_steps: 100000
  batch_size: 16
  lr: 1.0e-4
  optimizer: adamw
  weight_decay: 0.0
  grad_clip_norm: 1.0
  device: cuda

logging:
  scalar_every: 100
  image_every: 1000
  checkpoint_every: 5000
  val_every: 5000
  num_visualization_samples: 8

validation:
  num_val_samples: 512

 evaluation:
  num_test_samples: 1000
  run_interpolation: true
  run_perturbation: true
  run_refinement_test: true

experiment:
  id: exp2
  name: latent_plus_image

loss:
  use_lz: true
  use_lx: true
  use_kl: false
  image_loss_type: l2
  lambda_x: 1.0
  beta_kl: 0.0

output:
  root_dir: ./outputs/exp2
```

---

## 3.4 Exp3: Image-Only Inverse

```yaml
project_name: exp3_lx
seed: 42

generator:
  checkpoint_path: /path/to/frozen_generator.ckpt
  frozen: true
  latent_dim: 512
  image_size: 256

inverse_model:
  architecture: inverse_backbone
  mode: deterministic
  hidden_dim: 1024

training:
  num_steps: 100000
  batch_size: 16
  lr: 1.0e-4
  optimizer: adamw
  weight_decay: 0.0
  grad_clip_norm: 1.0
  device: cuda

logging:
  scalar_every: 100
  image_every: 1000
  checkpoint_every: 5000
  val_every: 5000
  num_visualization_samples: 8

validation:
  num_val_samples: 512

 evaluation:
  num_test_samples: 1000
  run_interpolation: true
  run_perturbation: true
  run_refinement_test: true

experiment:
  id: exp3
  name: image_only

loss:
  use_lz: false
  use_lx: true
  use_kl: false
  image_loss_type: l2
  lambda_x: 1.0
  beta_kl: 0.0

output:
  root_dir: ./outputs/exp3
```

---

## 3.5 Exp4: Variational Inverse

```yaml
project_name: exp4_lx_kl
seed: 42

generator:
  checkpoint_path: /path/to/frozen_generator.ckpt
  frozen: true
  latent_dim: 512
  image_size: 256

inverse_model:
  architecture: inverse_backbone
  mode: variational
  hidden_dim: 1024

training:
  num_steps: 100000
  batch_size: 16
  lr: 1.0e-4
  optimizer: adamw
  weight_decay: 0.0
  grad_clip_norm: 1.0
  device: cuda

logging:
  scalar_every: 100
  image_every: 1000
  checkpoint_every: 5000
  val_every: 5000
  num_visualization_samples: 8

validation:
  num_val_samples: 512

 evaluation:
  num_test_samples: 1000
  run_interpolation: true
  run_perturbation: true
  run_refinement_test: true

experiment:
  id: exp4
  name: variational_image_plus_kl

loss:
  use_lz: false
  use_lx: true
  use_kl: true
  image_loss_type: l2
  lambda_x: 1.0
  beta_kl: 1.0e-4

output:
  root_dir: ./outputs/exp4
```

---

## 3.6 Exp0: Optimization-Based Inversion Baseline

```yaml
project_name: exp0_opt_inversion
seed: 42

generator:
  checkpoint_path: /path/to/frozen_generator.ckpt
  frozen: true
  latent_dim: 512
  image_size: 256

optimization_baseline:
  enabled: true
  num_test_samples: 1000
  num_optimization_steps: 500
  lr: 1.0e-2
  init_mode: random   # random or zeros or predicted
  image_loss_type: l2

output:
  root_dir: ./outputs/exp0
```

---

# 4. Notes for Claude

- Please preserve experiment modularity.
- All experiments should share as much code as possible.
- The generator must remain frozen.
- Save both scalar logs and qualitative outputs.
- Produce a final summary table comparing all experiments.
- Keep the code extensible for future ablations such as:
  - `L_x + KL + weak L_z`
  - LPIPS/perceptual loss
  - different inverse architectures
  - different latent dimensions
  - initialization of optimization baseline from predicted inverse latents

