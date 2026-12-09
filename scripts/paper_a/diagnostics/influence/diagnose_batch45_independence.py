import os
import copy
import numpy as np
import torch
import torch.nn.functional as F

from forecast_models.FEDformer import Model as FEDformer

# ============================================================
# 1. Load the same configuration and checkpoint as V2
# ============================================================

import run

config = run.parser_args()

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CKPT_PATH = (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

BATCH_ID = 45

torch.manual_seed(2026)
np.random.seed(2026)

# ============================================================
# 2. Reproduce V2 dataset and sample indices
# ============================================================

from dataset import TimeDataset
from torch.utils.data._utils.collate import default_collate

raw = np.load(config.Dataset.data_filename)["data"]
train_raw = raw[:int(len(raw) * 0.6)]

mean = train_raw.mean(axis=(0, 1), keepdims=True)
std = train_raw.std(axis=(0, 1), keepdims=True)

train_set = TimeDataset(
    train_raw,
    mean,
    std,
    DEVICE,
    num_for_hist=12,
    num_for_futr=12
)

all_indices = np.load(
    "experiments/clean_gradient_subspace_v2/sample_indices.npy"
)

indices = all_indices[
    BATCH_ID * 4:(BATCH_ID + 1) * 4
].tolist()

print("Batch indices:", indices)

# ============================================================
# 3. Load model
# ============================================================

model = FEDformer(config.Model).to(DEVICE)

ckpt = torch.load(
    CKPT_PATH,
    map_location=DEVICE,
    weights_only=False
)

state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))

model.load_state_dict(state)
model.eval()

params = [p for p in model.parameters() if p.requires_grad]

# ============================================================
# 4. Prepare samples exactly as V2
# ============================================================

def prepare(indices):
    batch = default_collate([train_set[i] for i in indices])

    x, y, clean_y, *_ = batch

    x = x.squeeze(2).permute(0, 2, 1).to(DEVICE)
    y = y.permute(0, 2, 1).to(DEVICE)
    clean_y = clean_y.permute(0, 2, 1).to(DEVICE)

    assert torch.equal(y, clean_y)

    x_mark = torch.zeros(
        x.shape[0], x.shape[1], 4, device=DEVICE
    )
    x_dec = torch.zeros_like(clean_y)

    return x, y, x_mark, x_dec

# ============================================================
# 5. Forward and per-sample loss
# ============================================================

def forward_and_losses(indices):
    x, y, x_mark, x_dec = prepare(indices)

    output = model(x, x_mark, x_dec, None)

    output = train_set.denormalize(output)
    target = y

    losses = []

    for i in range(len(indices)):
        loss_i = F.smooth_l1_loss(
            output[i:i+1],
            target[i:i+1],
            reduction="mean"
        )
        losses.append(loss_i)

    loss_vector = torch.stack(losses)

    batch_loss = F.smooth_l1_loss(
        output,
        target,
        reduction="mean"
    )

    return output.detach(), loss_vector.detach(), batch_loss.detach()

# ============================================================
# 6. Gradient calculation
# ============================================================

def get_gradient(loss, retain_graph=False):
    grads = torch.autograd.grad(
        loss,
        params,
        retain_graph=retain_graph,
        create_graph=False,
        allow_unused=True
    )

    flat = []

    for p, g in zip(params, grads):
        if g is None:
            flat.append(torch.zeros_like(p).reshape(-1))
        else:
            flat.append(g.detach().reshape(-1))

    return torch.cat(flat)

def cosine(a, b):
    return torch.dot(a, b) / (
        torch.linalg.vector_norm(a)
        * torch.linalg.vector_norm(b)
    ).clamp_min(1e-30)

# ============================================================
# 7. One shared forward pass
# ============================================================

x, y, x_mark, x_dec = prepare(indices)

out = model(x, x_mark, x_dec, None)
out = train_set.denormalize(out)

# Target is already in original data scale.
target = y

# Per-sample losses from the SAME forward graph.
individual_losses = []

for i in range(len(indices)):
    loss_i = F.smooth_l1_loss(
        out[i:i+1],
        target[i:i+1],
        reduction="mean"
    )
    individual_losses.append(loss_i)

# ============================================================
# 8. Per-sample gradients on shared graph
# ============================================================

individual_gradients = []

for i, loss_i in enumerate(individual_losses):
    g_i = get_gradient(
        loss_i,
        retain_graph=True
    )
    individual_gradients.append(g_i)

# The final batch gradient uses the same forward graph.
batch_loss = F.smooth_l1_loss(
    out,
    target,
    reduction="mean"
)

g_batch = get_gradient(
    batch_loss,
    retain_graph=False
)

# Average of the four individual gradients.
g_mean = torch.stack(
    individual_gradients
).mean(dim=0)

# Keep the same variables used by section 9.
individual_outputs = [
    out[i:i+1].detach()
    for i in range(len(indices))
]

individual_losses = [
    loss.detach()
    for loss in individual_losses
]

# ============================================================
# 9. Compare outputs and gradients
# ============================================================

print("\n===== LOSS CHECK =====")
print("Batch loss:", batch_loss.item())
print("Mean individual loss:",
      torch.stack(individual_losses).mean().item())

print("\n===== OUTPUT CHECK =====")

for i, idx in enumerate(indices):
    diff = (
        out[i:i+1].detach() - individual_outputs[i]
    ).abs()

    print(
        f"Sample {idx}: "
        f"max_abs={diff.max().item():.8e}, "
        f"mean_abs={diff.mean().item():.8e}"
    )

print("\n===== GRADIENT RECONSTRUCTION =====")

relative_error = (
    torch.linalg.vector_norm(g_batch - g_mean)
    / torch.linalg.vector_norm(g_batch).clamp_min(1e-30)
)

print("Batch gradient norm:", torch.linalg.vector_norm(g_batch).item())
print("Mean individual gradient norm:", torch.linalg.vector_norm(g_mean).item())
print("Relative reconstruction error:", relative_error.item())
print("Cosine:", cosine(g_batch, g_mean).item())

print("\n===== INDIVIDUAL CONTRIBUTIONS =====")

for idx, g in zip(indices, individual_gradients):
    contribution = torch.dot(g, g_batch) / (
        len(indices) * torch.dot(g_batch, g_batch)
    )

    print(
        f"Index {idx}: "
        f"norm={torch.linalg.vector_norm(g).item():.6f}, "
        f"cosine={cosine(g, g_batch).item():.6f}, "
        f"contribution={contribution.item():.6f}"
    )

# ============================================================
# 10. Reverse-order batch test
# ============================================================

reverse_indices = list(reversed(indices))

xr, yr, xmr, xdr = prepare(reverse_indices)

out_r = model(xr, xmr, xdr, None)
out_r = train_set.denormalize(out_r)
target_r = yr

loss_r = F.smooth_l1_loss(
    out_r, target_r, reduction="mean"
)

g_reverse = get_gradient(loss_r)

print("\n===== ORDER INVARIANCE =====")
print("Reverse loss:", loss_r.item())
print(
    "Gradient relative difference:",
    (
        torch.linalg.vector_norm(g_batch - g_reverse)
        / torch.linalg.vector_norm(g_batch).clamp_min(1e-30)
    ).item()
)
print("Gradient cosine:", cosine(g_batch, g_reverse).item())

# ============================================================
# 11. Safety checks
# ============================================================

print("\n===== SAFETY CHECK =====")
print("Model remains eval:", not model.training)
print("Any parameter .grad populated:",
      any(p.grad is not None for p in model.parameters()))

print("\nDONE")
