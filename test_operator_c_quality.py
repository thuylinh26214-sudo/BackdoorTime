import numpy as np
import torch

from run import parser_args
from dataset import TimeDataset


# ============================================================
# 1. LOAD DATA
# ============================================================

config = parser_args()

raw = np.load(config.Dataset.data_filename)["data"]

train_end = int(0.6 * len(raw))
train_raw = raw[:train_end]

mean = np.mean(train_raw, axis=(0, 1))
std = np.std(train_raw, axis=(0, 1))

if len(mean.shape) == 1:
    mean, std = mean[0], std[0]

dataset = TimeDataset(
    train_raw,
    mean,
    std,
    "cpu",
    num_for_hist=12,
    num_for_futr=12
)

# Use exactly the first 500 windows for this quality test.
ys = []

for i in range(500):
    sample = dataset[i]
    ys.append(sample[1])

y = torch.stack(ys).squeeze(2).float()

assert y.shape == (500, 358, 12)
assert torch.isfinite(y).all()
assert (y >= 0).all()


# ============================================================
# 2. TRAINING RANGE
# ============================================================

train_values = torch.tensor(
    train_raw[:, :, 0],
    dtype=torch.float32
)

sensor_min = train_values.min(dim=0).values.view(1, 358, 1)
sensor_max = train_values.max(dim=0).values.view(1, 358, 1)


# ============================================================
# 3. OPERATOR C
# ============================================================

def operator_c(y, beta, eps=1e-12):

    original_dtype = y.dtype
    y64 = y.double()

    mu = y64.mean(dim=-1, keepdim=True)

    sigma = y64.std(
        dim=-1,
        keepdim=True,
        unbiased=False
    )

    z = (y64 - mu) / sigma.clamp_min(eps)
    z = torch.clamp(z, -8.0, 8.0)

    weights = torch.exp(beta * z)
    weighted = y64 * weights

    weighted_mean = weighted.mean(
        dim=-1,
        keepdim=True
    )

    scale = mu / weighted_mean.clamp_min(eps)

    target = torch.where(
        mu > eps,
        weighted * scale,
        y64
    )

    return target.to(original_dtype)


# ============================================================
# 4. EVALUATION
# ============================================================

print("=" * 85)
print("OPERATOR C: TARGET QUALITY")
print("=" * 85)

betas = [0.005, 0.01, 0.025, 0.05, 0.075, 0.1]

for beta in betas:

    target = operator_c(y, beta)

    assert torch.isfinite(target).all()

    mean_error = (
        target.double().mean(dim=-1)
        - y.double().mean(dim=-1)
    ).abs().max().item()

    reference_mean = y.double().mean(dim=-1).abs().max().item()
    relative_mean_error = mean_error / max(reference_mean, 1.0)

    negative_pct = (
        (target < 0).float().mean().item() * 100
    )

    outside_pct = (
        (
            (target < sensor_min) |
            (target > sensor_max)
        ).float().mean().item() * 100
    )

    clean_std = y.std(dim=-1, unbiased=False)
    target_std = target.std(dim=-1, unbiased=False)

    valid = clean_std > 1e-8

    ratios = target_std[valid] / clean_std[valid]

    mean_ratio = ratios.mean().item()
    median_ratio = ratios.median().item()
    p90_ratio = torch.quantile(ratios, 0.90).item()
    p95_ratio = torch.quantile(ratios, 0.95).item()
    max_ratio = ratios.max().item()

    above_2x_pct = (
        (ratios > 2.0).float().mean().item() * 100
    )

    unchanged_constant = torch.allclose(
        target[clean_std == 0],
        y[clean_std == 0],
        atol=1e-6,
        rtol=1e-6
    )

    print(f"\nBeta = {beta}")
    print(f"  Mean preservation max error: {mean_error:.10f}")
    print(f"  Relative mean error:         {relative_mean_error:.10e}")
    print(f"  Negative values:             {negative_pct:.6f}%")
    print(f"  Outside training range:      {outside_pct:.6f}%")
    print(f"  Std ratio mean:              {mean_ratio:.6f}")
    print(f"  Std ratio median:            {median_ratio:.6f}")
    print(f"  Std ratio P90:               {p90_ratio:.6f}")
    print(f"  Std ratio P95:               {p95_ratio:.6f}")
    print(f"  Std ratio max:               {max_ratio:.6f}")
    print(f"  Sequences with ratio > 2x:   {above_2x_pct:.4f}%")
    print(f"  Constant sequences unchanged: {unchanged_constant}")

    assert relative_mean_error < 1e-6
    assert negative_pct == 0.0
    assert unchanged_constant

print("\nPASS: Operator C quality checks completed.")
