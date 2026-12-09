import os
import csv
import random
import statistics
import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import default_collate
from run import parser_args
from dataset import TimeDataset
from forecast_models import FEDformer


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 2026
BATCH_SIZE = 4
NUM_BATCHES = 20
MIN_INDEX_DISTANCE = 24

ALPHAS = [1.05, 1.2, 1.5, 2.0]
BETAS = [0.005, 0.01, 0.025]

OPERATORS = [
    "A_mean_preserving",
    "B_amplitude_scaling",
    "C_positive_weighting"
]

CHECKPOINT_PATH = (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

OUTPUT_DIR = "experiments/functional_operator_abc"

os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. LOAD DATA
# ============================================================

config = parser_args()

assert config.dataset == "PEMS03"
assert config.model_name == "FEDformer"

raw_data = np.load(config.Dataset.data_filename)["data"]

n = raw_data.shape[0]
train_end = int(0.6 * n)
train_raw = raw_data[:train_end]

mean = np.mean(train_raw, axis=(0, 1))
std = np.std(train_raw, axis=(0, 1))

if len(mean.shape) == 1:
    mean = mean[0]
    std = std[0]

train_set = TimeDataset(
    train_raw,
    mean,
    std,
    DEVICE,
    num_for_hist=12,
    num_for_futr=12
)


# ============================================================
# 3. LOAD CLEAN BASELINE
# ============================================================

model = FEDformer(config.Model).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

assert checkpoint["seed"] == SEED

named_params = [
    (name, param)
    for name, param in model.named_parameters()
    if param.requires_grad
]

params = [param for _, param in named_params]

parameter_snapshot = [
    param.detach().cpu().clone()
    for param in params
]


# ============================================================
# 4. SELECT THE SAME 80 WINDOWS
# ============================================================

def sample_spaced_indices(
    population_size,
    count,
    min_distance,
    seed
):
    rng = random.Random(seed)
    selected = []

    candidates = list(range(population_size))
    rng.shuffle(candidates)

    for idx in candidates:
        if all(
            abs(idx - chosen) >= min_distance
            for chosen in selected
        ):
            selected.append(idx)

        if len(selected) == count:
            return selected

    raise RuntimeError(
        f"Could not select {count} spaced indices"
    )


indices = sample_spaced_indices(
    population_size=len(train_set),
    count=BATCH_SIZE * NUM_BATCHES,
    min_distance=MIN_INDEX_DISTANCE,
    seed=SEED
)


# ============================================================
# 5. SENSOR-LEVEL REFERENCE RANGE
# ============================================================

train_values = train_raw[:, :, 0]

sensor_min = torch.tensor(
    train_values.min(axis=0),
    dtype=torch.float32,
    device=DEVICE
).view(1, 1, -1)

sensor_max = torch.tensor(
    train_values.max(axis=0),
    dtype=torch.float32,
    device=DEVICE
).view(1, 1, -1)


# ============================================================
# 6. PREPARE BATCH AND COLLECT GRADIENTS
# ============================================================

def prepare_batch(batch_indices):
    samples = [
        train_set[idx]
        for idx in batch_indices
    ]

    batch = default_collate(samples)

    x, y, clean_y, sample_indices = batch

    x = x.squeeze(2).to(DEVICE).permute(0, 2, 1)
    y = y.to(DEVICE).permute(0, 2, 1)
    clean_y = clean_y.to(DEVICE).permute(0, 2, 1)

    assert torch.equal(y, clean_y)

    x_mark = torch.zeros(
        x.shape[0],
        x.shape[1],
        4,
        device=DEVICE
    )

    x_dec = torch.zeros_like(y)

    return x, y, x_mark, x_dec


def collect_gradients(target, x, x_mark, x_dec):
    outputs = model(x, x_mark, x_dec, None)
    outputs = train_set.denormalize(outputs)

    loss = F.smooth_l1_loss(
        outputs,
        target,
        reduction="sum"
    ) / target.numel()

    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss")

    gradients = torch.autograd.grad(
        loss,
        params,
        allow_unused=True,
        create_graph=False
    )

    flat_parts = []

    for param, grad in zip(params, gradients):
        if grad is None:
            grad_cpu = torch.zeros_like(
                param,
                device="cpu"
            )
        else:
            grad_cpu = grad.detach().cpu()

        flat_parts.append(grad_cpu.reshape(-1))

    flat = torch.cat(flat_parts)

    if not torch.isfinite(flat).all():
        raise RuntimeError("Non-finite gradient")

    return loss.item(), flat


# ============================================================
# 7. FUNCTIONAL OPERATORS
# ============================================================

def apply_operator(y, operator, strength):
    # y shape: [batch, time, sensors]
    mu = y.mean(dim=1, keepdim=True)

    if operator == "A_mean_preserving":
        target = mu + strength * (y - mu)

    elif operator == "B_amplitude_scaling":
        target = strength * y

    elif operator == "C_positive_weighting":
        # Compute in float64 for numerical stability.
        y64 = y.double()
        mu64 = y64.mean(dim=1, keepdim=True)

        sigma64 = y64.std(
            dim=1,
            keepdim=True,
            unbiased=False
        )

        z = (y64 - mu64) / sigma64.clamp_min(1e-12)
        z = torch.clamp(z, -8.0, 8.0)

        weights = torch.exp(strength * z)
        weighted = y64 * weights

        weighted_mean = weighted.mean(
            dim=1,
            keepdim=True
        )

        scale = mu64 / weighted_mean.clamp_min(1e-12)

        target64 = torch.where(
            mu64 > 1e-12,
            weighted * scale,
            y64
        )

        target = target64.to(y.dtype)

    else:
        raise ValueError(operator)

    return target


# ============================================================
# 8. TARGET QUALITY METRICS
# ============================================================

def target_quality(clean, target):
    negative_ratio = (
        (target < 0).float().mean().item() * 100
    )

    outside_sensor_ratio = (
        ((target < sensor_min) | (target > sensor_max))
        .float().mean().item() * 100
    )

    clean_mean = clean.mean().item()
    target_mean = target.mean().item()

    mean_ratio = (
        target_mean / clean_mean
        if abs(clean_mean) > 1e-12
        else float("nan")
    )

    clean_std = clean.std(
        dim=1,
        unbiased=False
    )

    target_std = target.std(
        dim=1,
        unbiased=False
    )

    valid = clean_std > 1e-8

    std_ratio = (
        target_std[valid] / clean_std[valid]
    ).mean().item()

    mean_delta = target_mean - clean_mean

    return {
        "negative_pct": negative_ratio,
        "outside_sensor_pct": outside_sensor_ratio,
        "mean_ratio": mean_ratio,
        "mean_delta": mean_delta,
        "temporal_std_ratio": std_ratio
    }


# ============================================================
# 9. RUN EXPERIMENTS
# ============================================================

detail_rows = []

print("=" * 80)
print("FUNCTIONAL OPERATOR A/B/C COMPARISON")
print("=" * 80)

print("Device:", DEVICE)
print("Dataset: PEMS03")
print("Model: FEDformer")
print("Checkpoint epoch:", checkpoint["epoch"])
print("Windows:", len(indices))
print("Batch size:", BATCH_SIZE)
print("Batches:", NUM_BATCHES)
print("Alphas:", ALPHAS)
print("Betas:", BETAS)

for batch_id in range(NUM_BATCHES):

    batch_indices = indices[
        batch_id * BATCH_SIZE:
        (batch_id + 1) * BATCH_SIZE
    ]

    x, y, x_mark, x_dec = prepare_batch(batch_indices)

    clean_loss, clean_grad = collect_gradients(
        y, x, x_mark, x_dec
    )

    clean_norm = clean_grad.norm().item()

    experiments = [
        ("A_mean_preserving", alpha)
        for alpha in ALPHAS
    ] + [
        ("B_amplitude_scaling", alpha)
        for alpha in ALPHAS
    ] + [
        ("C_positive_weighting", beta)
        for beta in BETAS
    ]

    for operator, strength in experiments:

        target = apply_operator(
            y,
            operator,
            strength
        )

        target_loss, target_grad = collect_gradients(
            target,
            x,
            x_mark,
            x_dec
        )

        cosine = F.cosine_similarity(
            clean_grad.double().unsqueeze(0),
            target_grad.double().unsqueeze(0)
        ).item()

        cosine = max(-1.0, min(1.0, cosine))

        target_norm = target_grad.norm().item()

        norm_ratio = (
            target_norm / (clean_norm + 1e-12)
        )

        quality = target_quality(y, target)

        row = {
            "batch": batch_id + 1,
            "indices": ";".join(
                str(i) for i in batch_indices
            ),
            "operator": operator,
            "strength": strength,
            "clean_loss": clean_loss,
            "target_loss": target_loss,
            "clean_norm": clean_norm,
            "target_norm": target_norm,
            "norm_ratio": norm_ratio,
            "cosine": cosine,
            **quality
        }

        detail_rows.append(row)

        print(
            f"Batch {batch_id + 1:02d} | "
            f"{operator:22s} | "
            f"strength={strength:.3f} | "
            f"cosine={cosine:.5f} | "
            f"norm_ratio={norm_ratio:.5f} | "
            f"outside={quality['outside_sensor_pct']:.4f}%"
        )


# ============================================================
# 10. VERIFY NO MODEL UPDATE
# ============================================================

for before, param in zip(parameter_snapshot, params):
    if not torch.equal(before, param.detach().cpu()):
        raise RuntimeError("Model parameters changed!")

if any(param.grad is not None for param in params):
    raise RuntimeError("Unexpected parameter .grad accumulation!")

print("\nPASS: Model parameters unchanged.")
print("PASS: No parameter .grad accumulation.")


# ============================================================
# 11. SAVE BATCH-LEVEL RESULTS
# ============================================================

detail_path = os.path.join(
    OUTPUT_DIR,
    "operator_abc_batches.csv"
)

with open(detail_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(detail_rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(detail_rows)


# ============================================================
# 12. AGGREGATE RESULTS
# ============================================================

metric_names = [
    "clean_loss",
    "target_loss",
    "clean_norm",
    "target_norm",
    "norm_ratio",
    "cosine",
    "negative_pct",
    "outside_sensor_pct",
    "mean_ratio",
    "mean_delta",
    "temporal_std_ratio"
]

summary_rows = []

print("\n===== SUMMARY =====")

for operator, strength in (
    [("A_mean_preserving", a) for a in ALPHAS]
    + [("B_amplitude_scaling", a) for a in ALPHAS]
    + [("C_positive_weighting", b) for b in BETAS]
):

    selected = [
        row for row in detail_rows
        if row["operator"] == operator
        and row["strength"] == strength
    ]

    summary = {
        "operator": operator,
        "strength": strength,
        "num_batches": len(selected)
    }

    for metric in metric_names:
        values = [
            row[metric]
            for row in selected
            if np.isfinite(row[metric])
        ]

        summary[f"{metric}_mean"] = statistics.mean(values)
        summary[f"{metric}_std"] = (
            statistics.stdev(values)
            if len(values) > 1 else 0.0
        )
        summary[f"{metric}_median"] = statistics.median(values)

    summary_rows.append(summary)

    print(
        f"{operator:22s} | "
        f"strength={strength:.3f} | "
        f"cosine={summary['cosine_mean']:.5f} "
        f"(std={summary['cosine_std']:.5f}) | "
        f"norm_ratio={summary['norm_ratio_mean']:.5f} | "
        f"outside={summary['outside_sensor_pct_mean']:.4f}% | "
        f"std_ratio={summary['temporal_std_ratio_mean']:.5f}"
    )


summary_path = os.path.join(
    OUTPUT_DIR,
    "operator_abc_summary.csv"
)

with open(summary_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(summary_rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(summary_rows)

print("\nSaved:")
print(detail_path)
print(summary_path)
print("\nPASS: A/B/C gradient comparison completed.")
