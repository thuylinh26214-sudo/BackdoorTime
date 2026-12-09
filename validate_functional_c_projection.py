import os
import csv
import random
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

SEED = 2027
BATCH_SIZE = 4
NUM_BATCHES = 20
NUM_SAMPLES = BATCH_SIZE * NUM_BATCHES
MIN_INDEX_DISTANCE = 24

BETAS = [0.01, 0.025]
K_VALUES = [11, 15]

BASE_DIR = "experiments/clean_gradient_subspace"

CHECKPOINT_PATH = (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

TRAIN_INDEX_PATH = os.path.join(
    BASE_DIR, "sample_indices.npy"
)

CLEAN_GRAD_PATH = os.path.join(
    BASE_DIR, "clean_gradients_float32.dat"
)

BASIS_PATHS = {
    11: os.path.join(
        BASE_DIR, "basis", "clean_gradient_basis_k11.dat"
    ),
    15: os.path.join(
        BASE_DIR, "basis", "clean_gradient_basis_k15.dat"
    ),
}

OUTPUT_DIR = os.path.join(
    BASE_DIR, "independent_validation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

CHUNK_SIZE = 262144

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

raw_data = np.load(
    config.Dataset.data_filename
)["data"]

train_end = int(0.6 * len(raw_data))
train_raw = raw_data[:train_end]

mean = np.mean(train_raw, axis=(0, 1))
std = np.std(train_raw, axis=(0, 1))

if len(mean.shape) == 1:
    mean, std = mean[0], std[0]

train_set = TimeDataset(
    train_raw,
    mean,
    std,
    DEVICE,
    num_for_hist=12,
    num_for_futr=12
)

print("Dataset windows:", len(train_set))


# ============================================================
# 3. LOAD TRAINING INDICES AND GENERATE TEST INDICES
# ============================================================

train_indices = np.load(TRAIN_INDEX_PATH)

assert train_indices.shape == (80,)
assert len(np.unique(train_indices)) == 80

def sample_independent_indices(
    population_size,
    count,
    min_distance,
    excluded,
    seed
):
    rng = random.Random(seed)

    selected = []
    candidates = list(range(population_size))
    rng.shuffle(candidates)

    excluded = [int(x) for x in excluded]

    for idx in candidates:
        if any(
            abs(idx - old) < min_distance
            for old in excluded
        ):
            continue

        if any(
            abs(idx - chosen) < min_distance
            for chosen in selected
        ):
            continue

        selected.append(idx)

        if len(selected) == count:
            return selected

    raise RuntimeError(
        f"Could not select {count} independent indices"
    )


test_indices = sample_independent_indices(
    population_size=len(train_set),
    count=NUM_SAMPLES,
    min_distance=MIN_INDEX_DISTANCE,
    excluded=train_indices,
    seed=SEED
)

test_indices = np.asarray(
    test_indices,
    dtype=np.int64
)

assert len(np.unique(test_indices)) == NUM_SAMPLES
assert not np.isin(test_indices, train_indices).any()

for i in test_indices:
    assert np.min(np.abs(train_indices - i)) >= MIN_INDEX_DISTANCE

test_index_path = os.path.join(
    OUTPUT_DIR, "independent_sample_indices.npy"
)

np.save(test_index_path, test_indices)

print("\n===== INDEPENDENT SAMPLE SET =====")
print("Training samples:", len(train_indices))
print("Independent samples:", len(test_indices))
print("Minimum distance:", MIN_INDEX_DISTANCE)
print("Overlap:", np.intersect1d(train_indices, test_indices).size)
print("Saved:", test_index_path)


# ============================================================
# 4. LOAD CHECKPOINT AND MODEL
# ============================================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

assert checkpoint["seed"] == 2026
assert checkpoint["epoch"] == 65

model = FEDformer(config.Model).to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

named_params = [
    (name, param)
    for name, param in model.named_parameters()
    if param.requires_grad
]

params = [param for _, param in named_params]

P = sum(param.numel() for param in params)

print("\n===== MODEL =====")
print("Device:", DEVICE)
print("Checkpoint epoch:", checkpoint["epoch"])
print("Trainable parameters:", P)


# ============================================================
# 5. LOAD EXISTING BASES (READ-ONLY)
# ============================================================

bases = {}

for k in K_VALUES:
    path = BASIS_PATHS[k]

    expected_bytes = (
        P * k * np.dtype(np.float32).itemsize
    )

    actual_bytes = os.path.getsize(path)

    if actual_bytes != expected_bytes:
        raise RuntimeError(
            f"Basis k={k}: expected {expected_bytes}, "
            f"found {actual_bytes}"
        )

    bases[k] = np.memmap(
        path,
        dtype=np.float32,
        mode="r",
        shape=(P, k)
    )

print("Loaded bases:", {k: (P, k) for k in bases})


# ============================================================
# 6. PREPARE BATCH
# ============================================================

def prepare_batch(batch_indices):
    samples = [
        train_set[int(idx)]
        for idx in batch_indices
    ]

    batch = default_collate(samples)

    x, y, clean_y, actual_indices = batch

    x = x.squeeze(2).to(DEVICE).permute(0, 2, 1)
    y = y.to(DEVICE).permute(0, 2, 1)
    clean_y = clean_y.to(DEVICE).permute(0, 2, 1)

    if not torch.equal(y, clean_y):
        raise RuntimeError(
            "Training target differs from clean target"
        )

    x_mark = torch.zeros(
        x.shape[0], x.shape[1], 4,
        device=DEVICE
    )

    x_dec = torch.zeros_like(y)

    return x, y, x_mark, x_dec


# ============================================================
# 7. FUNCTIONAL OPERATOR C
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
# 8. COLLECT FLATTENED GRADIENT
# ============================================================

def collect_gradient(target, x, x_mark, x_dec):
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
            part = np.zeros(
                param.numel(),
                dtype=np.float32
            )
        else:
            part = (
                grad.detach()
                .cpu()
                .reshape(-1)
                .float()
                .numpy()
            )

        flat_parts.append(part)

    flat = np.concatenate(flat_parts)

    if not np.isfinite(flat).all():
        raise RuntimeError("Non-finite gradient")

    return float(loss.item()), flat


# ============================================================
# 9. CHUNKED PROJECTION
# ============================================================

def project_gradient(g, U, k):
    g64 = np.asarray(g, dtype=np.float64)

    total_energy = float(np.dot(g64, g64))

    coefficients = np.zeros(k, dtype=np.float64)

    for start in range(0, P, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, P)

        u_chunk = np.asarray(
            U[start:end, :],
            dtype=np.float64
        )

        coefficients += (
            u_chunk.T @ g64[start:end]
        )

    parallel_energy = float(
        np.dot(coefficients, coefficients)
    )

    residual_energy = 0.0
    residual_coefficients = np.zeros(k, dtype=np.float64)

    for start in range(0, P, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, P)

        u_chunk = np.asarray(
            U[start:end, :],
            dtype=np.float64
        )

        residual = (
            g64[start:end]
            - u_chunk @ coefficients
        )

        residual_energy += float(
            np.dot(residual, residual)
        )

        residual_coefficients += (
            u_chunk.T @ residual
        )

    parallel_fraction = (
        parallel_energy / max(total_energy, 1e-30)
    )

    orthogonal_fraction = (
        residual_energy / max(total_energy, 1e-30)
    )

    orthogonality_error = (
        np.linalg.norm(residual_coefficients)
        / max(np.sqrt(total_energy), 1e-30)
    )

    energy_sum_error = abs(
        parallel_fraction
        + orthogonal_fraction
        - 1.0
    )

    return {
        "total_norm": np.sqrt(total_energy),
        "parallel_energy_fraction": parallel_fraction,
        "orthogonal_energy_fraction": orthogonal_fraction,
        "orthogonality_error": orthogonality_error,
        "energy_sum_error": energy_sum_error,
    }


# ============================================================
# 10. RUN INDEPENDENT VALIDATION
# ============================================================

rows = []

for batch_id in range(NUM_BATCHES):
    start = batch_id * BATCH_SIZE

    batch_indices = test_indices[
        start:start + BATCH_SIZE
    ]

    x, y, x_mark, x_dec = prepare_batch(
        batch_indices
    )

    clean_loss, clean_grad = collect_gradient(
        y, x, x_mark, x_dec
    )

    clean_norm = np.linalg.norm(
        clean_grad.astype(np.float64)
    )

    print(
        f"\nBatch {batch_id + 1:02d}/{NUM_BATCHES} | "
        f"clean_norm={clean_norm:.6f}"
    )

    for beta in BETAS:
        target = operator_c(y, beta)

        mean_error = (
            target.double().mean(dim=-1)
            - y.double().mean(dim=-1)
        ).abs().max().item()

        if mean_error > 1e-5:
            raise RuntimeError(
                f"Mean preservation failed: {mean_error}"
            )

        target_loss, target_grad = collect_gradient(
            target, x, x_mark, x_dec
        )

        target_norm = np.linalg.norm(
            target_grad.astype(np.float64)
        )

        cosine = np.dot(
            clean_grad.astype(np.float64),
            target_grad.astype(np.float64)
        ) / max(clean_norm * target_norm, 1e-30)

        for k, U in bases.items():
            clean_projection = project_gradient(
                clean_grad, U, k
            )

            target_projection = project_gradient(
                target_grad, U, k
            )

            row = {
                "batch": batch_id + 1,
                "beta": beta,
                "k": k,
                "clean_loss": clean_loss,
                "target_loss": target_loss,
                "clean_target_gradient_cosine": cosine,
                "clean_gradient_norm": clean_norm,
                "target_gradient_norm": target_norm,
                "mean_preservation_error": mean_error,

                "clean_parallel_energy_fraction":
                    clean_projection["parallel_energy_fraction"],

                "clean_orthogonal_energy_fraction":
                    clean_projection["orthogonal_energy_fraction"],

                "target_parallel_energy_fraction":
                    target_projection["parallel_energy_fraction"],

                "target_orthogonal_energy_fraction":
                    target_projection["orthogonal_energy_fraction"],

                "clean_orthogonality_error":
                    clean_projection["orthogonality_error"],

                "target_orthogonality_error":
                    target_projection["orthogonality_error"],

                "clean_energy_sum_error":
                    clean_projection["energy_sum_error"],

                "target_energy_sum_error":
                    target_projection["energy_sum_error"],
            }

            rows.append(row)

            print(
                f"  beta={beta:.3f} k={k:2d} | "
                f"clean_orth={row['clean_orthogonal_energy_fraction']:.6f} | "
                f"target_orth={row['target_orthogonal_energy_fraction']:.6f}"
            )

    del x, y, x_mark, x_dec, clean_grad


# ============================================================
# 11. SAVE BATCH RESULTS
# ============================================================

batch_csv = os.path.join(
    OUTPUT_DIR,
    "independent_projection_batches.csv"
)

with open(batch_csv, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)


# ============================================================
# 12. AGGREGATE SUMMARY
# ============================================================

summary_rows = []

metrics = [
    "clean_target_gradient_cosine",
    "clean_gradient_norm",
    "target_gradient_norm",
    "clean_parallel_energy_fraction",
    "clean_orthogonal_energy_fraction",
    "target_parallel_energy_fraction",
    "target_orthogonal_energy_fraction",
    "clean_orthogonality_error",
    "target_orthogonality_error",
    "mean_preservation_error",
]

for beta in BETAS:
    for k in K_VALUES:
        subset = [
            row for row in rows
            if row["beta"] == beta and row["k"] == k
        ]

        summary = {
            "beta": beta,
            "k": k,
            "num_batches": len(subset),
        }

        for metric in metrics:
            values = np.asarray(
                [row[metric] for row in subset],
                dtype=np.float64
            )

            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_std"] = float(values.std(ddof=1))
            summary[f"{metric}_min"] = float(values.min())
            summary[f"{metric}_max"] = float(values.max())

        summary_rows.append(summary)


summary_csv = os.path.join(
    OUTPUT_DIR,
    "independent_projection_summary.csv"
)

with open(summary_csv, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(summary_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary_rows)


# ============================================================
# 13. SAFETY CHECKS
# ============================================================

assert all(param.grad is None for param in params)

print("\n===== INDEPENDENT VALIDATION SUMMARY =====")

for row in summary_rows:
    print(
        f"beta={row['beta']:.3f}, k={row['k']:2d} | "
        f"clean_orth="
        f"{row['clean_orthogonal_energy_fraction_mean']:.6f} | "
        f"target_orth="
        f"{row['target_orthogonal_energy_fraction_mean']:.6f} | "
        f"cosine="
        f"{row['clean_target_gradient_cosine_mean']:.6f}"
    )

print("\n===== SAFETY CHECKS =====")
print("PASS: Independent indices do not overlap with basis samples.")
print("PASS: Existing checkpoint was read-only.")
print("PASS: Existing gradient matrix was not modified.")
print("PASS: Existing bases were opened read-only.")
print("PASS: No optimizer.step() was called.")
print("PASS: Parameter .grad fields remain empty.")

print("\nBatch results:", batch_csv)
print("Summary results:", summary_csv)
print("INDEPENDENT VALIDATION COMPLETED")
