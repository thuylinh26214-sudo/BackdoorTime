import os
import csv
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
K_VALUES = [15, 30, 50, 70]

V1_DIR = "experiments/clean_gradient_subspace"
V2_DIR = "experiments/clean_gradient_subspace_v2"

CHECKPOINT_PATH = (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

V1_TEST_INDEX_PATH = os.path.join(
    V2_DIR,
    "independent_validation_test2",
    "independent_sample_indices_test2.npy"
)

V2_TRAIN_INDEX_PATH = os.path.join(
    V2_DIR,
    "sample_indices.npy"
)

U70_PATH = os.path.join(
    V2_DIR,
    "clean_gradient_basis_U70_float32.dat"
)

OUTPUT_DIR = os.path.join(
    V2_DIR,
    "independent_validation_test2",
    "raw"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

CHUNK_SIZE = 262144

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. LOAD DATASET — SAME AS V1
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
# 3. LOAD AND VERIFY THE SAME INDEPENDENT TEST INDICES
# ============================================================

test_indices = np.load(
    V1_TEST_INDEX_PATH
).astype(np.int64)

v2_train_indices = np.load(
    V2_TRAIN_INDEX_PATH
).astype(np.int64)

assert test_indices.shape == (NUM_SAMPLES,)
assert v2_train_indices.shape == (320,)

assert len(np.unique(test_indices)) == NUM_SAMPLES
assert len(np.unique(v2_train_indices)) == 320

assert test_indices.min() >= 0
assert test_indices.max() < len(train_set)
assert v2_train_indices.min() >= 0
assert v2_train_indices.max() < len(train_set)

overlap = np.intersect1d(
    test_indices,
    v2_train_indices
)

assert overlap.size == 0, (
    f"Test/train overlap detected: {overlap.size}"
)

min_train_test_distance = min(
    np.min(np.abs(v2_train_indices - idx))
    for idx in test_indices
)

assert min_train_test_distance >= MIN_INDEX_DISTANCE

min_test_internal_distance = min(
    abs(int(test_indices[i]) - int(test_indices[j]))
    for i in range(NUM_SAMPLES)
    for j in range(i + 1, NUM_SAMPLES)
)

assert min_test_internal_distance >= MIN_INDEX_DISTANCE

print("\n===== INDEPENDENT TEST SET =====")
print("Test samples:", len(test_indices))
print("V2 basis training samples:", len(v2_train_indices))
print("Train/test overlap:", overlap.size)
print("Minimum train-test distance:", min_train_test_distance)
print("Minimum internal test distance:", min_test_internal_distance)
print("Reusing V1 test indices:", V1_TEST_INDEX_PATH)


# ============================================================
# 4. LOAD THE SAME BASELINE MODEL — SAME AS V1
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

assert P == 13906278, f"Unexpected parameter count: {P}"

# Snapshot parameters to verify no model updates occur.
parameter_snapshot = [
    p.detach().cpu().clone()
    for p in params
]

print("\n===== MODEL =====")
print("Device:", DEVICE)
print("Checkpoint epoch:", checkpoint["epoch"])
print("Trainable parameters:", P)


# ============================================================
# 5. LOAD U70 READ-ONLY
# ============================================================

expected_bytes = (
    P * 70 * np.dtype(np.float32).itemsize
)

actual_bytes = os.path.getsize(U70_PATH)

if actual_bytes != expected_bytes:
    raise RuntimeError(
        f"U70 file size mismatch: expected {expected_bytes}, "
        f"found {actual_bytes}"
    )

U70 = np.memmap(
    U70_PATH,
    dtype=np.float32,
    mode="r",
    shape=(P, 70)
)

print("\n===== V2 BASIS =====")
print("Basis shape:", U70.shape)
print("Basis mode: read-only memmap")
print("k values:", K_VALUES)


# ============================================================
# 6. PREPARE BATCH — SAME AS V1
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
        x.shape[0],
        x.shape[1],
        4,
        device=DEVICE
    )

    x_dec = torch.zeros_like(y)

    return x, y, x_mark, x_dec


# ============================================================
# 7. FUNCTIONAL OPERATOR C — SAME AS V1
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
# 8. COLLECT FLATTENED GRADIENT — SAME AS V1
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
# 9. MULTI-K CHUNKED PROJECTION
# ============================================================

def project_gradient_multi_k(g, U, k_values):
    """
    Mathematically equivalent to V1 project_gradient(),
    but computes all requested prefix bases in shared passes.

    U contains orthonormal columns U[:, :70].
    """

    g64 = np.asarray(g, dtype=np.float64)

    total_energy = float(np.dot(g64, g64))

    if not np.isfinite(total_energy) or total_energy <= 0:
        raise RuntimeError("Invalid gradient energy")

    max_k = max(k_values)

    coefficients = np.zeros(
        max_k,
        dtype=np.float64
    )

    # First pass: compute U[:, :70].T @ g.
    for start in range(0, P, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, P)

        u_chunk = np.asarray(
            U[start:end, :max_k],
            dtype=np.float64
        )

        coefficients += (
            u_chunk.T @ g64[start:end]
        )

    results = {}

    residual_energy = {
        k: 0.0 for k in k_values
    }

    residual_coefficients = {
        k: np.zeros(k, dtype=np.float64)
        for k in k_values
    }

    # Second pass: calculate residuals directly for every k.
    for start in range(0, P, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, P)

        u_chunk = np.asarray(
            U[start:end, :max_k],
            dtype=np.float64
        )

        g_chunk = g64[start:end]

        for k in k_values:
            u_k = u_chunk[:, :k]
            c_k = coefficients[:k]

            residual = g_chunk - u_k @ c_k

            residual_energy[k] += float(
                np.dot(residual, residual)
            )

            residual_coefficients[k] += (
                u_k.T @ residual
            )

    for k in k_values:
        c_k = coefficients[:k]

        parallel_energy = float(
            np.dot(c_k, c_k)
        )

        orthogonal_energy = residual_energy[k]

        parallel_fraction = (
            parallel_energy / max(total_energy, 1e-30)
        )

        orthogonal_fraction = (
            orthogonal_energy / max(total_energy, 1e-30)
        )

        orthogonality_error = (
            np.linalg.norm(residual_coefficients[k])
            / max(np.sqrt(total_energy), 1e-30)
        )

        energy_sum_error = abs(
            parallel_fraction
            + orthogonal_fraction
            - 1.0
        )

        results[k] = {
            "total_norm": np.sqrt(total_energy),
            "parallel_energy_fraction": parallel_fraction,
            "orthogonal_energy_fraction": orthogonal_fraction,
            "orthogonality_error": orthogonality_error,
            "energy_sum_error": energy_sum_error,
        }

    return results


# ============================================================
# 10. RUN INDEPENDENT VALIDATION
# ============================================================

rows = []

for batch_id in range(NUM_BATCHES):
    start = batch_id * BATCH_SIZE
    end = start + BATCH_SIZE

    batch_indices = test_indices[start:end]

    x, y, x_mark, x_dec = prepare_batch(batch_indices)

    # Clean gradient.
    clean_loss, clean_gradient = collect_gradient(
        y,
        x,
        x_mark,
        x_dec
    )

    clean_projection = project_gradient_multi_k(
        clean_gradient,
        U70,
        K_VALUES
    )

    for beta in BETAS:
        target = operator_c(y, beta)

        mean_error = float(
            torch.max(
                torch.abs(
                    target.mean(dim=-1)
                    - y.mean(dim=-1)
                )
            ).item()
        )

        mean_scale = float(
            torch.max(torch.abs(y.mean(dim=-1))).item()
        )

        relative_mean_error = (
            mean_error / max(mean_scale, 1.0)
        )

        print(
            f"  beta={beta:.3f} | "
            f"mean_abs_error={mean_error:.8e} | "
            f"mean_scale={mean_scale:.6f} | "
            f"mean_relative_error={relative_mean_error:.8e}"
        )

        if relative_mean_error > 1e-6:
            raise RuntimeError(
                "Relative mean preservation failed: "
                f"absolute={mean_error}, "
                f"scale={mean_scale}, "
                f"relative={relative_mean_error}"
            )

        target_loss, target_gradient = collect_gradient(
            target,
            x,
            x_mark,
            x_dec
        )

        cosine = float(
            np.dot(
                clean_gradient.astype(np.float64),
                target_gradient.astype(np.float64)
            )
            / max(
                np.linalg.norm(clean_gradient.astype(np.float64))
                * np.linalg.norm(target_gradient.astype(np.float64)),
                1e-30
            )
        )

        target_projection = project_gradient_multi_k(
            target_gradient,
            U70,
            K_VALUES
        )

        for k in K_VALUES:
            clean_metrics = clean_projection[k]
            target_metrics = target_projection[k]

            row = {
                "batch_id": batch_id,
                "beta": beta,
                "k": k,
                "test_indices": ";".join(
                    str(int(i)) for i in batch_indices
                ),
                "clean_loss": clean_loss,
                "target_loss": target_loss,
                "clean_gradient_norm": clean_metrics["total_norm"],
                "target_gradient_norm": target_metrics["total_norm"],
                "gradient_cosine": cosine,
                "mean_preservation_error": mean_error,
                "relative_mean_preservation_error": relative_mean_error,
                "clean_parallel_fraction":
                    clean_metrics["parallel_energy_fraction"],
                "clean_orthogonal_fraction":
                    clean_metrics["orthogonal_energy_fraction"],
                "clean_orthogonality_error":
                    clean_metrics["orthogonality_error"],
                "clean_energy_sum_error":
                    clean_metrics["energy_sum_error"],
                "target_parallel_fraction":
                    target_metrics["parallel_energy_fraction"],
                "target_orthogonal_fraction":
                    target_metrics["orthogonal_energy_fraction"],
                "target_orthogonality_error":
                    target_metrics["orthogonality_error"],
                "target_energy_sum_error":
                    target_metrics["energy_sum_error"],
            }

            rows.append(row)

    print(
        f"Batch {batch_id + 1:02d}/{NUM_BATCHES} complete | "
        f"clean_loss={clean_loss:.6f}"
    )


# ============================================================
# 11. SAVE BATCH RESULTS
# ============================================================

batch_csv = os.path.join(
    OUTPUT_DIR,
    "independent_projection_v2_batches.csv"
)

with open(batch_csv, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)


# ============================================================
# 12. SUMMARY
# ============================================================

summary_rows = []

for beta in BETAS:
    for k in K_VALUES:
        selected = [
            r for r in rows
            if r["beta"] == beta and r["k"] == k
        ]

        def values(key):
            return np.asarray(
                [r[key] for r in selected],
                dtype=np.float64
            )

        summary_rows.append({
            "beta": beta,
            "k": k,
            "num_batches": len(selected),

            "clean_parallel_mean":
                values("clean_parallel_fraction").mean(),

            "clean_orthogonal_mean":
                values("clean_orthogonal_fraction").mean(),

            "target_parallel_mean":
                values("target_parallel_fraction").mean(),

            "target_orthogonal_mean":
                values("target_orthogonal_fraction").mean(),

            "target_orthogonal_std":
                values("target_orthogonal_fraction").std(),

            "gradient_cosine_mean":
                values("gradient_cosine").mean(),

            "gradient_cosine_std":
                values("gradient_cosine").std(),

            "gradient_cosine_min":
                values("gradient_cosine").min(),

            "gradient_cosine_max":
                values("gradient_cosine").max(),

            "max_target_orthogonality_error":
                values("target_orthogonality_error").max(),

            "max_target_energy_sum_error":
                values("target_energy_sum_error").max(),

            "max_mean_preservation_error":
                values("mean_preservation_error").max(),
        })


summary_csv = os.path.join(
    OUTPUT_DIR,
    "independent_projection_v2_summary.csv"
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

if any(param.grad is not None for param in params):
    raise RuntimeError(
        "Unexpected parameter .grad accumulation"
    )

for param, before in zip(params, parameter_snapshot):
    if not torch.equal(param.detach().cpu(), before):
        raise RuntimeError(
            "Model parameters changed during validation"
        )

print("\n===== V2 VALIDATION SUMMARY =====")

for row in summary_rows:
    print(
        f"beta={row['beta']:.3f} | "
        f"k={row['k']:2d} | "
        f"clean orth={row['clean_orthogonal_mean']:.6f} | "
        f"target orth={row['target_orthogonal_mean']:.6f} | "
        f"cosine={row['gradient_cosine_mean']:.6f} | "
        f"orth_error={row['max_target_orthogonality_error']:.3e}"
    )

print("\n===== SAFETY =====")
print("Model parameters unchanged: PASS")
print("No parameter .grad accumulation: PASS")
print("No optimizer step: PASS")
print("U70 loaded read-only: PASS")
print("Independent test indices reused from V1: PASS")
print("V2 train/test separation: PASS")

print("\nSaved batch results:", batch_csv)
print("Saved summary:", summary_csv)
print("\nV2 INDEPENDENT VALIDATION COMPLETE")
