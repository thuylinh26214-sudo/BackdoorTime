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

SEED = 2026
BATCH_SIZE = 4
NUM_BATCHES = 20
MIN_INDEX_DISTANCE = 24

BETAS = [0.01, 0.025]

BASE_DIR = "experiments/clean_gradient_subspace"
CHECKPOINT_PATH = (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

CLEAN_GRAD_PATH = os.path.join(
    BASE_DIR, "clean_gradients_float32.dat"
)
SAMPLE_INDEX_PATH = os.path.join(
    BASE_DIR, "sample_indices.npy"
)

BASIS_PATHS = {
    11: os.path.join(BASE_DIR, "basis", "clean_gradient_basis_k11.dat"),
    15: os.path.join(BASE_DIR, "basis", "clean_gradient_basis_k15.dat"),
}

OUTPUT_DIR = os.path.join(
    BASE_DIR, "functional_c_projection"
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

raw_data = np.load(config.Dataset.data_filename)["data"]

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


# ============================================================
# 3. LOAD CHECKPOINT
# ============================================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

assert checkpoint["seed"] == SEED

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
N = NUM_BATCHES

print("===== EXPERIMENT CONFIGURATION =====")
print("Device:", DEVICE)
print("Checkpoint epoch:", checkpoint["epoch"])
print("Trainable parameters:", P)
print("Batches:", NUM_BATCHES)
print("Batch size:", BATCH_SIZE)
print("Betas:", BETAS)


# ============================================================
# 4. LOAD SAVED SAMPLE INDICES AND GRADIENT MATRIX
# ============================================================

indices = np.load(SAMPLE_INDEX_PATH)

assert indices.shape == (BATCH_SIZE * NUM_BATCHES,)

G = np.memmap(
    CLEAN_GRAD_PATH,
    dtype=np.float32,
    mode="r",
    shape=(N, P)
)

bases = {}

for k, path in BASIS_PATHS.items():
    expected_bytes = P * k * np.dtype(np.float32).itemsize
    actual_bytes = os.path.getsize(path)

    if actual_bytes != expected_bytes:
        raise RuntimeError(
            f"Basis k={k}: expected {expected_bytes} bytes, "
            f"found {actual_bytes}"
        )

    bases[k] = np.memmap(
        path,
        dtype=np.float32,
        mode="r",
        shape=(P, k)
    )

print("Loaded saved indices:", indices.shape)
print("Loaded clean gradients:", G.shape)
print("Loaded bases:", {k: (P, k) for k in bases})


# ============================================================
# 5. PREPARE BATCH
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
        raise RuntimeError("Training target differs from clean target")

    x_mark = torch.zeros(
        x.shape[0], x.shape[1], 4,
        device=DEVICE
    )
    x_dec = torch.zeros_like(y)

    return x, y, x_mark, x_dec


# ============================================================
# 6. FUNCTIONAL OPERATOR C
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
# 7. COLLECT FLATTENED GRADIENT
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
            part = torch.zeros(
                param.numel(),
                dtype=torch.float32
            )
        else:
            part = grad.detach().cpu().reshape(-1).float()

        flat_parts.append(part)

    flat = torch.cat(flat_parts).numpy()

    if not np.isfinite(flat).all():
        raise RuntimeError("Non-finite gradient")

    return float(loss.item()), flat


# ============================================================
# 8. CHECK CLEAN GRADIENT MATCH
# ============================================================

def compare_clean_gradient(current, reference):
    current64 = current.astype(np.float64)
    reference64 = np.asarray(reference, dtype=np.float64)

    current_norm = np.linalg.norm(current64)
    reference_norm = np.linalg.norm(reference64)

    cosine = np.dot(current64, reference64) / (
        current_norm * reference_norm + 1e-30
    )

    relative_norm_error = abs(
        current_norm - reference_norm
    ) / max(reference_norm, 1e-30)

    relative_vector_error = (
        np.linalg.norm(current64 - reference64)
        / max(reference_norm, 1e-30)
    )

    return cosine, relative_norm_error, relative_vector_error


# ============================================================
# 9. CHUNKED ORTHOGONAL PROJECTION
# ============================================================

def project_gradient(g, U, k):
    g64 = np.asarray(g, dtype=np.float64)

    total_energy = float(np.dot(g64, g64))

    coefficients = np.zeros(k, dtype=np.float64)

    # First pass: coefficients = U.T @ g
    for start in range(0, P, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, P)

        u_chunk = np.asarray(
            U[start:end, :],
            dtype=np.float64
        )
        g_chunk = g64[start:end]

        coefficients += u_chunk.T @ g_chunk

    parallel_energy = float(
        np.dot(coefficients, coefficients)
    )

    # Second pass: directly measure residual energy
    # and verify U.T @ residual is approximately zero.
    residual_energy = 0.0
    residual_coefficients = np.zeros(k, dtype=np.float64)

    for start in range(0, P, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, P)

        u_chunk = np.asarray(
            U[start:end, :],
            dtype=np.float64
        )
        g_chunk = g64[start:end]

        residual_chunk = (
            g_chunk - u_chunk @ coefficients
        )

        residual_energy += float(
            np.dot(residual_chunk, residual_chunk)
        )

        residual_coefficients += (
            u_chunk.T @ residual_chunk
        )

    parallel_fraction = parallel_energy / max(total_energy, 1e-30)
    orthogonal_fraction = residual_energy / max(total_energy, 1e-30)

    orthogonality_error = (
        np.linalg.norm(residual_coefficients)
        / max(np.sqrt(total_energy), 1e-30)
    )

    energy_sum_error = abs(
        parallel_fraction + orthogonal_fraction - 1.0
    )

    return {
        "total_norm": np.sqrt(total_energy),
        "parallel_energy_fraction": parallel_fraction,
        "orthogonal_energy_fraction": orthogonal_fraction,
        "parallel_norm_fraction": np.sqrt(max(parallel_fraction, 0.0)),
        "orthogonal_norm_fraction": np.sqrt(max(orthogonal_fraction, 0.0)),
        "orthogonality_error": orthogonality_error,
        "energy_sum_error": energy_sum_error,
    }


# ============================================================
# 10. RUN EXPERIMENT
# ============================================================

batch_rows = []

for batch_id in range(NUM_BATCHES):
    start = batch_id * BATCH_SIZE
    batch_indices = indices[start:start + BATCH_SIZE]

    x, y, x_mark, x_dec = prepare_batch(batch_indices)

    # Recompute clean gradient and compare with saved G row.
    clean_loss, clean_grad = collect_gradient(
        y, x, x_mark, x_dec
    )

    clean_cos, clean_norm_err, clean_vec_err = (
        compare_clean_gradient(
            clean_grad,
            G[batch_id]
        )
    )

    print(
        f"\nBatch {batch_id + 1:02d}: "
        f"clean_match_cos={clean_cos:.10f}, "
        f"relative_vector_error={clean_vec_err:.3e}"
    )

    if clean_cos < 0.9999 or clean_vec_err > 1e-3:
        raise RuntimeError(
            "Clean gradient does not match saved gradient: "
            f"batch={batch_id + 1}, cosine={clean_cos:.10f}, "
            f"relative_vector_error={clean_vec_err:.3e}"
        )

    for beta in BETAS:
        target = operator_c(y, beta)

        # Confirm mean preservation for this batch.
        mean_error = (
            target.double().mean(dim=-1)
            - y.double().mean(dim=-1)
        ).abs().max().item()

        if mean_error > 1e-5:
            raise RuntimeError(
                f"Mean preservation failed: beta={beta}, "
                f"batch={batch_id + 1}, error={mean_error}"
            )

        target_loss, target_grad = collect_gradient(
            target, x, x_mark, x_dec
        )

        target_norm = np.linalg.norm(
            target_grad.astype(np.float64)
        )

        clean_norm = np.linalg.norm(
            clean_grad.astype(np.float64)
        )

        cosine = np.dot(
            clean_grad.astype(np.float64),
            target_grad.astype(np.float64)
        ) / max(clean_norm * target_norm, 1e-30)

        for k, U in bases.items():
            projection = project_gradient(
                target_grad, U, k
            )

            row = {
                "batch": batch_id + 1,
                "beta": beta,
                "k": k,
                "clean_loss": clean_loss,
                "target_loss": target_loss,
                "clean_gradient_cosine_vs_saved": clean_cos,
                "clean_gradient_relative_norm_error": clean_norm_err,
                "clean_gradient_relative_vector_error": clean_vec_err,
                "clean_target_gradient_cosine": cosine,
                "target_gradient_norm": target_norm,
                "mean_preservation_error": mean_error,
                **projection,
            }

            batch_rows.append(row)

            print(
                f"  beta={beta:.3f} k={k:2d} | "
                f"parallel={projection['parallel_energy_fraction']:.6f} | "
                f"orthogonal={projection['orthogonal_energy_fraction']:.6f} | "
                f"orth_error={projection['orthogonality_error']:.3e}"
            )

    del x, y, x_mark, x_dec, clean_grad


# ============================================================
# 11. SAVE BATCH RESULTS
# ============================================================

batch_csv = os.path.join(
    OUTPUT_DIR,
    "functional_c_projection_batches.csv"
)

with open(batch_csv, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(batch_rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(batch_rows)


# ============================================================
# 12. AGGREGATE SUMMARY
# ============================================================

summary_rows = []

for beta in BETAS:
    for k in bases:
        subset = [
            row for row in batch_rows
            if row["beta"] == beta and row["k"] == k
        ]

        summary = {
            "beta": beta,
            "k": k,
            "num_batches": len(subset),
        }

        metrics = [
            "parallel_energy_fraction",
            "orthogonal_energy_fraction",
            "parallel_norm_fraction",
            "orthogonal_norm_fraction",
            "orthogonality_error",
            "energy_sum_error",
            "clean_target_gradient_cosine",
            "target_gradient_norm",
            "clean_gradient_cosine_vs_saved",
            "clean_gradient_relative_vector_error",
        ]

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
    "functional_c_projection_summary.csv"
)

with open(summary_csv, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(summary_rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(summary_rows)


# ============================================================
# 13. FINAL SAFETY CHECKS
# ============================================================

assert all(param.grad is None for param in params)

print("\n===== SUMMARY =====")

for row in summary_rows:
    print(
        f"beta={row['beta']:.3f}, k={row['k']:2d} | "
        f"parallel_energy="
        f"{row['parallel_energy_fraction_mean']:.6f} | "
        f"orthogonal_energy="
        f"{row['orthogonal_energy_fraction_mean']:.6f} | "
        f"clean_match_cos="
        f"{row['clean_gradient_cosine_vs_saved_mean']:.10f} | "
        f"clean_vector_error="
        f"{row['clean_gradient_relative_vector_error_mean']:.3e}"
    )

print("\n===== SAFETY CHECKS =====")
print("PASS: Model parameters were not updated.")
print("PASS: No optimizer.step() was called.")
print("PASS: Parameter .grad fields remain empty.")
print("PASS: Existing clean gradient and basis files were read-only.")
print("PASS: Results saved as CSV.")

print("\nBatch results:", batch_csv)
print("Summary results:", summary_csv)
print("FUNCTIONAL C PROJECTION COMPLETED")
