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

G_PATH = os.path.join(
    V2_DIR,
    "clean_gradients_float32.dat"
)

OUTPUT_DIR = os.path.join(
    V2_DIR,
    "independent_validation_test2",
    "unit"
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

# ============================================================
# 5. BUILD UNIT GRAM EIGENSYSTEM — READ-ONLY SOURCE GRADIENTS
# ============================================================

N_TRAIN_BATCHES = 80
if not os.path.isfile(G_PATH):
    raise FileNotFoundError(G_PATH)

expected_gradient_bytes = (
    N_TRAIN_BATCHES * P * np.dtype(np.float32).itemsize
)

actual_gradient_bytes = os.path.getsize(G_PATH)

if actual_gradient_bytes != expected_gradient_bytes:
    raise RuntimeError(
        f"Gradient file size mismatch: "
        f"expected {expected_gradient_bytes}, "
        f"found {actual_gradient_bytes}"
    )

G = np.memmap(
    G_PATH,
    dtype=np.float32,
    mode="r",
shape=(N_TRAIN_BATCHES, P)
)


print("\n===== UNIT GRAM CONSTRUCTION =====")
print("Gradient matrix:", G_PATH)
print("Shape:", G.shape)
print("Mode: read-only")
print("Chunk size:", CHUNK_SIZE)

# Compute exact row norms using float64 accumulation.
unit_row_norm_sq = np.zeros(
    N_TRAIN_BATCHES,
    dtype=np.float64
)

for start in range(0, P, CHUNK_SIZE):
    end = min(start + CHUNK_SIZE, P)

    block = np.asarray(
        G[:, start:end],
        dtype=np.float32
    )

    if not np.isfinite(block).all():
        raise RuntimeError(
            f"Non-finite training gradient at {start}:{end}"
        )

    unit_row_norm_sq += np.sum(
        block.astype(np.float64) ** 2,
        axis=1
    )

unit_row_norms = np.sqrt(unit_row_norm_sq)

if (
    not np.isfinite(unit_row_norms).all()
    or np.any(unit_row_norms <= 0)
):
    raise RuntimeError("Invalid Unit row norms")

# K_unit = H H.T, where H_i = G_i / ||G_i||.
K_unit = np.zeros(
    (N_TRAIN_BATCHES, N_TRAIN_BATCHES),
    dtype=np.float64
)

for chunk_id, start in enumerate(
    range(0, P, CHUNK_SIZE),
    start=1
):
    end = min(start + CHUNK_SIZE, P)

    block = np.asarray(
        G[:, start:end],
        dtype=np.float64
    )

    block /= unit_row_norms[:, None]

    K_unit += block @ block.T

    print(
        f"Unit Gram chunk {chunk_id}/"
        f"{(P + CHUNK_SIZE - 1) // CHUNK_SIZE}"
    )

K_unit = 0.5 * (K_unit + K_unit.T)

diagonal_error = float(
    np.max(np.abs(np.diag(K_unit) - 1.0))
)

symmetry_error = float(
    np.max(np.abs(K_unit - K_unit.T))
)

if diagonal_error > 1e-8:
    raise RuntimeError(
        f"Unit Gram diagonal error: {diagonal_error}"
    )

if symmetry_error > 1e-10:
    raise RuntimeError(
        f"Unit Gram symmetry error: {symmetry_error}"
    )

eigenvalues, eigenvectors = np.linalg.eigh(K_unit)

order = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]

if eigenvalues.min() <= 1e-10:
    raise RuntimeError(
        "Unit Gram has a non-positive or too-small eigenvalue: "
        f"{eigenvalues.min()}"
    )

if max(K_VALUES) > len(eigenvalues):
    raise RuntimeError("Requested k exceeds Unit Gram rank")

# W = V Lambda^(-1/2).
# U_unit = H.T W, but the huge U_unit matrix is never materialized.
W = (
    eigenvectors[:, :max(K_VALUES)]
    / np.sqrt(eigenvalues[:max(K_VALUES)])[None, :]
)

basis_gram = W.T @ K_unit @ W

basis_identity = np.eye(max(K_VALUES))

unit_basis_orthonormality_error = float(
    np.max(np.abs(basis_gram - basis_identity))
)

if unit_basis_orthonormality_error > 1e-8:
    raise RuntimeError(
        "Unit basis orthonormality check failed: "
        f"{unit_basis_orthonormality_error}"
    )

unit_eigen_path = os.path.join(
    OUTPUT_DIR,
    "unit_gram_eigensystem.npz"
)

if os.path.exists(unit_eigen_path):
    raise FileExistsError(
        f"Refusing to overwrite {unit_eigen_path}"
    )

np.savez(
    unit_eigen_path,
    eigenvalues=eigenvalues,
    eigenvectors=eigenvectors,
    row_norms=unit_row_norms,
    basis_gram=basis_gram,
    basis_orthonormality_error=unit_basis_orthonormality_error
)

print("Unit Gram diagonal error:", diagonal_error)
print("Unit Gram symmetry error:", symmetry_error)
print("Smallest eigenvalue:", eigenvalues[-1])
print(
    "Unit basis orthonormality error:",
    unit_basis_orthonormality_error
)
print("Unit eigensystem saved:", unit_eigen_path)
print("Requested k:", K_VALUES)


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

# ============================================================
# 9. UNIT GRAM-SPACE MULTI-GRADIENT PROJECTION
# ============================================================

def project_unit_gradients_multi_k(gradient_dict, k_values):
    """
    Project several independent gradients onto the same Unit
    subspace using Gram-space products.

    If H contains normalized training gradients and
    K_unit = H H.T = V Lambda V.T, then:

        U_unit = H.T V Lambda^(-1/2)

        U_unit.T @ g
          = Lambda^(-1/2) V.T @ (H @ g)

    The large parameter-space basis is never materialized.

    All supplied gradients are processed together, so G is
    streamed once per test batch.
    """

    names = list(gradient_dict.keys())

    if not names:
        raise RuntimeError("No gradients supplied")

    max_k = max(k_values)

    gradient_norm_sq = {}

    for name, gradient in gradient_dict.items():
        g64 = np.asarray(gradient, dtype=np.float64)

        if g64.shape != (P,):
            raise RuntimeError(
                f"{name}: unexpected gradient shape {g64.shape}"
            )

        if not np.isfinite(g64).all():
            raise RuntimeError(f"{name}: non-finite gradient")

        energy = float(np.dot(g64, g64))

        if not np.isfinite(energy) or energy <= 0:
            raise RuntimeError(f"{name}: invalid gradient energy")

        gradient_norm_sq[name] = energy

    # q = H @ [g_1, g_2, ...].
    q = np.zeros(
        (N_TRAIN_BATCHES, len(names)),
        dtype=np.float64
    )

    for chunk_id, start in enumerate(
        range(0, P, CHUNK_SIZE),
        start=1
    ):
        end = min(start + CHUNK_SIZE, P)

        h_chunk = np.asarray(
            G[:, start:end],
            dtype=np.float64
        )

        h_chunk /= unit_row_norms[:, None]

        gradient_chunk = np.column_stack([
            np.asarray(
                gradient_dict[name][start:end],
                dtype=np.float64
            )
            for name in names
        ])

        q += h_chunk @ gradient_chunk

        print(
            f"  Unit projection chunk {chunk_id}/"
            f"{(P + CHUNK_SIZE - 1) // CHUNK_SIZE}",
            end="\r"
        )

    print()

    # Coefficients in the orthonormal Unit basis.
    coefficients = W[:, :max_k].T @ q

    results = {}

    for gradient_position, name in enumerate(names):
        results[name] = {}

        total_energy = gradient_norm_sq[name]

        for k in k_values:
            c_k = coefficients[:k, gradient_position]

            parallel_energy = float(
                np.dot(c_k, c_k)
            )

            if parallel_energy > total_energy * (1.0 + 1e-7):
                raise RuntimeError(
                    f"{name}, k={k}: projection energy exceeds "
                    "total gradient energy"
                )

            orthogonal_energy = max(
                total_energy - parallel_energy,
                0.0
            )

            parallel_fraction = (
                parallel_energy / total_energy
            )

            orthogonal_fraction = (
                orthogonal_energy / total_energy
            )

            energy_sum_error = abs(
                parallel_fraction + orthogonal_fraction - 1.0
            )

            results[name][k] = {
                "total_norm": np.sqrt(total_energy),
                "parallel_energy_fraction": parallel_fraction,
                "orthogonal_energy_fraction": orthogonal_fraction,
                "energy_sum_error": energy_sum_error,
            }

    return results



# ============================================================
# 10. RUN UNIT INDEPENDENT VALIDATION
# ============================================================

rows = []

for batch_id in range(NUM_BATCHES):
    start = batch_id * BATCH_SIZE
    end = start + BATCH_SIZE

    batch_indices = test_indices[start:end]

    x, y, x_mark, x_dec = prepare_batch(batch_indices)

    # Collect clean and both functional-target gradients.
    clean_loss, clean_gradient = collect_gradient(
        y,
        x,
        x_mark,
        x_dec
    )

    gradient_dict = {
        "clean": clean_gradient
    }

    target_info = {}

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

        gradient_name = f"target_beta_{beta:.3f}"

        gradient_dict[gradient_name] = target_gradient

        clean64 = clean_gradient.astype(np.float64)
        target64 = target_gradient.astype(np.float64)

        cosine = float(
            np.dot(clean64, target64)
            / max(
                np.linalg.norm(clean64)
                * np.linalg.norm(target64),
                1e-30
            )
        )

        target_info[beta] = {
            "target_loss": target_loss,
            "gradient_name": gradient_name,
            "gradient_cosine": cosine,
            "mean_error": mean_error,
            "relative_mean_error": relative_mean_error,
        }

        del target, target_gradient

    # One pass over G for all three gradients in this batch.
    projections = project_unit_gradients_multi_k(
        gradient_dict,
        K_VALUES
    )

    for beta in BETAS:
        info = target_info[beta]
        gradient_name = info["gradient_name"]

        for k in K_VALUES:
            clean_metrics = projections["clean"][k]
            target_metrics = projections[gradient_name][k]

            rows.append({
                "batch_id": batch_id,
                "beta": beta,
                "k": k,
                "test_indices": ";".join(
                    str(int(i)) for i in batch_indices
                ),
                "clean_loss": clean_loss,
                "target_loss": info["target_loss"],
                "clean_gradient_norm": clean_metrics["total_norm"],
                "target_gradient_norm": target_metrics["total_norm"],
                "gradient_cosine": info["gradient_cosine"],
                "mean_preservation_error": info["mean_error"],
                "relative_mean_preservation_error":
                    info["relative_mean_error"],
                "clean_parallel_fraction":
                    clean_metrics["parallel_energy_fraction"],
                "clean_orthogonal_fraction":
                    clean_metrics["orthogonal_energy_fraction"],
                "target_parallel_fraction":
                    target_metrics["parallel_energy_fraction"],
                "target_orthogonal_fraction":
                    target_metrics["orthogonal_energy_fraction"],
                "unit_basis_orthonormality_error":
                    unit_basis_orthonormality_error,
                "clean_energy_sum_error":
                    clean_metrics["energy_sum_error"],
                "target_energy_sum_error":
                    target_metrics["energy_sum_error"],
            })

    print(
        f"Batch {batch_id + 1:02d}/{NUM_BATCHES} complete | "
        f"clean_loss={clean_loss:.6f}"
    )

    del gradient_dict, projections, clean_gradient


# ============================================================
# 11. SAVE UNIT BATCH RESULTS — NEVER OVERWRITE
# ============================================================

batch_csv = os.path.join(
    OUTPUT_DIR,
    "independent_projection_v2_unit_batches.csv"
)

summary_csv = os.path.join(
    OUTPUT_DIR,
    "independent_projection_v2_unit_summary.csv"
)

if os.path.exists(batch_csv) or os.path.exists(summary_csv):
    raise FileExistsError(
        "Unit result CSV already exists. Refusing to overwrite."
    )

with open(batch_csv, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)


# ============================================================
# 12. UNIT SUMMARY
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

            "unit_basis_orthonormality_error":
                values("unit_basis_orthonormality_error").max(),

            "max_target_energy_sum_error":
                values("target_energy_sum_error").max(),

            "max_mean_preservation_error":
                values("mean_preservation_error").max(),
        })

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

print("\n===== UNIT VALIDATION SUMMARY =====")

for row in summary_rows:
    print(
        f"beta={row['beta']:.3f} | "
        f"k={row['k']:2d} | "
        f"clean orth={row['clean_orthogonal_mean']:.6f} | "
        f"target orth={row['target_orthogonal_mean']:.6f} | "
        f"cosine={row['gradient_cosine_mean']:.6f} | "
        f"basis_error={row['unit_basis_orthonormality_error']:.3e}"
    )

print("\n===== SAFETY =====")
print("Model parameters unchanged: PASS")
print("No parameter .grad accumulation: PASS")
print("No optimizer step: PASS")
print("Training gradients loaded read-only: PASS")
print("Independent test indices reused from V1: PASS")
print("V2 train/test separation: PASS")
print("Unit basis checked through Gram identity: PASS")

print("\nSaved Unit batch results:", batch_csv)
print("Saved Unit summary:", summary_csv)
print("\nV2 UNIT INDEPENDENT VALIDATION COMPLETE")
