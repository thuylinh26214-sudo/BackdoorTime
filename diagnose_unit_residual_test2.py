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
# CONFIGURATION
# ============================================================

V2_DIR = "experiments/clean_gradient_subspace_v2"
TEST_DIR = os.path.join(
    V2_DIR, "independent_validation_test2"
)
UNIT_DIR = os.path.join(TEST_DIR, "unit")
OUTPUT_DIR = os.path.join(
    TEST_DIR, "unit_residual_diagnostic"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

TEST_INDEX_PATH = os.path.join(
    TEST_DIR, "independent_sample_indices_test2.npy"
)

EIGEN_PATH = os.path.join(
    UNIT_DIR, "unit_gram_eigensystem.npz"
)

CHECKPOINT_PATH = (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

BATCH_IDS = [3, 4]       # zero-based
BATCH_SIZE = 4
K_VALUES = [15, 30, 50, 70]
BETAS = [0.01, 0.025]

N = 80
CHUNK_SIZE = 262144
EXPECTED_P = 13906278

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(2027)
np.random.seed(2027)


# ============================================================
# LOAD DATASET AND TEST INDICES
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

test_indices = np.load(
    TEST_INDEX_PATH
).astype(np.int64)

assert test_indices.shape == (80,)
assert len(np.unique(test_indices)) == 80


# ============================================================
# LOAD MODEL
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
    (name, p)
    for name, p in model.named_parameters()
    if p.requires_grad
]

params = [p for _, p in named_params]

P = sum(p.numel() for p in params)
assert P == EXPECTED_P


# ============================================================
# LOAD UNIT EIGENSYSTEM
# ============================================================

z = np.load(EIGEN_PATH)

eigenvalues = z["eigenvalues"]
eigenvectors = z["eigenvectors"]
row_norms = z["row_norms"]

assert eigenvalues.shape == (N,)
assert eigenvectors.shape == (N, N)
assert row_norms.shape == (N,)
assert np.isfinite(eigenvalues).all()
assert np.isfinite(eigenvectors).all()
assert np.isfinite(row_norms).all()
assert np.all(row_norms > 0)

max_k = max(K_VALUES)

W = (
    eigenvectors[:, :max_k]
    / np.sqrt(eigenvalues[:max_k])[None, :]
)

# Verify the saved Unit basis without materializing U.
G_PATH = os.path.join(
    V2_DIR, "clean_gradients_float32.dat"
)

G = np.memmap(
    G_PATH,
    dtype=np.float32,
    mode="r",
    shape=(N, P)
)

K_unit = np.zeros((N, N), dtype=np.float64)

for start in range(0, P, CHUNK_SIZE):
    end = min(start + CHUNK_SIZE, P)

    block = np.asarray(
        G[:, start:end],
        dtype=np.float64
    )
    block /= row_norms[:, None]
    K_unit += block @ block.T

K_unit = 0.5 * (K_unit + K_unit.T)

basis_gram = W.T @ K_unit @ W

basis_error = float(
    np.max(np.abs(
        basis_gram - np.eye(max_k)
    ))
)

print("Unit basis orthonormality error:", basis_error)

if basis_error > 1e-8:
    raise RuntimeError("Unit basis orthonormality check failed")


# ============================================================
# HELPERS
# ============================================================

def prepare_batch(indices):
    samples = [
        train_set[int(idx)]
        for idx in indices
    ]

    batch = default_collate(samples)

    x, y, clean_y, actual_indices = batch

    x = x.squeeze(2).to(DEVICE).permute(0, 2, 1)
    y = y.to(DEVICE).permute(0, 2, 1)
    clean_y = clean_y.to(DEVICE).permute(0, 2, 1)

    if not torch.equal(y, clean_y):
        raise RuntimeError("Clean target mismatch")

    x_mark = torch.zeros(
        x.shape[0], x.shape[1], 4, device=DEVICE
    )
    x_dec = torch.zeros_like(y)

    return x, y, x_mark, x_dec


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
        dim=-1, keepdim=True
    )

    scale = mu / weighted_mean.clamp_min(eps)

    target = torch.where(
        mu > eps,
        weighted * scale,
        y64
    )

    return target.to(original_dtype)


def collect_gradient(target, x, x_mark, x_dec):
    outputs = model(x, x_mark, x_dec, None)
    outputs = train_set.denormalize(outputs)

    loss = F.smooth_l1_loss(
        outputs,
        target,
        reduction="sum"
    ) / target.numel()

    gradients = torch.autograd.grad(
        loss,
        params,
        allow_unused=True,
        create_graph=False
    )

    parts = []

    for param, grad in zip(params, gradients):
        if grad is None:
            part = np.zeros(
                param.numel(), dtype=np.float32
            )
        else:
            part = (
                grad.detach()
                .cpu()
                .reshape(-1)
                .float()
                .numpy()
            )
        parts.append(part)

    flat = np.concatenate(parts)

    if flat.shape != (P,) or not np.isfinite(flat).all():
        raise RuntimeError("Invalid validation gradient")

    return float(loss.item()), flat


def unit_projection_diagnostic(g):
    """
    Compute direct residual and Pythagorean residual
    for each requested k.

    U_k is implicit:
        U_k = H.T @ W_k

    c_k = U_k.T @ g = W_k.T @ (H @ g)
    """

    g64 = np.asarray(g, dtype=np.float64)
    total_energy = float(np.dot(g64, g64))

    if total_energy <= 0:
        raise RuntimeError("Invalid gradient norm")

    # q = H @ g
    q = np.zeros(N, dtype=np.float64)

    # Also retain chunked H and g to compute residual below.
    for start in range(0, P, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, P)

        h = np.asarray(
            G[:, start:end],
            dtype=np.float64
        )
        h /= row_norms[:, None]

        q += h @ g64[start:end]

    coefficients = W.T @ q

    results = {}

    for k in K_VALUES:
        c = coefficients[:k]

        parallel_energy = float(np.dot(c, c))
        pythagorean_energy = max(
            total_energy - parallel_energy, 0.0
        )

        # Direct residual energy and U.T @ residual.
        residual_energy = 0.0
        residual_projection = np.zeros(
            k, dtype=np.float64
        )

        wk = W[:, :k]

        for start in range(0, P, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, P)

            h = np.asarray(
                G[:, start:end],
                dtype=np.float64
            )
            h /= row_norms[:, None]

            # U_chunk = H_chunk.T @ W_k
            u_chunk = h.T @ wk

            g_chunk = g64[start:end]
            r_chunk = g_chunk - u_chunk @ c

            residual_energy += float(
                np.dot(r_chunk, r_chunk)
            )

            residual_projection += (
                u_chunk.T @ r_chunk
            )

        direct_fraction = residual_energy / total_energy
        pyth_fraction = pythagorean_energy / total_energy

        orth_error = (
            np.linalg.norm(residual_projection)
            / np.sqrt(total_energy)
        )

        results[k] = {
            "total_norm": np.sqrt(total_energy),
            "parallel_fraction": parallel_energy / total_energy,
            "direct_orthogonal_fraction": direct_fraction,
            "pythagorean_orthogonal_fraction": pyth_fraction,
            "fraction_difference": direct_fraction - pyth_fraction,
            "residual_orthogonality_error": orth_error,
        }

    return results


# ============================================================
# RUN ONLY BATCH 3 AND 4
# ============================================================

rows = []

for batch_id in BATCH_IDS:
    start = batch_id * BATCH_SIZE
    end = start + BATCH_SIZE

    indices = test_indices[start:end]

    print("\nBatch:", batch_id)
    print("Indices:", indices.tolist())

    x, y, x_mark, x_dec = prepare_batch(indices)

    gradient_dict = {}

    clean_loss, gradient_dict["clean"] = collect_gradient(
        y, x, x_mark, x_dec
    )

    for beta in BETAS:
        target = operator_c(y, beta)

        name = f"target_beta_{beta:.3f}"

        target_loss, gradient_dict[name] = collect_gradient(
            target, x, x_mark, x_dec
        )

        print(
            f"{name}: loss={target_loss:.8f}"
        )

    print("Clean loss:", clean_loss)

    for name, gradient in gradient_dict.items():
        print("\nGradient:", name)

        diagnostic = unit_projection_diagnostic(
            gradient
        )

        for k, values in diagnostic.items():
            row = {
                "batch_id": batch_id,
                "gradient": name,
                "k": k,
                "total_norm": values["total_norm"],
                "parallel_fraction": values["parallel_fraction"],
                "direct_orthogonal_fraction":
                    values["direct_orthogonal_fraction"],
                "pythagorean_orthogonal_fraction":
                    values["pythagorean_orthogonal_fraction"],
                "fraction_difference":
                    values["fraction_difference"],
                "residual_orthogonality_error":
                    values["residual_orthogonality_error"],
                "basis_orthonormality_error": basis_error,
                "test_indices": ";".join(
                    str(int(i)) for i in indices
                ),
            }

            rows.append(row)

            print(
                f"k={k:2d} | "
                f"direct={values['direct_orthogonal_fraction']:.10f} | "
                f"pyth={values['pythagorean_orthogonal_fraction']:.10f} | "
                f"diff={values['fraction_difference']:.3e} | "
                f"orth_err={values['residual_orthogonality_error']:.3e}"
            )

    del gradient_dict


# ============================================================
# SAVE NEW DIAGNOSTIC OUTPUT
# ============================================================

output_path = os.path.join(
    OUTPUT_DIR,
    "unit_direct_residual_diagnostic.csv"
)

if os.path.exists(output_path):
    raise FileExistsError(
        f"Refusing to overwrite: {output_path}"
    )

with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nSaved:", output_path)
print("Rows:", len(rows))
print("Diagnostic completed.")
