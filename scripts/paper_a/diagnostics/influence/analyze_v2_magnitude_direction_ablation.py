import os
import csv
import gc
import math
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
NUM_BATCHES = 80
NUM_PARAMS = 13_906_278
CHUNK_SIZE = 250_000

RECONSTRUCTION_TOL = 1e-5
BASELINE_ROW_TOL = 1e-4
ORTHONORMALITY_TOL = 1e-7

RANKS = [5, 10, 20, 30]
METHODS = ["uncentered", "hybrid"]

ROOT_DIR = "experiments/clean_gradient_subspace_v2"

CHECKPOINT_PATH = (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

INDEX_PATH = os.path.join(ROOT_DIR, "sample_indices.npy")
GRADIENT_PATH = os.path.join(ROOT_DIR, "clean_gradients_float32.dat")
GRAM_PATH = os.path.join(ROOT_DIR, "clean_gradient_gram.npy")

# Keys are zero-based batch IDs, matching G[batch_id].
# They correspond to displayed batch numbers 65, 69, and 46.
BATCH_GROUPS = {
    64: [15035, 13747, 13559, 12547],
    68: [2255, 10579, 2310, 6643],
    45: [11469, 7245, 14250, 14485],
}

OUTPUT_DIR = os.path.join(
    ROOT_DIR,
    "magnitude_direction_ablation_v1"
)

RESULTS_CSV = os.path.join(OUTPUT_DIR, "ablation_results.csv")
SUMMARY_CSV = os.path.join(OUTPUT_DIR, "ablation_summary.csv")
RECON_CSV = os.path.join(OUTPUT_DIR, "gradient_reconstruction_checks.csv")
NORMS_CSV = os.path.join(OUTPUT_DIR, "individual_gradient_norms.csv")
METADATA_TXT = os.path.join(OUTPUT_DIR, "experiment_metadata.txt")

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# 2. SMALL UTILITIES
# ============================================================

def write_csv(path, rows):
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def flatten_gradient(loss, params, retain_graph):
    gradients = torch.autograd.grad(
        loss,
        params,
        retain_graph=retain_graph,
        create_graph=False,
        allow_unused=True
    )

    flat_parts = []

    for param, grad in zip(params, gradients):
        if grad is None:
            part = torch.zeros(
                param.numel(),
                dtype=param.dtype,
                device="cpu"
            )
        else:
            part = grad.detach().reshape(-1).cpu()

        flat_parts.append(part)

    flat = torch.cat(flat_parts)

    del gradients, flat_parts

    if not torch.isfinite(flat).all():
        raise RuntimeError("Non-finite gradient")

    return flat


def prepare_batch(train_set, sample_indices, device):
    samples = [
        train_set[int(idx)]
        for idx in sample_indices
    ]

    batch = default_collate(samples)
    x, y, clean_y, returned_indices = batch

    x = x.squeeze(2).to(device).permute(0, 2, 1)
    y = y.to(device).permute(0, 2, 1)
    clean_y = clean_y.to(device).permute(0, 2, 1)

    if not torch.equal(y, clean_y):
        raise RuntimeError("Clean-label target mismatch")

    x_mark = torch.zeros(
        x.shape[0],
        x.shape[1],
        4,
        device=device
    )

    x_dec = torch.zeros_like(clean_y)

    return x, clean_y, x_mark, x_dec


def compute_individual_gradients(
    model,
    train_set,
    params,
    sample_indices
):
    x, target, x_mark, x_dec = prepare_batch(
        train_set,
        sample_indices,
        DEVICE
    )
    outputs = model(x, x_mark, x_dec, None)
    outputs = train_set.denormalize(outputs)

    if not torch.isfinite(outputs).all():
        raise RuntimeError("Non-finite model output")

    individual_losses = []

    for i in range(BATCH_SIZE):
        loss_i = F.smooth_l1_loss(
            outputs[i:i + 1],
            target[i:i + 1],
            reduction="mean"
        )
        individual_losses.append(loss_i)

    individual_gradients = []

    for loss_i in individual_losses:
        grad_i = flatten_gradient(
            loss_i,
            params,
            retain_graph=True
        )
        individual_gradients.append(
            grad_i.numpy().astype(np.float32, copy=False)
        )

    batch_loss = F.smooth_l1_loss(
        outputs,
        target,
        reduction="sum"
    ) / target.numel()

    batch_loss_value = float(batch_loss.item())

    batch_gradient = flatten_gradient(
        batch_loss,
        params,
        retain_graph=False
    ).numpy().astype(np.float32, copy=False)

    individual_losses_value = np.asarray(
        [float(loss.item()) for loss in individual_losses],
        dtype=np.float64
    )

    del x, target, x_mark, x_dec, outputs
    del individual_losses, batch_loss

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gradients = np.stack(individual_gradients, axis=0)

    if gradients.shape != (BATCH_SIZE, NUM_PARAMS):
        raise RuntimeError(
            f"Unexpected individual gradient shape: {gradients.shape}"
        )

    if not np.isfinite(gradients).all():
        raise RuntimeError("Non-finite individual gradients")

    return (
        gradients,
        batch_gradient,
        individual_losses_value,
        batch_loss_value
    )
def chunked_individual_gram_and_cross(G, gradients):
    """
    Compute:
        S[i,j] = <g_i, g_j>
        Q[:,i] = G @ g_i

    One pass through the large training-gradient memmap is used.
    """
    n_individual, p = gradients.shape

    S = np.zeros(
        (n_individual, n_individual),
        dtype=np.float64
    )

    Q = np.zeros(
        (NUM_BATCHES, n_individual),
        dtype=np.float64
    )

    for chunk_id, start in enumerate(
        range(0, p, CHUNK_SIZE),
        start=1
    ):
        end = min(start + CHUNK_SIZE, p)

        g_block = np.asarray(
            G[:, start:end],
            dtype=np.float64
        )

        individual_block = gradients[:, start:end].astype(
            np.float64,
            copy=False
        )

        Q += g_block @ individual_block.T
        S += individual_block @ individual_block.T

        print(
            f"  Cross-Gram chunk {chunk_id}/"
            f"{(p + CHUNK_SIZE - 1) // CHUNK_SIZE}"
        )

    S = 0.5 * (S + S.T)

    return S, Q


# ============================================================
# 3. DUAL-GRAM BASIS CONSTRUCTION
# ============================================================
def build_basis(Kmat, method, rank):
    """
    Return coefficient matrix B such that:
        U = X.T @ B
    is an orthonormal parameter-space basis.

    Kmat = X @ X.T.

    For hybrid:
      - rank-1 centered principal directions
      - one orthogonalized mean-gradient direction
    """
    Kmat = np.asarray(Kmat, dtype=np.float64)
    n = Kmat.shape[0]

    if Kmat.shape != (n, n):
        raise RuntimeError("Gram matrix must be square")

    Kmat = 0.5 * (Kmat + Kmat.T)

    if method == "uncentered":
        values, vectors = np.linalg.eigh(Kmat)
        order = np.argsort(values)[::-1]
        values = values[order]
        vectors = vectors[:, order]

        tol = max(float(values[0]) * 1e-12, 1e-14)

        if np.sum(values > tol) < rank:
            raise RuntimeError(
                f"Uncentered numerical rank below {rank}"
            )

        selected_values = values[:rank]
        if np.any(selected_values <= tol):
            raise RuntimeError("Non-positive uncentered eigenvalue")

        B = (
            vectors[:, :rank]
            / np.sqrt(selected_values)[None, :]
        )

    elif method == "hybrid":
        if rank < 2:
            raise ValueError("Hybrid rank must be at least 2")

        one = np.ones(n, dtype=np.float64)
        row_mean = Kmat.mean(axis=1, keepdims=True)
        col_mean = Kmat.mean(axis=0, keepdims=True)
        grand_mean = float(Kmat.mean())

        Kcentered = (
            Kmat
            - row_mean
            - col_mean
            + grand_mean
        )
        Kcentered = 0.5 * (Kcentered + Kcentered.T)

        values, vectors = np.linalg.eigh(Kcentered)
        order = np.argsort(values)[::-1]
        values = values[order]
        vectors = vectors[:, order]

        tol = max(float(values[0]) * 1e-12, 1e-14)

        if np.sum(values > tol) < rank - 1:
            raise RuntimeError(
                f"Centered numerical rank below {rank - 1}"
            )

        selected_values = values[:rank - 1]
        if np.any(selected_values <= tol):
            raise RuntimeError("Non-positive centered eigenvalue")

        mean_norm_sq = float(
            one @ Kmat @ one / (n * n)
        )

        if not np.isfinite(mean_norm_sq) or mean_norm_sq <= 1e-15:
            raise RuntimeError("Invalid mean-gradient norm")

        mean_norm = math.sqrt(mean_norm_sq)

        W = (
            vectors[:, :rank - 1]
            / np.sqrt(selected_values)[None, :]
        )

        mean_coeff = one / (n * mean_norm)

        q = (
            Kmat @ one / (n * mean_norm)
            - mean_norm * one
        )

        a = W.T @ q
        residual = mean_coeff - W @ a

        residual_norm_sq = float(
            residual @ Kmat @ residual
        )

        if (
            not np.isfinite(residual_norm_sq)
            or residual_norm_sq <= 1e-12
        ):
            raise RuntimeError("Invalid orthogonalized mean residual")

        residual /= math.sqrt(residual_norm_sq)

        B = np.column_stack([W, residual])

    else:
        raise ValueError(f"Unknown basis method: {method}")

    basis_gram = B.T @ Kmat @ B
    orth_error = float(
        np.max(np.abs(basis_gram - np.eye(rank)))
    )

    if not np.isfinite(orth_error) or orth_error > ORTHONORMALITY_TOL:
        raise RuntimeError(
            f"{method} rank {rank}: orthonormality error "
            f"{orth_error:.3e}"
        )

    return B, orth_error

def compare_subspaces(
    B_reference,
    B_modified,
    K_reference,
    K_modified,
    cross_gram
):
    """
    Compare:
        U_ref = G.T @ B_reference
        U_mod = A.T @ B_modified

    cross_gram = G @ A.T
    """
    overlap = (
        B_reference.T
        @ cross_gram
        @ B_modified
    )

    singular_values = np.linalg.svd(
        overlap,
        compute_uv=False
    )

    if not np.isfinite(singular_values).all():
        raise RuntimeError("Non-finite principal-angle singular values")

    if singular_values.min() < -1e-7:
        raise RuntimeError("Invalid negative singular value")

    if singular_values.max() > 1.0 + 1e-5:
        raise RuntimeError(
            "Subspace overlap singular value exceeds 1: "
            f"{singular_values.max()}"
        )

    singular_values = np.clip(singular_values, 0.0, 1.0)

    angles = np.degrees(
        np.arccos(singular_values)
    )

    chordal_sq = float(
        np.sum(np.maximum(0.0, 1.0 - singular_values ** 2))
    )
    chordal = math.sqrt(chordal_sq)

    return {
        "max_principal_angle_deg": float(angles.max()),
        "mean_principal_angle_deg": float(angles.mean()),
        "min_principal_angle_deg": float(angles.min()),
        "chordal_distance": chordal,
        "projection_frobenius_distance": math.sqrt(2.0) * chordal,
        "min_overlap_singular_value": float(singular_values.min()),
        "max_overlap_singular_value": float(singular_values.max()),
    }

# ============================================================
# 4. MODIFIED GRAM CONSTRUCTION
# ============================================================

def make_modified_grams(K, batch_id, cross_vector, candidate_norm_sq):
    """
    A equals G except row batch_id is replaced by a candidate gradient.

    cross_vector = G @ candidate_gradient.
    """
    K_modified = K.copy()

    K_modified[:, batch_id] = cross_vector
    K_modified[batch_id, :] = cross_vector
    K_modified[batch_id, batch_id] = candidate_norm_sq

    K_modified = 0.5 * (
        K_modified + K_modified.T
    )

    # Cross matrix is G @ A.T and is generally not symmetric.
    cross_gram = K.copy()
    cross_gram[:, batch_id] = cross_vector

    if not np.isfinite(K_modified).all():
        raise RuntimeError("Modified Gram contains non-finite values")

    if not np.isfinite(cross_gram).all():
        raise RuntimeError("Cross Gram contains non-finite values")

    return K_modified, cross_gram


def coefficient_norm_sq(alpha, S):
    return float(alpha @ S @ alpha)

# 5. INPUT VALIDATION
# ============================================================

print("=" * 76)
print("V2 MAGNITUDE-DIRECTION ABLATION")
print("=" * 76)
print("Device:", DEVICE)
print("Output:", OUTPUT_DIR)
print("Ranks:", RANKS)
print("Methods:", METHODS)

if os.path.exists(OUTPUT_DIR):
    raise FileExistsError(
        f"Output directory already exists. Refusing to overwrite: {OUTPUT_DIR}"
    )

for path in [
    CHECKPOINT_PATH,
    INDEX_PATH,
    GRADIENT_PATH,
    GRAM_PATH
]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

indices = np.load(INDEX_PATH).astype(np.int64)

if indices.shape != (NUM_BATCHES * BATCH_SIZE,):
    raise RuntimeError(
        f"Unexpected sample index shape: {indices.shape}"
    )

for batch_id, expected in BATCH_GROUPS.items():
    start = batch_id * BATCH_SIZE
    actual = indices[start:start + BATCH_SIZE].tolist()

    if actual != expected:
        raise RuntimeError(
            f"Batch {batch_id} index mismatch: {actual} != {expected}"
        )

print("Selected sample-index verification: PASS")

expected_bytes = NUM_BATCHES * NUM_PARAMS * np.dtype(np.float32).itemsize
actual_bytes = os.path.getsize(GRADIENT_PATH)

if actual_bytes != expected_bytes:
    raise RuntimeError(
        f"Gradient memmap size mismatch: "
        f"{actual_bytes} != {expected_bytes}"
    )

G = np.memmap(
    GRADIENT_PATH,
    dtype=np.float32,
    mode="r",
    shape=(NUM_BATCHES, NUM_PARAMS)
)

K = np.load(GRAM_PATH).astype(np.float64)

if K.shape != (NUM_BATCHES, NUM_BATCHES):
    raise RuntimeError(f"Unexpected Gram shape: {K.shape}")

if not np.isfinite(K).all():
    raise RuntimeError("Non-finite baseline Gram")

symmetry_error = float(np.max(np.abs(K - K.T)))

if symmetry_error > 1e-5:
    raise RuntimeError(
        f"Baseline Gram symmetry error: {symmetry_error}"
    )
K = 0.5 * (K + K.T)

# Validate the Gram diagonal against the actual memmap row norms.
row_norm_sq = np.zeros(NUM_BATCHES, dtype=np.float64)

for start in range(0, NUM_PARAMS, CHUNK_SIZE):
    end = min(start + CHUNK_SIZE, NUM_PARAMS)
    block = np.asarray(G[:, start:end], dtype=np.float64)
    row_norm_sq += np.sum(block * block, axis=1)

diagonal_relative_error = float(
    np.max(
        np.abs(np.diag(K) - row_norm_sq)
        / np.maximum(row_norm_sq, 1e-30)
    )
)

if diagonal_relative_error > 1e-4:
    raise RuntimeError(
        "Baseline Gram diagonal does not match gradient memmap: "
        f"{diagonal_relative_error}"
    )

print("Gradient memmap shape:", G.shape)
print("Baseline Gram shape:", K.shape)
print("Baseline Gram symmetry error:", symmetry_error)
print("Baseline Gram diagonal relative error:", diagonal_relative_error)


# ============================================================
# 6. FIXED MODEL AND DATASET
# ============================================================

config = parser_args()

if (
    config.dataset != "PEMS03"
    or config.model_name != "FEDformer"
):
    raise RuntimeError("This script expects PEMS03 + FEDformer")

raw_data = np.load(
    config.Dataset.data_filename
)["data"]

train_end = int(0.6 * len(raw_data))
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

model = FEDformer(config.Model).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

if checkpoint["seed"] != SEED:
    raise RuntimeError("Unexpected checkpoint seed")

if checkpoint["epoch"] != 65:
    raise RuntimeError("Unexpected checkpoint epoch")

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

named_params = [
    (name, param)
    for name, param in model.named_parameters()
    if param.requires_grad
]

params = [param for _, param in named_params]
P = sum(param.numel() for param in params)

if P != NUM_PARAMS:
    raise RuntimeError(
        f"Unexpected trainable parameter count: {P}"
    )

if any(param.grad is not None for param in params):
    raise RuntimeError("Unexpected pre-existing parameter gradients")

parameter_snapshot = [
    param.detach().cpu().clone()
    for param in params
]

print("Checkpoint:", CHECKPOINT_PATH)
print("Checkpoint epoch:", checkpoint["epoch"])
print("Trainable parameters:", f"{P:,}")
print("Model mode: eval")

# ============================================================
# 7. BASELINE REFERENCE BASES
# ============================================================

reference_bases = {}
reference_orth_errors = {}

for method in METHODS:
    for rank in RANKS:
        B, orth_error = build_basis(K, method, rank)
        reference_bases[(method, rank)] = B
        reference_orth_errors[(method, rank)] = orth_error

        print(
            f"Reference basis | {method:10s} | "
            f"rank={rank:2d} | orth_error={orth_error:.3e}"
        )


# ============================================================
# 8. RUN ABLATION
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=False)

result_rows = []
reconstruction_rows = []
norm_rows = []

for batch_id, sample_indices in BATCH_GROUPS.items():
    print("\n" + "=" * 76)
    print("PROCESSING BATCH ID:", batch_id)
    print("Displayed batch number:", batch_id + 1)
    print("Sample indices:", sample_indices)
    print("=" * 76)

    (
        gradients,
        batch_gradient,
        individual_losses,
        batch_loss_value
    ) = compute_individual_gradients(
            model,
            train_set,
            params,
            sample_indices
        )
    # Reconstruct the original batch gradient from four individual gradients.
    g_mean = gradients.astype(np.float64).mean(axis=0)
    g_batch64 = batch_gradient.astype(np.float64)

    absolute_reconstruction_error = float(
        np.linalg.norm(g_batch64 - g_mean)
    )

    batch_norm = float(np.linalg.norm(g_batch64))

    relative_reconstruction_error = (
        absolute_reconstruction_error
        / max(batch_norm, 1e-30)
    )

    baseline_row = np.asarray(
        G[batch_id],
        dtype=np.float64
    )

    baseline_row_error = float(
        np.linalg.norm(baseline_row - g_batch64)
        / max(np.linalg.norm(g_batch64), 1e-30)
    )

    loss_difference = abs(
        float(individual_losses.mean()) - batch_loss_value
    )

    if loss_difference > 1e-4:
        raise RuntimeError(
            f"Batch {batch_id}: batch loss does not match "
            "the mean individual loss"
        )

    print(
        "Batch-vs-individual mean loss difference:",
        loss_difference
    )

    print(
        "Relative individual-to-batch reconstruction error:",
        relative_reconstruction_error
    )
    print(
        "Stored V2 row relative error:",
        baseline_row_error
    )

    if relative_reconstruction_error > RECONSTRUCTION_TOL:
        raise RuntimeError(
            f"Batch {batch_id}: individual gradient reconstruction failed"
        )

    if baseline_row_error > BASELINE_ROW_TOL:
        raise RuntimeError(
            f"Batch {batch_id}: recomputed batch gradient does not match "
            "the stored V2 row"
        )
    reconstruction_rows.append({
        "batch_id_zero_based": batch_id,
        "batch_number_one_based": batch_id + 1,
        "sample_indices": ";".join(str(x) for x in sample_indices),
        "batch_loss": batch_loss_value,
        "mean_individual_loss": float(individual_losses.mean()),
        "loss_difference": loss_difference,
        "batch_gradient_norm": batch_norm,
        "absolute_reconstruction_error": absolute_reconstruction_error,
        "relative_reconstruction_error": relative_reconstruction_error,
        "baseline_stored_row_relative_error": baseline_row_error,
        "validation": "PASS"
    })

    # Compute the 4x4 individual-gradient Gram and G @ individual gradients.
    S, Q = chunked_individual_gram_and_cross(G, gradients)

    individual_norms = np.sqrt(
        np.maximum(np.diag(S), 0.0)
    )

    if not np.isfinite(individual_norms).all():
        raise RuntimeError("Invalid individual gradient norms")

    if np.any(individual_norms <= 1e-15):
        raise RuntimeError("Zero or near-zero individual gradient")

    mean_individual_norm = float(individual_norms.mean())

    for i in range(BATCH_SIZE):
        norm_rows.append({
            "batch_id_zero_based": batch_id,
            "batch_number_one_based": batch_id + 1,
            "sample_position": i + 1,
            "sample_index": sample_indices[i],
            "gradient_norm": float(individual_norms[i]),
            "relative_to_mean_individual_norm": float(
                individual_norms[i] / mean_individual_norm
            )
        })

    # Original batch = arithmetic mean of all four sample gradients.
    alpha_original = np.full(
        BATCH_SIZE,
        1.0 / BATCH_SIZE,
        dtype=np.float64
    )

    original_norm_sq = coefficient_norm_sq(
        alpha_original,
        S
    )
    original_norm = math.sqrt(max(original_norm_sq, 0.0))

    stored_norm = math.sqrt(max(float(K[batch_id, batch_id]), 0.0))

    if abs(original_norm - stored_norm) / max(stored_norm, 1e-30) > 1e-4:
        raise RuntimeError(
            "Reconstructed original gradient norm does not match V2 row norm"
        )

    # Equalize each individual gradient to the mean individual norm,
    # then average the four equalized vectors.
    alpha_equal = (
        mean_individual_norm
        / (BATCH_SIZE * individual_norms)
    )

    equal_norm_sq = coefficient_norm_sq(alpha_equal, S)
    equal_norm = math.sqrt(max(equal_norm_sq, 0.0))

    if equal_norm <= 1e-15:
        raise RuntimeError("Equal-norm aggregate has near-zero norm")

    # Control: same equal-norm aggregate direction, but match the final
    # aggregate norm to the original batch-gradient norm.
    alpha_equal_matched = (
        alpha_equal * original_norm / equal_norm
    )
    scenarios = []

    scenarios.append({
        "scenario_type": "original_reconstruction",
        "scenario_label": "Original batch reconstructed from four samples",
        "heldout_position": "",
        "heldout_sample_index": "",
        "alpha": alpha_original
    })

    scenarios.append({
        "scenario_type": "equal_norm_fixed_scale",
        "scenario_label": "Equal-norm aggregate; fixed mean-individual scale",
        "heldout_position": "",
        "heldout_sample_index": "",
        "alpha": alpha_equal
    })

    scenarios.append({
        "scenario_type": "equal_norm_norm_matched",
        "scenario_label": "Equal-norm aggregate; final norm matched to original",
        "heldout_position": "",
        "heldout_sample_index": "",
        "alpha": alpha_equal_matched
    })

    # Four leave-one-sample-out cases.
    for heldout in range(BATCH_SIZE):
        keep = np.ones(BATCH_SIZE, dtype=bool)
        keep[heldout] = False

        alpha_loo = np.zeros(BATCH_SIZE, dtype=np.float64)
        alpha_loo[keep] = 1.0 / 3.0

        loo_norm_sq = coefficient_norm_sq(alpha_loo, S)
        loo_norm = math.sqrt(max(loo_norm_sq, 0.0))

        alpha_equal_loo = np.zeros(
            BATCH_SIZE,
            dtype=np.float64
        )
        alpha_equal_loo[keep] = (
            mean_individual_norm
            / (3.0 * individual_norms[keep])
        )

        equal_loo_norm_sq = coefficient_norm_sq(
            alpha_equal_loo,
            S
        )
        equal_loo_norm = math.sqrt(
            max(equal_loo_norm_sq, 0.0)
        )

        if equal_loo_norm <= 1e-15:
            raise RuntimeError(
                f"Batch {batch_id}, heldout {heldout}: "
                "equal-norm LOO aggregate has near-zero norm"
            )

        alpha_equal_loo_matched = (
            alpha_equal_loo
            * loo_norm / equal_loo_norm
        )

        scenarios.append({
            "scenario_type": "original_loo",
            "scenario_label": "Original mean of the three retained samples",
            "heldout_position": heldout + 1,
            "heldout_sample_index": sample_indices[heldout],
            "alpha": alpha_loo
        })
        scenarios.append({
            "scenario_type": "equal_norm_loo_fixed_scale",
            "scenario_label": (
                "Equal-norm mean of three retained samples; "
                "original batch scale"
            ),
            "heldout_position": heldout + 1,
            "heldout_sample_index": sample_indices[heldout],
            "alpha": alpha_equal_loo
        })

        scenarios.append({
            "scenario_type": "equal_norm_loo_norm_matched",
            "scenario_label": (
                "Equal-norm LOO; final norm matched to original LOO"
            ),
            "heldout_position": heldout + 1,
            "heldout_sample_index": sample_indices[heldout],
            "alpha": alpha_equal_loo_matched
        })

    # Each scenario changes only one row in the 80-row training-gradient matrix.
    for scenario_id, scenario in enumerate(scenarios, start=1):
        alpha = scenario["alpha"]

        candidate_norm_sq = coefficient_norm_sq(alpha, S)

        if (
            not np.isfinite(candidate_norm_sq)
            or candidate_norm_sq <= 1e-20
        ):
            raise RuntimeError(
                f"Invalid candidate norm: {scenario['scenario_type']}"
            )

        candidate_norm = math.sqrt(candidate_norm_sq)

        # G @ candidate = (G @ individual_gradients) @ alpha.
        cross_vector = Q @ alpha

        K_modified, cross_gram = make_modified_grams(
            K,
            batch_id,
            cross_vector,
            candidate_norm_sq
        )

        cosine_to_original = float(
            (alpha @ S @ alpha_original)
            / max(candidate_norm * original_norm, 1e-30)
        )
        cosine_to_original = float(
            np.clip(cosine_to_original, -1.0, 1.0)
        )

        alpha_text = ";".join(
            f"{x:.12e}" for x in alpha
        )

        for method in METHODS:
            for rank in RANKS:
                B_reference = reference_bases[(method, rank)]

                B_modified, modified_orth_error = build_basis(
                    K_modified,
                    method,
                    rank
                )

                metrics = compare_subspaces(
                    B_reference,
                    B_modified,
                    K,
                    K_modified,
                    cross_gram
                )

                result_rows.append({
                    "batch_id_zero_based": batch_id,
                    "batch_number_one_based": batch_id + 1,
                    "sample_indices": ";".join(
                        str(x) for x in sample_indices
                    ),
                    "scenario_type": scenario["scenario_type"],
                    "scenario_label": scenario["scenario_label"],
                    "heldout_position": scenario["heldout_position"],
                    "heldout_sample_index": scenario["heldout_sample_index"],
                    "method": method,
                    "rank": rank,
                    "candidate_gradient_norm": candidate_norm,
                    "original_gradient_norm": original_norm,
                    "candidate_to_original_norm_ratio": (
                        candidate_norm / max(original_norm, 1e-30)
                    ),
                    "mean_individual_gradient_norm": mean_individual_norm,
                    "gradient_cosine_to_original": cosine_to_original,
                    "coefficients": alpha_text,
                    "reference_orthonormality_error":
                        reference_orth_errors[(method, rank)],
                    "modified_orthonormality_error": modified_orth_error,
                    **metrics
                })
        if scenario_id % 5 == 0 or scenario_id == len(scenarios):
            print(
                f"Scenario {scenario_id}/{len(scenarios)} complete: "
                f"{scenario['scenario_type']} "
                f"{scenario['heldout_sample_index']}"
            )

    del gradients, batch_gradient, S, Q
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
# ============================================================
# 9. SAVE RESULTS AND SUMMARY
# ============================================================

write_csv(RESULTS_CSV, result_rows)
write_csv(RECON_CSV, reconstruction_rows)
write_csv(NORMS_CSV, norm_rows)

summary_rows = []

scenario_types = [
    "original_reconstruction",
    "equal_norm_fixed_scale",
    "equal_norm_norm_matched",
    "original_loo",
    "equal_norm_loo_fixed_scale",
    "equal_norm_loo_norm_matched"
]

metric_names = [
    "max_principal_angle_deg",
    "mean_principal_angle_deg",
    "chordal_distance",
    "projection_frobenius_distance",
    "candidate_to_original_norm_ratio",
    "gradient_cosine_to_original",
    "modified_orthonormality_error"
]

for method in METHODS:
    for rank in RANKS:
        for scenario_type in scenario_types:
            selected = [
                row for row in result_rows
                if row["method"] == method
                and row["rank"] == rank
                and row["scenario_type"] == scenario_type
            ]

            if not selected:
                continue

            summary = {
                "method": method,
                "rank": rank,
                "scenario_type": scenario_type,
                "num_cases": len(selected),
                "num_batches": len(set(
                    row["batch_id_zero_based"] for row in selected
                ))
            }

            for metric in metric_names:
                values = np.asarray(
                    [row[metric] for row in selected],
                    dtype=np.float64
                )

                summary[f"{metric}_mean"] = float(values.mean())
                summary[f"{metric}_std"] = float(values.std())
                summary[f"{metric}_min"] = float(values.min())
                summary[f"{metric}_max"] = float(values.max())

            summary_rows.append(summary)

write_csv(SUMMARY_CSV, summary_rows)
# ============================================================
# 10. FINAL SAFETY CHECKS
# ============================================================

if any(param.grad is not None for param in params):
    raise RuntimeError("Unexpected parameter .grad accumulation")

for param, before in zip(params, parameter_snapshot):
    if not torch.equal(param.detach().cpu(), before):
        raise RuntimeError("Model parameters changed during analysis")

if len(reconstruction_rows) != len(BATCH_GROUPS):
    raise RuntimeError("Unexpected reconstruction-check count")

if any(row["validation"] != "PASS" for row in reconstruction_rows):
    raise RuntimeError("At least one reconstruction check failed")

metadata = [
    "V2 MAGNITUDE-DIRECTION ABLATION",
    "=" * 72,
    f"Device: {DEVICE}",
    f"Checkpoint: {CHECKPOINT_PATH}",
    f"Checkpoint seed: {checkpoint['seed']}",
    f"Checkpoint epoch: {checkpoint['epoch']}",
    f"Training batches: {NUM_BATCHES}",
    f"Batch size: {BATCH_SIZE}",
    f"Parameter dimension: {NUM_PARAMS}",
    f"Ranks: {RANKS}",
    f"Methods: {METHODS}",
    f"Selected zero-based batch IDs: {list(BATCH_GROUPS.keys())}",
    f"Number of scenarios: {len(result_rows) // (len(METHODS) * len(RANKS))}",
    f"Number of result rows: {len(result_rows)}",
    f"Reconstruction tolerance: {RECONSTRUCTION_TOL}",
    f"Baseline-row tolerance: {BASELINE_ROW_TOL}",
    "",
    "Equal-norm definition:",
    "s = mean(norm(g_i)) over all four samples in the original batch",
    "Equal-norm full batch = mean_i(s * g_i / norm(g_i))",
    "",
    "Equal-norm LOO definition:",
    "The same original-batch scale s is retained.",
    "Only the three non-held-out sample directions are averaged.",
    "",
    "Norm-matched controls:",
    "Equal-norm aggregate is rescaled to the norm of its corresponding",
    "original aggregate (full batch or three-sample LOO).",
    "",
    "Only one selected training-gradient row is replaced per scenario.",
    "Original V2 gradient memmap and Gram matrix are read-only.",
    "No optimizer step is performed.",
    "Model parameters are checked unchanged.",
    "Parameter .grad accumulation is checked absent.",
    "",
    "Final safety:",
    "Model parameters unchanged: PASS",
    "No parameter .grad accumulation: PASS",
    "All selected sample-index checks: PASS",
    "All gradient reconstruction checks: PASS",
    "All basis orthonormality checks: PASS",
]

with open(METADATA_TXT, "w") as f:
    f.write("\n".join(metadata) + "\n")

print("\n" + "=" * 76)
print("MAGNITUDE-DIRECTION ABLATION COMPLETE")
print("=" * 76)
print("Result rows:", len(result_rows))
print("Summary rows:", len(summary_rows))
print("Reconstruction checks:", len(reconstruction_rows))
print("Results:", RESULTS_CSV)
print("Summary:", SUMMARY_CSV)
print("Reconstruction:", RECON_CSV)
print("Individual norms:", NORMS_CSV)
print("Metadata:", METADATA_TXT)
print("Original V2 gradients: READ ONLY")
print("Original V2 Gram: READ ONLY")
print("Model parameters unchanged: PASS")
print("No parameter .grad accumulation: PASS")
print("All reconstruction checks: PASS")
print("All basis orthonormality checks: PASS")
