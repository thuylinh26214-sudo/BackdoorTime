import os
import csv
import gc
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
RANKS = [5, 10, 20, 30]

ROOT_DIR = "experiments/clean_gradient_subspace_v2"

CHECKPOINT_PATH = (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

INDEX_PATH = os.path.join(ROOT_DIR, "sample_indices.npy")
GRADIENT_PATH = os.path.join(ROOT_DIR, "clean_gradients_float32.dat")
GRAM_PATH = os.path.join(ROOT_DIR, "clean_gradient_gram.npy")

BATCH_GROUPS = {
    64: [15035, 13747, 13559, 12547],
    68: [2255, 10579, 2310, 6643],
    45: [11469, 7245, 14250, 14485],
}

OUTPUT_DIR = os.path.join(
    ROOT_DIR,
    "influential_sample_loo_subspace_v1"
)

if os.path.exists(OUTPUT_DIR):
    raise FileExistsError(
        f"Output already exists: {OUTPUT_DIR}. "
        "Do not overwrite previous results."
    )

RESULT_CSV = os.path.join(
    OUTPUT_DIR, "loo_subspace_stability.csv"
)
RECON_CSV = os.path.join(
    OUTPUT_DIR, "reconstruction_checks.csv"
)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 76)
print("V2 SAMPLE-LEVEL LEAVE-ONE-OUT SUBSPACE ANALYSIS")
print("=" * 76)
print("Device:", DEVICE)
print("PyTorch:", torch.__version__)
print("Ranks:", RANKS)
print("Output:", OUTPUT_DIR)


# ============================================================
# 2. INPUT VALIDATION
# ============================================================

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
            f"Batch {batch_id} index mismatch: "
            f"{actual} != {expected}"
        )

print("Sample-index verification: PASS")

G = np.memmap(
    GRADIENT_PATH,
    dtype=np.float32,
    mode="r",
    shape=(NUM_BATCHES, NUM_PARAMS)
)

K = np.load(GRAM_PATH).astype(np.float64)

if K.shape != (NUM_BATCHES, NUM_BATCHES):
    raise RuntimeError(
        f"Unexpected Gram matrix shape: {K.shape}"
    )

if not np.isfinite(K).all():
    raise RuntimeError("Gram matrix contains non-finite values")

symmetry_error = float(np.max(np.abs(K - K.T)))

if symmetry_error > 1e-5:
    raise RuntimeError(
        f"Gram matrix symmetry error: {symmetry_error}"
    )

K = 0.5 * (K + K.T)

print("Gradient matrix shape:", G.shape)
print("Gram matrix shape:", K.shape)
print("Gram symmetry error:", symmetry_error)


# ============================================================
# 3. BASELINE EIGENSYSTEM
# ============================================================

base_evals, base_evecs = np.linalg.eigh(K)

order = np.argsort(base_evals)[::-1]

base_evals = np.maximum(base_evals[order], 0.0)
base_evecs = base_evecs[:, order]

if base_evals[0] <= 0:
    raise RuntimeError(
        "Baseline Gram matrix has no positive eigenvalues"
    )

positive_tol = max(base_evals[0] * 1e-12, 1e-14)

positive_count = int(
    np.sum(base_evals > positive_tol)
)

if max(RANKS) > positive_count:
    raise RuntimeError(
        f"Requested rank {max(RANKS)} exceeds "
        f"positive numerical rank {positive_count}"
    )

print("Baseline positive numerical rank:", positive_count)


# ============================================================
# 4. LOAD DATA AND FIXED CLEAN MODEL
# ============================================================

config = parser_args()

if (
    config.dataset != "PEMS03"
    or config.model_name != "FEDformer"
):
    raise RuntimeError(
        "This script expects PEMS03 + FEDformer"
    )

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
    raise RuntimeError(
        "Unexpected pre-existing parameter gradients"
    )

print("Checkpoint:", CHECKPOINT_PATH)
print("Checkpoint epoch:", checkpoint["epoch"])
print("Trainable parameters:", f"{P:,}")
print("Model mode: eval")


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def prepare_batch(sample_indices):

    samples = [
        train_set[int(idx)]
        for idx in sample_indices
    ]

    batch = default_collate(samples)

    x, y, clean_y, returned_indices = batch

    x = x.squeeze(2).to(DEVICE).permute(0, 2, 1)
    y = y.to(DEVICE).permute(0, 2, 1)
    clean_y = clean_y.to(DEVICE).permute(0, 2, 1)

    if not torch.equal(y, clean_y):
        raise RuntimeError(
            "Clean-label target mismatch"
        )

    x_mark = torch.zeros(
        x.shape[0],
        x.shape[1],
        4,
        device=DEVICE
    )

    x_dec = torch.zeros_like(clean_y)

    return x, clean_y, x_mark, x_dec


def flatten_gradient(loss, retain_graph):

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


def dot_all_baseline_rows(vector):
    """
    Return q[i] = G[i] dot vector.

    Accumulate chunk results in float64.
    Do not create a full copy of the gradient matrix.
    """

    if vector.shape != (P,):
        raise RuntimeError(
            f"Unexpected vector shape: {vector.shape}"
        )

    q = np.zeros(NUM_BATCHES, dtype=np.float64)

    vector = np.asarray(
        vector,
        dtype=np.float32
    )

    for start in range(0, P, CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, P)

        block = np.asarray(
            G[:, start:end],
            dtype=np.float32
        )

        v_chunk = vector[start:end]

        partial = block @ v_chunk

        q += partial.astype(np.float64)

    return q


def squared_norm_chunked(vector):

    total = 0.0

    for start in range(0, P, CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, P)

        chunk = np.asarray(
            vector[start:end],
            dtype=np.float64
        )

        total += float(np.dot(chunk, chunk))

    return total


def subspace_metrics(modified_gram, cross_gram, rank):
    """
    Compare parameter-space right singular subspaces.

    Baseline:
        U = G.T @ V @ diag(1/sqrt(lambda))

    Modified:
        U' = G'.T @ V' @ diag(1/sqrt(lambda'))

    Cross-subspace matrix:
        U.T @ U'
        = diag(1/sqrt(lambda))
          @ V.T @ (G @ G'.T)
          @ V'
          @ diag(1/sqrt(lambda'))
    """

    evals_new, evecs_new = np.linalg.eigh(
        modified_gram
    )

    order_new = np.argsort(evals_new)[::-1]

    evals_new = np.maximum(
        evals_new[order_new],
        0.0
    )

    evecs_new = evecs_new[:, order_new]

    evals_old_r = base_evals[:rank]
    evals_new_r = evals_new[:rank]

    tol_old = max(
        base_evals[0] * 1e-12,
        1e-14
    )

    tol_new = max(
        evals_new[0] * 1e-12,
        1e-14
    )

    if np.any(evals_old_r <= tol_old):
        raise RuntimeError(
            f"Baseline rank-{rank} contains near-zero eigenvalue"
        )

    if np.any(evals_new_r <= tol_new):
        raise RuntimeError(
            f"Modified rank-{rank} contains near-zero eigenvalue"
        )

    V_old = base_evecs[:, :rank]
    V_new = evecs_new[:, :rank]

    inv_sqrt_old = 1.0 / np.sqrt(evals_old_r)
    inv_sqrt_new = 1.0 / np.sqrt(evals_new_r)

    cross = (
        inv_sqrt_old[:, None]
        * (V_old.T @ cross_gram @ V_new)
        * inv_sqrt_new[None, :]
    )

    singular_values = np.linalg.svd(
        cross,
        compute_uv=False
    )

    singular_values = np.clip(
        singular_values,
        0.0,
        1.0
    )

    angles_rad = np.arccos(singular_values)
    angles_deg = np.degrees(angles_rad)

    chordal_distance = float(
        np.sqrt(
            np.sum(1.0 - singular_values ** 2)
        )
    )

    projection_frobenius_distance = float(
        np.sqrt(2.0) * chordal_distance
    )

    eigenvalue_relative_change = float(
        np.linalg.norm(
            evals_new_r - evals_old_r
        )
        / max(
            np.linalg.norm(evals_old_r),
            1e-30
        )
    )

    return {
        "max_principal_angle_deg": float(
            np.max(angles_deg)
        ),
        "mean_principal_angle_deg": float(
            np.mean(angles_deg)
        ),
        "min_principal_angle_deg": float(
            np.min(angles_deg)
        ),
        "chordal_distance": chordal_distance,
        "projection_frobenius_distance": (
            projection_frobenius_distance
        ),
        "eigenvalue_relative_change_top_r": (
            eigenvalue_relative_change
        )
    }


# ============================================================
# 6. RECOMPUTE SAMPLE GRADIENTS AND RUN 12 LOO EXPERIMENTS
# ============================================================

result_rows = []
reconstruction_rows = []

for batch_id, sample_indices in BATCH_GROUPS.items():

    print("\n" + "=" * 76)
    print("PROCESSING BATCH", batch_id)
    print("Sample indices:", sample_indices)
    print("=" * 76)

    x, target, x_mark, x_dec = prepare_batch(
        sample_indices
    )

    outputs = model(
        x,
        x_mark,
        x_dec,
        None
    )

    outputs = train_set.denormalize(outputs)

    if not torch.isfinite(outputs).all():
        raise RuntimeError(
            "Non-finite model output"
        )

    # Per-sample losses from one shared forward graph.
    individual_losses = []

    for i in range(BATCH_SIZE):

        loss_i = F.smooth_l1_loss(
            outputs[i:i + 1],
            target[i:i + 1],
            reduction="mean"
        )

        individual_losses.append(loss_i)

    # Per-sample gradients.
    individual_gradients = []
    individual_norms = []

    for i, loss_i in enumerate(individual_losses):

        g_i = flatten_gradient(
            loss_i,
            retain_graph=True
        )

        individual_gradients.append(g_i)

        individual_norms.append(
            float(torch.linalg.vector_norm(g_i).item())
        )

    # Original batch gradient.
    batch_loss = F.smooth_l1_loss(
        outputs,
        target,
        reduction="sum"
    ) / target.numel()

    g_batch = flatten_gradient(
        batch_loss,
        retain_graph=False
    )

    g_mean = torch.stack(
        individual_gradients
    ).mean(dim=0)

    absolute_error = float(
        torch.linalg.vector_norm(
            g_batch - g_mean
        ).item()
    )

    batch_norm = float(
        torch.linalg.vector_norm(g_batch).item()
    )

    relative_error = (
        absolute_error / max(batch_norm, 1e-30)
    )

    loss_difference = abs(
        float(batch_loss.item())
        - float(
            torch.stack(individual_losses).mean().item()
        )
    )

    # Verify recomputed batch gradient against stored V2 row.
    baseline_row = np.asarray(
        G[batch_id],
        dtype=np.float32
    )

    g_batch_np = g_batch.numpy().astype(np.float64)

    baseline_row_error = float(
        np.linalg.norm(
            baseline_row.astype(np.float64) - g_batch_np
        )
        / max(
            np.linalg.norm(g_batch_np),
            1e-30
        )
    )

    print("Batch loss:", float(batch_loss.item()))

    print(
        "Mean individual loss:",
        float(torch.stack(individual_losses).mean().item())
    )

    print("Loss difference:", loss_difference)
    print("Relative reconstruction error:", relative_error)
    print("Baseline stored-row relative error:", baseline_row_error)

    if relative_error > RECONSTRUCTION_TOL:
        raise RuntimeError(
            f"Batch {batch_id}: reconstruction error "
            f"{relative_error:.8e}"
        )

    if loss_difference > 1e-4:
        raise RuntimeError(
            f"Batch {batch_id}: loss mismatch"
        )

    if baseline_row_error > BASELINE_ROW_TOL:
        raise RuntimeError(
            f"Batch {batch_id}: recomputed batch gradient "
            "does not match stored V2 row. Check checkpoint, "
            "preprocessing, and gradient collection."
        )

    reconstruction_rows.append({
        "batch_id": batch_id,
        "batch_loss": float(batch_loss.item()),
        "mean_individual_loss": float(
            torch.stack(individual_losses).mean().item()
        ),
        "loss_difference": loss_difference,
        "absolute_reconstruction_error": absolute_error,
        "relative_reconstruction_error": relative_error,
        "baseline_stored_row_relative_error": baseline_row_error,
        "validation": "PASS"
    })

    # --------------------------------------------------------
    # Leave one sample out, retaining the other three.
    # --------------------------------------------------------

    for held_position, held_sample_index in enumerate(
        sample_indices
    ):

        kept = [
            individual_gradients[j]
            for j in range(BATCH_SIZE)
            if j != held_position
        ]

        # New batch gradient: mean of the remaining 3 samples.
        h_tensor = torch.stack(kept).mean(dim=0)

        h = h_tensor.numpy().astype(
            np.float32,
            copy=False
        )

        h_norm_sq = squared_norm_chunked(h)

        # q[i] = original G[i] dot replacement vector h.
        q = dot_all_baseline_rows(h)

        # Modified Gram matrix K' = G' G'.T.
        # Only one row and column change.
        K_modified = K.copy()

        K_modified[:, batch_id] = q
        K_modified[batch_id, :] = q

        K_modified[batch_id, batch_id] = h_norm_sq

        K_modified = 0.5 * (
            K_modified + K_modified.T
        )

        # Cross Gram matrix M = G G'.T.
        # Only column batch_id changes.
        cross_gram = K.copy()

        cross_gram[:, batch_id] = q

        held_norm = individual_norms[held_position]

        mean_norm = float(
            np.mean(individual_norms)
        )

        norm_ratio = (
            held_norm / max(mean_norm, 1e-30)
        )

        print(
            f"\nLOO sample {held_sample_index} "
            f"(batch {batch_id}, position {held_position})"
        )

        print("Held sample gradient norm:", held_norm)

        print(
            "Norm ratio to batch mean sample norm:",
            norm_ratio
        )

        # Compare at each rank.
        for rank in RANKS:

            metrics = subspace_metrics(
                K_modified,
                cross_gram,
                rank
            )

            row = {
                "batch_id": batch_id,
                "held_position": held_position,
                "held_sample_index": held_sample_index,
                "rank": rank,
                "held_sample_gradient_norm": held_norm,
                "held_sample_norm_ratio_to_batch_mean": norm_ratio,
                "max_principal_angle_deg": (
                    metrics["max_principal_angle_deg"]
                ),
                "mean_principal_angle_deg": (
                    metrics["mean_principal_angle_deg"]
                ),
                "min_principal_angle_deg": (
                    metrics["min_principal_angle_deg"]
                ),
                "chordal_distance": (
                    metrics["chordal_distance"]
                ),
                "projection_frobenius_distance": (
                    metrics["projection_frobenius_distance"]
                ),
                "eigenvalue_relative_change_top_r": (
                    metrics["eigenvalue_relative_change_top_r"]
                )
            }

            result_rows.append(row)

            print(
                f"rank={rank:2d} | "
                f"max_angle="
                f"{metrics['max_principal_angle_deg']:.6f} deg | "
                f"mean_angle="
                f"{metrics['mean_principal_angle_deg']:.6f} deg | "
                f"chordal="
                f"{metrics['chordal_distance']:.6f} | "
                f"eigen_change="
                f"{metrics['eigenvalue_relative_change_top_r']:.6e}"
            )

        del h_tensor, h, K_modified, cross_gram, q

    # Release this batch before processing the next.
    del x, target, x_mark, x_dec
    del outputs, individual_losses
    del individual_gradients, g_batch, g_mean

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 7. MODEL SAFETY CHECK
# ============================================================

if model.training:
    raise RuntimeError(
        "Model unexpectedly entered training mode"
    )

if any(param.grad is not None for param in params):
    raise RuntimeError(
        "Unexpected parameter .grad accumulation"
    )

print("\nMODEL SAFETY CHECK: PASS")


# ============================================================
# 8. SAVE RESULTS
# ============================================================

if not result_rows:
    raise RuntimeError(
        "No LOO results were generated"
    )

# Create output directory only after all experiments pass.
os.makedirs(
    OUTPUT_DIR,
    exist_ok=False
)

with open(RESULT_CSV, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(result_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(result_rows)


with open(RECON_CSV, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(reconstruction_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(reconstruction_rows)


print("\n" + "=" * 76)
print("SAMPLE-LEVEL LOO SUBSPACE ANALYSIS COMPLETE")
print("=" * 76)

print("Subspace results:", RESULT_CSV)
print("Reconstruction checks:", RECON_CSV)

print(
    "Experiments:",
    len(BATCH_GROUPS) * BATCH_SIZE
)

print("Rows:", len(result_rows))
print("All reconstruction checks: PASS")
