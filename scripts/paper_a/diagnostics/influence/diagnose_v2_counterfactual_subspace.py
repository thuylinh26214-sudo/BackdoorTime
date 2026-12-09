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
CHUNK_SIZE = 65536
RECONSTRUCTION_TOL = 1e-5

BASE_DIR = "experiments/clean_gradient_subspace_v2"

CHECKPOINT_PATH = (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

INDEX_PATH = os.path.join(
    BASE_DIR, "sample_indices.npy"
)

GRADIENT_PATH = os.path.join(
    BASE_DIR, "clean_gradients_float32.dat"
)

GRAM_PATH = os.path.join(
    BASE_DIR, "clean_gradient_gram.npy"
)

EIGEN_PATH = os.path.join(
    BASE_DIR, "clean_gradient_eigensystem.npz"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "counterfactual_sample_sensitivity"
)

# Batch IDs are zero-based.
# Remove the most influential sample identified by LOSO.
BATCH_GROUPS = {
    45: {
        "indices": [11469, 7245, 14250, 14485],
        "remove_index": 14485,
    },
    64: {
        "indices": [15035, 13747, 13559, 12547],
        "remove_index": 13559,
    },
    68: {
        "indices": [2255, 10579, 2310, 6643],
        "remove_index": 6643,
    },
}

K_VALUES = [5, 10, 15, 20]

if os.path.exists(OUTPUT_DIR):
    raise RuntimeError(
        f"Output directory already exists: {OUTPUT_DIR}"
    )

os.makedirs(OUTPUT_DIR, exist_ok=False)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 76)
print("V2 COUNTERFACTUAL SAMPLE SUBSPACE SENSITIVITY")
print("=" * 76)
print("Device:", DEVICE)
print("PyTorch:", torch.__version__)


# ============================================================
# 2. LOAD AND VERIFY ORIGINAL ARTIFACTS
# ============================================================

if not os.path.isfile(GRADIENT_PATH):
    raise FileNotFoundError(GRADIENT_PATH)

if not os.path.isfile(GRAM_PATH):
    raise FileNotFoundError(GRAM_PATH)

if not os.path.isfile(EIGEN_PATH):
    raise FileNotFoundError(EIGEN_PATH)

indices = np.load(INDEX_PATH).astype(np.int64)

if indices.shape != (320,):
    raise RuntimeError(
        f"Unexpected index shape: {indices.shape}"
    )

G = np.memmap(
    GRADIENT_PATH,
    dtype=np.float32,
    mode="r",
    shape=(80, 13_906_278)
)

K_original = np.load(GRAM_PATH)

if K_original.shape != (80, 80):
    raise RuntimeError(
        f"Unexpected Gram shape: {K_original.shape}"
    )

eigen_data = np.load(EIGEN_PATH)

lambda_original = eigen_data["eigenvalues"].astype(
    np.float64
)

V_original = eigen_data["eigenvectors"].astype(
    np.float64
)

if V_original.shape != (80, 80):
    raise RuntimeError(
        f"Unexpected eigenvector shape: {V_original.shape}"
    )

if not np.isfinite(K_original).all():
    raise RuntimeError("Non-finite original Gram matrix")

if not np.isfinite(lambda_original).all():
    raise RuntimeError("Non-finite original eigenvalues")

if not np.isfinite(V_original).all():
    raise RuntimeError("Non-finite original eigenvectors")

N, P = G.shape

print("Gradient matrix shape:", G.shape)
print("Gradient dtype:", G.dtype)
print("Gram shape:", K_original.shape)
print("Original top eigenvalues:", lambda_original[:5])


# Verify selected batch indices.
for batch_id, info in BATCH_GROUPS.items():

    expected = info["indices"]

    start = batch_id * BATCH_SIZE
    actual = indices[start:start + BATCH_SIZE].tolist()

    if actual != expected:
        raise RuntimeError(
            f"Batch {batch_id} mismatch: "
            f"{actual} != {expected}"
        )

    if info["remove_index"] not in actual:
        raise RuntimeError(
            f"Removal index not in batch {batch_id}"
        )

    print(
        f"Batch {batch_id} index verification: PASS"
    )


# ============================================================
# 3. LOAD THE SAME DATASET AND FIXED CLEAN MODEL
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
        raise RuntimeError("Clean target mismatch")

    x_mark = torch.zeros(
        x.shape[0],
        x.shape[1],
        4,
        device=DEVICE
    )

    x_dec = torch.zeros_like(clean_y)

    return x, clean_y, x_mark, x_dec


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

params = [
    p for p in model.parameters()
    if p.requires_grad
]

if sum(p.numel() for p in params) != P:
    raise RuntimeError("Parameter count mismatch")

if any(p.grad is not None for p in params):
    raise RuntimeError("Unexpected existing parameter gradients")

print("Checkpoint epoch:", checkpoint["epoch"])
print("Model eval:", not model.training)
print("Trainable parameters:", f"{P:,}")


# ============================================================
# 4. PER-SAMPLE GRADIENTS FROM ONE SHARED FORWARD GRAPH
# ============================================================

def get_flat_gradient(loss, retain_graph):

    gradients = torch.autograd.grad(
        loss,
        params,
        retain_graph=retain_graph,
        create_graph=False,
        allow_unused=True
    )

    parts = []

    for param, grad in zip(params, gradients):

        if grad is None:
            part = torch.zeros(
                param.numel(),
                dtype=param.dtype,
                device="cpu"
            )
        else:
            part = grad.detach().reshape(-1).cpu()

        parts.append(part)

    flat = torch.cat(parts)

    del gradients, parts

    if not torch.isfinite(flat).all():
        raise RuntimeError("Non-finite gradient")

    return flat


def collect_counterfactual_gradient(batch_id, info):

    sample_indices = info["indices"]
    remove_index = info["remove_index"]

    print("\n" + "=" * 76)
    print("RECOMPUTING BATCH", batch_id)
    print("Indices:", sample_indices)
    print("Removing:", remove_index)
    print("=" * 76)

    x, target, x_mark, x_dec = prepare_batch(
        sample_indices
    )

    # One shared forward pass, same as the validated LOSO script.
    outputs = model(x, x_mark, x_dec, None)
    outputs = train_set.denormalize(outputs)

    if not torch.isfinite(outputs).all():
        raise RuntimeError("Non-finite model outputs")

    individual_losses = []

    for i in range(BATCH_SIZE):

        loss_i = F.smooth_l1_loss(
            outputs[i:i + 1],
            target[i:i + 1],
            reduction="mean"
        )

        individual_losses.append(loss_i)

    individual_gradients = []

    for i, loss_i in enumerate(individual_losses):

        g_i = get_flat_gradient(
            loss_i,
            retain_graph=True
        )

        individual_gradients.append(g_i)

        print(
            f"Sample {sample_indices[i]} | "
            f"gradient norm="
            f"{torch.linalg.vector_norm(g_i).item():.8f}"
        )

    batch_loss = F.smooth_l1_loss(
        outputs,
        target,
        reduction="sum"
    ) / target.numel()

    g_batch = get_flat_gradient(
        batch_loss,
        retain_graph=False
    )

    # Validate that mean individual gradients reconstruct
    # the original batch gradient.
    reconstructed = torch.stack(
        individual_gradients
    ).mean(dim=0)

    g_batch64 = g_batch.to(torch.float64)
    reconstructed64 = reconstructed.to(torch.float64)

    reconstruction_error = (
        torch.linalg.vector_norm(
            g_batch64 - reconstructed64
        )
        / torch.linalg.vector_norm(g_batch64).clamp_min(1e-30)
    ).item()

    print("Reconstruction relative error:", reconstruction_error)

    if reconstruction_error > RECONSTRUCTION_TOL:
        raise RuntimeError(
            f"Batch {batch_id}: gradient reconstruction failed"
        )

    # The counterfactual gradient is the mean of the remaining
    # three individual gradients.
    remove_position = sample_indices.index(remove_index)

    remaining = [
        individual_gradients[i]
        for i in range(BATCH_SIZE)
        if i != remove_position
    ]

    h64 = torch.stack(
        [g.to(torch.float64) for g in remaining]
    ).mean(dim=0)

    # Original G is float32. Store replacement in the same precision.
    h = h64.to(torch.float32).numpy().copy()

    if h.shape != (P,):
        raise RuntimeError("Unexpected replacement gradient shape")

    if not np.isfinite(h).all():
        raise RuntimeError("Non-finite replacement gradient")

    print(
        "Counterfactual gradient norm:",
        float(np.linalg.norm(h.astype(np.float64)))
    )

    del x, target, x_mark, x_dec
    del outputs, individual_losses
    del individual_gradients, remaining
    del g_batch, reconstructed, h64

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return h, reconstruction_error


# ============================================================
# 5. COMPUTE G @ h WITHOUT COPYING THE FULL GRADIENT MATRIX
# ============================================================

def compute_cross_vector(h):

    result = np.zeros(N, dtype=np.float64)
    h_norm_sq = 0.0

    h64 = h.astype(np.float64)

    for start in range(0, P, CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, P)

        block = np.asarray(
            G[:, start:end],
            dtype=np.float32
        )

        block64 = block.astype(np.float64)
        h_chunk64 = h64[start:end]

        result += block64 @ h_chunk64

        h_norm_sq += np.dot(
            h_chunk64,
            h_chunk64
        )

        if start == 0 or end == P:
            print(
                f"Cross-Gram computation: "
                f"columns {start}:{end}"
            )

        del block, block64, h_chunk64

    if not np.isfinite(result).all():
        raise RuntimeError("Non-finite cross-Gram vector")

    if not np.isfinite(h_norm_sq) or h_norm_sq <= 0:
        raise RuntimeError("Invalid replacement gradient norm")

    return result, h_norm_sq


# ============================================================
# 6. UPDATE GRAM MATRIX AND COMPUTE PARAMETER-SPACE ANGLES
# ============================================================

def analyze_variant(batch_id, info, h, reconstruction_error):

    row_id = batch_id

    print("\nUpdating Gram matrix for batch", batch_id)

    c, h_norm_sq = compute_cross_vector(h)

    # K_variant = G_variant @ G_variant.T.
    # Only row_id was replaced.
    K_variant = K_original.copy()

    K_variant[:, row_id] = c
    K_variant[row_id, :] = c
    K_variant[row_id, row_id] = h_norm_sq

    K_variant = 0.5 * (
        K_variant + K_variant.T
    )

    if not np.isfinite(K_variant).all():
        raise RuntimeError("Non-finite counterfactual Gram matrix")

    symmetry_error = np.max(
        np.abs(K_variant - K_variant.T)
    )

    if symmetry_error > 1e-8:
        raise RuntimeError("Counterfactual Gram not symmetric")

    # Eigensystem of counterfactual Gram.
    lambda_variant, V_variant = np.linalg.eigh(
        K_variant
    )

    order = np.argsort(lambda_variant)[::-1]

    lambda_variant = lambda_variant[order]
    V_variant = V_variant[:, order]

    if lambda_variant.min() < -1e-6:
        raise RuntimeError(
            "Counterfactual Gram has materially negative eigenvalues"
        )

    lambda_variant = np.maximum(
        lambda_variant, 0.0
    )

    # Cross matrix:
    # C = G @ G_variant.T.
    # All columns except row_id are unchanged.
    C = K_original.copy()
    C[:, row_id] = c

    rows = []

    for k in K_VALUES:

        if lambda_original[k - 1] <= 0:
            raise RuntimeError("Original eigenvalue too small")

        if lambda_variant[k - 1] <= 0:
            raise RuntimeError("Counterfactual eigenvalue too small")

        V0 = V_original[:, :k]
        V1 = V_variant[:, :k]

        # U0 = G.T @ V0 @ diag(lambda0^-1/2)
        # U1 = G_variant.T @ V1 @ diag(lambda1^-1/2)
        #
        # Therefore:
        # U0.T @ U1 =
        # diag(lambda0^-1/2) @ V0.T @ C @ V1
        # @ diag(lambda1^-1/2)

        middle = V0.T @ C @ V1

        inv_sqrt_0 = 1.0 / np.sqrt(
            lambda_original[:k]
        )

        inv_sqrt_1 = 1.0 / np.sqrt(
            lambda_variant[:k]
        )

        cross_subspace = (
            inv_sqrt_0[:, None]
            * middle
            * inv_sqrt_1[None, :]
        )

        singular_values = np.linalg.svd(
            cross_subspace,
            compute_uv=False
        )

        singular_values = np.clip(
            singular_values, 0.0, 1.0
        )

        angles = np.degrees(
            np.arccos(singular_values)
        )

        row = {
            "batch_id": batch_id,
            "removed_sample_index": info["remove_index"],
            "k": k,
            "mean_principal_angle_deg": float(np.mean(angles)),
            "max_principal_angle_deg": float(np.max(angles)),
            "min_principal_angle_deg": float(np.min(angles)),
            "original_topk_energy": float(
                lambda_original[:k].sum()
            ),
            "counterfactual_topk_energy": float(
                lambda_variant[:k].sum()
            ),
            "topk_energy_relative_change": float(
                (
                    lambda_variant[:k].sum()
                    - lambda_original[:k].sum()
                )
                / max(lambda_original[:k].sum(), 1e-30)
            ),
            "gradient_reconstruction_error": reconstruction_error,
            "gram_symmetry_error": symmetry_error,
        }

        rows.append(row)

        print(
            f"k={k:2d} | "
            f"mean angle={np.mean(angles):.6f} deg | "
            f"max angle={np.max(angles):.6f} deg | "
            f"energy relative change="
            f"{row['topk_energy_relative_change']:.8e}"
        )

    # Save the complete rank-wise angles for this variant.
    rank_path = os.path.join(
        OUTPUT_DIR,
        f"batch_{batch_id}_rank_angles.csv"
    )

    # Calculate all rank-wise angles up to 20.
    k = 20

    middle = (
        V_original[:, :k].T
        @ C
        @ V_variant[:, :k]
    )

    cross_subspace = (
        middle
        / np.sqrt(lambda_original[:k])[:, None]
        / np.sqrt(lambda_variant[:k])[None, :]
    )

    singular_values = np.linalg.svd(
        cross_subspace,
        compute_uv=False
    )

    angles = np.degrees(
        np.arccos(
            np.clip(singular_values, 0.0, 1.0)
        )
    )

    with open(rank_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=["rank", "principal_angle_deg"]
        )

        writer.writeheader()

        for rank, angle in enumerate(angles, start=1):
            writer.writerow({
                "rank": rank,
                "principal_angle_deg": float(angle)
            })

    # Save the small counterfactual eigensystem and Gram matrix.
    np.savez(
        os.path.join(
            OUTPUT_DIR,
            f"batch_{batch_id}_counterfactual_eigensystem.npz"
        ),
        eigenvalues=lambda_variant,
        eigenvectors=V_variant
    )

    np.save(
        os.path.join(
            OUTPUT_DIR,
            f"batch_{batch_id}_counterfactual_gram.npy"
        ),
        K_variant
    )

    del c, C, middle, cross_subspace
    del K_variant, lambda_variant, V_variant
    del singular_values, angles

    gc.collect()

    return rows


# ============================================================
# 7. RUN THREE INDEPENDENT COUNTERFACTUALS
# ============================================================

all_rows = []

for batch_id, info in BATCH_GROUPS.items():

    h, reconstruction_error = collect_counterfactual_gradient(
        batch_id,
        info
    )

    rows = analyze_variant(
        batch_id,
        info,
        h,
        reconstruction_error
    )

    all_rows.extend(rows)

    del h
    gc.collect()


# ============================================================
# 8. SAVE SUMMARY
# ============================================================

summary_path = os.path.join(
    OUTPUT_DIR,
    "counterfactual_subspace_sensitivity.csv"
)

fieldnames = list(all_rows[0].keys())

with open(summary_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(all_rows)


# Save metadata.
metadata_path = os.path.join(
    OUTPUT_DIR,
    "run_metadata.txt"
)

with open(metadata_path, "w") as f:

    f.write("V2 counterfactual sample subspace sensitivity\n")
    f.write(f"Device: {DEVICE}\n")
    f.write(f"PyTorch: {torch.__version__}\n")
    f.write(f"Gradient matrix shape: {G.shape}\n")
    f.write(f"Checkpoint: {CHECKPOINT_PATH}\n")
    f.write("Checkpoint epoch: 65\n")
    f.write("Model mode: eval\n")
    f.write("Gradient computation: shared forward graph\n")
    f.write("Counterfactual: average of remaining three samples\n")
    f.write("Batch IDs: zero-based\n")
    f.write("Original artifacts: read-only\n")

    for batch_id, info in BATCH_GROUPS.items():
        f.write(
            f"Batch {batch_id}: "
            f"indices={info['indices']}, "
            f"removed={info['remove_index']}\n"
        )

print("\n" + "=" * 76)
print("COUNTERFACTUAL SUBSPACE ANALYSIS COMPLETE")
print("=" * 76)
print("Summary:", summary_path)
print("Output directory:", OUTPUT_DIR)
print("Original V2 artifacts were opened read-only.")

if any(p.grad is not None for p in params):
    raise RuntimeError("Model parameter gradients unexpectedly populated")

print("Model gradient safety check: PASS")
