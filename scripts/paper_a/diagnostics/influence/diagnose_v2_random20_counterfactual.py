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

MODEL_SEED = 2026
SELECTION_SEED = 20261205

N_BATCHES = 80
BATCH_SIZE = 4
N_SELECTED = 20

CHUNK_SIZE = 65536
RECONSTRUCTION_TOL = 1e-5
K_VALUES = [5, 10, 15, 20]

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
    BASE_DIR, "random20_counterfactual_sensitivity"
)

if os.path.exists(OUTPUT_DIR):
    raise RuntimeError(
        f"Output directory already exists: {OUTPUT_DIR}"
    )

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(MODEL_SEED)
np.random.seed(MODEL_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(MODEL_SEED)


# ============================================================
# 2. REPRODUCIBLE RANDOM BATCH SELECTION
# ============================================================

indices = np.load(INDEX_PATH).astype(np.int64)

if indices.shape != (320,):
    raise RuntimeError(
        f"Unexpected index shape: {indices.shape}"
    )

rng = np.random.default_rng(SELECTION_SEED)

selected_batch_ids = np.sort(
    rng.choice(
        N_BATCHES,
        size=N_SELECTED,
        replace=False
    )
)

EXPECTED_BATCH_IDS = [
    4, 12, 13, 14, 18, 19, 24, 25, 29, 30,
    43, 45, 52, 55, 58, 60, 67, 72, 73, 77
]

if selected_batch_ids.tolist() != EXPECTED_BATCH_IDS:
    raise RuntimeError(
        "Random batch selection does not match "
        "the previously validated selection"
    )

BATCH_GROUPS = {}

for batch_id in selected_batch_ids:

    start = int(batch_id) * BATCH_SIZE

    sample_indices = indices[
        start:start + BATCH_SIZE
    ].tolist()

    if len(sample_indices) != BATCH_SIZE:
        raise RuntimeError("Incomplete batch")

    BATCH_GROUPS[int(batch_id)] = sample_indices


# ============================================================
# 3. LOAD AND VERIFY ORIGINAL V2 ARTIFACTS
# ============================================================

for path in [
    GRADIENT_PATH,
    GRAM_PATH,
    EIGEN_PATH,
    CHECKPOINT_PATH
]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

G = np.memmap(
    GRADIENT_PATH,
    dtype=np.float32,
    mode="r",
    shape=(80, 13_906_278)
)

K_original = np.load(GRAM_PATH).astype(np.float64)

eigen_data = np.load(EIGEN_PATH)

lambda_original = eigen_data[
    "eigenvalues"
].astype(np.float64)

V_original = eigen_data[
    "eigenvectors"
].astype(np.float64)

N, P = G.shape

if K_original.shape != (80, 80):
    raise RuntimeError("Unexpected Gram matrix shape")

if lambda_original.shape != (80,):
    raise RuntimeError("Unexpected eigenvalue shape")

if V_original.shape != (80, 80):
    raise RuntimeError("Unexpected eigenvector shape")

if not np.isfinite(K_original).all():
    raise RuntimeError("Non-finite original Gram matrix")

if not np.isfinite(lambda_original).all():
    raise RuntimeError("Non-finite original eigenvalues")

if not np.isfinite(V_original).all():
    raise RuntimeError("Non-finite original eigenvectors")

if not np.all(np.diff(lambda_original) <= 1e-8):
    raise RuntimeError("Original eigenvalues are not descending")

if np.max(np.abs(K_original - K_original.T)) > 1e-8:
    raise RuntimeError("Original Gram matrix is not symmetric")

if lambda_original[19] <= 0:
    raise RuntimeError("Original top-20 eigenvalues must be positive")

print("=" * 76)
print("V2 RANDOM-20 COUNTERFACTUAL SUBSPACE SENSITIVITY")
print("=" * 76)
print("Device:", DEVICE)
print("PyTorch:", torch.__version__)
print("Gradient matrix:", G.shape)
print("Selected batch IDs:", selected_batch_ids.tolist())
print("Counterfactuals expected:", N_SELECTED * BATCH_SIZE)


# ============================================================
# 4. LOAD SAME DATASET AND FIXED CLEAN MODEL
# ============================================================

config = parser_args()

if config.dataset != "PEMS03":
    raise RuntimeError("Expected PEMS03")

if config.model_name != "FEDformer":
    raise RuntimeError("Expected FEDformer")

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

if checkpoint["seed"] != MODEL_SEED:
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
# 5. GRADIENT UTILITIES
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


def gradient_influence_metrics(
    individual_gradients,
    batch_gradient
):

    batch64 = batch_gradient.to(torch.float64)

    batch_norm = torch.linalg.vector_norm(batch64)

    if batch_norm.item() <= 0:
        raise RuntimeError("Zero batch gradient")

    batch_norm_sq = torch.dot(batch64, batch64)

    rows = []

    for i, g in enumerate(individual_gradients):

        g64 = g.to(torch.float64)

        # Signed contribution to the batch-gradient direction.
        contribution = (
            torch.dot(g64, batch64)
            / (BATCH_SIZE * batch_norm_sq)
        ).item()

        # Counterfactual gradient after removing sample i.
        g_minus = (
            BATCH_SIZE * batch64 - g64
        ) / (BATCH_SIZE - 1)

        relative_change = (
            torch.linalg.vector_norm(g_minus - batch64)
            / batch_norm
        ).item()

        denominator = (
            torch.linalg.vector_norm(g_minus)
            * batch_norm
        )

        cosine = (
            torch.dot(g_minus, batch64)
            / denominator.clamp_min(1e-30)
        ).clamp(-1.0, 1.0).item()

        rows.append({
            "position": i,
            "gradient_norm": torch.linalg.vector_norm(g64).item(),
            "signed_contribution": contribution,
            "loso_relative_change": relative_change,
            "loso_cosine": cosine
        })

    return rows


# ============================================================
# 6. COMPUTE G @ h WITHOUT COPYING FULL G
# ============================================================


def compute_cross_vectors(H):
    """
    Compute G @ H for all four counterfactual gradients
    in one pass over the read-only gradient matrix G.

    H: (P, BATCH_SIZE), float32
    Returns:
        cross_vectors: (N, BATCH_SIZE), float64
        h_norm_sq: (BATCH_SIZE,), float64
    """

    if H.shape != (P, BATCH_SIZE):
        raise RuntimeError(
            f"Unexpected H shape: {H.shape}"
        )

    cross_vectors = np.zeros(
        (N, BATCH_SIZE),
        dtype=np.float64
    )

    h_norm_sq = np.zeros(
        BATCH_SIZE,
        dtype=np.float64
    )

    for start in range(0, P, CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, P)

        # Read this block of G only once.
        block = np.asarray(
            G[:, start:end],
            dtype=np.float32
        )

        # Four replacement-gradient chunks.
        H_chunk = H[start:end, :]

        block64 = block.astype(np.float64)
        H_chunk64 = H_chunk.astype(np.float64)

        # Compute all four cross-vectors together.
        cross_vectors += block64 @ H_chunk64

        # Compute four replacement-gradient squared norms.
        h_norm_sq += np.sum(
            H_chunk64 * H_chunk64,
            axis=0
        )

        del block, H_chunk, block64, H_chunk64

    if not np.isfinite(cross_vectors).all():
        raise RuntimeError(
            "Non-finite cross-Gram vectors"
        )

    if (
        not np.isfinite(h_norm_sq).all()
        or np.any(h_norm_sq <= 0)
    ):
        raise RuntimeError(
            "Invalid replacement gradient norms"
        )

    return cross_vectors, h_norm_sq



# ============================================================
# 7. COUNTERFACTUAL GRAM AND SUBSPACE ANALYSIS
# ============================================================

def analyze_counterfactual(
    batch_id,
    position,
    sample_index,
    c,
    h_norm_sq,
    reconstruction_error
):

    row_id = batch_id



    # G_variant: replace row row_id with h.
    K_variant = K_original.copy()

    K_variant[:, row_id] = c
    K_variant[row_id, :] = c
    K_variant[row_id, row_id] = h_norm_sq

    K_variant = 0.5 * (
        K_variant + K_variant.T
    )

    if not np.isfinite(K_variant).all():
        raise RuntimeError("Non-finite counterfactual Gram")

    # Counterfactual eigensystem.
    lambda_variant, V_variant = np.linalg.eigh(
        K_variant
    )

    order = np.argsort(lambda_variant)[::-1]

    lambda_variant = lambda_variant[order]
    V_variant = V_variant[:, order]

    if lambda_variant.min() < -1e-6:
        raise RuntimeError(
            "Materially negative counterfactual eigenvalue"
        )

    lambda_variant = np.maximum(
        lambda_variant, 0.0
    )

    if lambda_variant[19] <= 0:
        raise RuntimeError(
            "Counterfactual top-20 eigenvalues must be positive"
        )

    # Cross Gram: G @ G_variant.T.
    # Only column row_id changes.
    C = K_original.copy()
    C[:, row_id] = c

    summary_rows = []
    rank_rows = []

    for k in K_VALUES:

        V0 = V_original[:, :k]
        V1 = V_variant[:, :k]

        middle = V0.T @ C @ V1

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

        energy_original = lambda_original[:k].sum()
        energy_variant = lambda_variant[:k].sum()

        summary_rows.append({
            "batch_id": batch_id,
            "removed_position": position,
            "removed_sample_index": sample_index,
            "k": k,
            "mean_principal_angle_deg": float(angles.mean()),
            "max_principal_angle_deg": float(angles.max()),
            "min_principal_angle_deg": float(angles.min()),
            "original_topk_energy": float(energy_original),
            "counterfactual_topk_energy": float(energy_variant),
            "topk_energy_relative_change": float(
                (energy_variant - energy_original)
                / max(energy_original, 1e-30)
            ),
            "gradient_reconstruction_error": reconstruction_error
        })

        if k == 20:
            for rank, angle in enumerate(angles, start=1):
                rank_rows.append({
                    "batch_id": batch_id,
                    "removed_position": position,
                    "removed_sample_index": sample_index,
                    "rank": rank,
                    "principal_angle_deg": float(angle)
                })

    # Save compact artifacts for independent re-analysis.
    stem = (
        f"batch_{batch_id:02d}_"
        f"position_{position}_"
        f"sample_{sample_index}"
    )

    np.save(
        os.path.join(OUTPUT_DIR, stem + "_gram.npy"),
        K_variant
    )

    np.savez(
        os.path.join(OUTPUT_DIR, stem + "_eigensystem.npz"),
        eigenvalues=lambda_variant,
        eigenvectors=V_variant
    )

    del c, C, K_variant, lambda_variant, V_variant
    gc.collect()

    return summary_rows, rank_rows


# ============================================================
# 8. RUN ALL 20 BATCHES AND 80 COUNTERFACTUALS
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=False)

sample_rows = []
subspace_rows = []
rankwise_rows = []
batch_rows = []

for batch_number, (batch_id, sample_indices) in enumerate(
    BATCH_GROUPS.items(),
    start=1
):

    print("\n" + "=" * 76)
    print(
        f"BATCH {batch_number}/{N_SELECTED} "
        f"| ID={batch_id}"
    )
    print("Sample indices:", sample_indices)
    print("=" * 76)

    x, target, x_mark, x_dec = prepare_batch(
        sample_indices
    )

    # One shared forward graph for all four samples.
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
            f"Position {i} | sample {sample_indices[i]} | "
            f"loss={loss_i.item():.8f} | "
            f"gradient norm="
            f"{torch.linalg.vector_norm(g_i).item():.8f}"
        )

    # Batch gradient from the same shared graph.
    batch_loss = F.smooth_l1_loss(
        outputs,
        target,
        reduction="sum"
    ) / target.numel()

    batch_gradient = get_flat_gradient(
        batch_loss,
        retain_graph=False
    )

    # Reconstruction validation in float64.
    gradients64 = [
        g.to(torch.float64)
        for g in individual_gradients
    ]

    batch64 = batch_gradient.to(torch.float64)

    reconstructed64 = torch.stack(
        gradients64
    ).mean(dim=0)

    reconstruction_error = (
        torch.linalg.vector_norm(
            batch64 - reconstructed64
        )
        / torch.linalg.vector_norm(batch64).clamp_min(1e-30)
    ).item()

    print(
        "Gradient reconstruction relative error:",
        f"{reconstruction_error:.10e}"
    )

    if reconstruction_error > RECONSTRUCTION_TOL:
        raise RuntimeError(
            f"Batch {batch_id}: gradient reconstruction failed"
        )

    print("Gradient reconstruction: PASS")

    # Influence metrics for all four samples.
    influence = gradient_influence_metrics(
        individual_gradients,
        batch_gradient
    )

    for item in influence:

        position = item["position"]

        sample_rows.append({
            "batch_id": batch_id,
            "position": position,
            "sample_index": sample_indices[position],
            "gradient_norm": item["gradient_norm"],
            "signed_contribution": item["signed_contribution"],
            "loso_relative_change": item["loso_relative_change"],
            "loso_cosine": item["loso_cosine"],
            "gradient_reconstruction_error": reconstruction_error
        })

    # All four leave-one-sample-out counterfactuals.
    batch_max_influence = max(
        item["loso_relative_change"]
        for item in influence
    )

    batch_min_cosine = min(
        item["loso_cosine"]
        for item in influence
    )

    batch_rows.append({
        "batch_id": batch_id,
        "sample_indices": ";".join(map(str, sample_indices)),
        "mean_loso_relative_change": float(np.mean([
            item["loso_relative_change"]
            for item in influence
        ])),
        "max_loso_relative_change": batch_max_influence,
        "min_loso_cosine": batch_min_cosine,
        "gradient_reconstruction_error": reconstruction_error
    })

    # Release graph-related tensors before subspace calculations.
    del x, target, x_mark, x_dec
    del outputs, individual_losses, batch_loss
    del batch_gradient, batch64, reconstructed64, gradients64

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Each sample is removed once.

    # --------------------------------------------------------
    # Build all four counterfactual gradients first.
    # --------------------------------------------------------

    H = np.empty(
        (P, BATCH_SIZE),
        dtype=np.float32
    )

    for position in range(BATCH_SIZE):

        remaining = [
            individual_gradients[j]
            for j in range(BATCH_SIZE)
            if j != position
        ]

        # Average in float64, then store as float32.
        h64 = torch.stack([
            g.to(torch.float64)
            for g in remaining
        ]).mean(dim=0)

        H[:, position] = (
            h64.to(torch.float32).numpy()
        )

        del h64, remaining

    # --------------------------------------------------------
    # One pass over G for all four counterfactuals.
    # --------------------------------------------------------

    cross_vectors, h_norm_sq = compute_cross_vectors(H)

    print(
        "Computed all four cross-vectors in one G pass."
    )

    # --------------------------------------------------------
    # Analyze each counterfactual using precomputed values.
    # --------------------------------------------------------

    for position, sample_index in enumerate(sample_indices):

        rows, ranks = analyze_counterfactual(
            batch_id=batch_id,
            position=position,
            sample_index=sample_index,
            c=cross_vectors[:, position],
            h_norm_sq=h_norm_sq[position],
            reconstruction_error=reconstruction_error
        )

        subspace_rows.extend(rows)
        rankwise_rows.extend(ranks)

        print(
            f"Counterfactual complete: "
            f"batch={batch_id}, "
            f"position={position}, "
            f"sample={sample_index}"
        )

    del H, cross_vectors, h_norm_sq
    gc.collect()


    del individual_gradients, influence
    gc.collect()


# ============================================================
# 9. SAVE RESULTS
# ============================================================

def save_csv(filename, rows):

    if not rows:
        raise RuntimeError(f"No rows to save: {filename}")

    path = os.path.join(OUTPUT_DIR, filename)

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


save_csv("sample_influence.csv", sample_rows)
save_csv("batch_influence_summary.csv", batch_rows)
save_csv("counterfactual_subspace_summary.csv", subspace_rows)
save_csv("rankwise_principal_angles_top20.csv", rankwise_rows)


# Save exact selection for reproducibility.
selection_rows = []

for batch_id, sample_indices in BATCH_GROUPS.items():
    for position, sample_index in enumerate(sample_indices):
        selection_rows.append({
            "selection_seed": SELECTION_SEED,
            "batch_id": batch_id,
            "position": position,
            "sample_index": sample_index
        })

save_csv("selected_batches_and_samples.csv", selection_rows)


# Save metadata.
metadata_path = os.path.join(
    OUTPUT_DIR,
    "run_metadata.txt"
)

with open(metadata_path, "w") as f:

    f.write("V2 random-20 counterfactual sample sensitivity\n")
    f.write(f"Model seed: {MODEL_SEED}\n")
    f.write(f"Selection seed: {SELECTION_SEED}\n")
    f.write(f"Device: {DEVICE}\n")
    f.write(f"PyTorch: {torch.__version__}\n")
    f.write(f"Gradient matrix shape: {G.shape}\n")
    f.write(f"Checkpoint: {CHECKPOINT_PATH}\n")
    f.write("Checkpoint epoch: 65\n")
    f.write("Model mode: eval\n")
    f.write("Gradient computation: one shared forward graph per batch\n")
    f.write("Counterfactual: mean gradient of remaining three samples\n")
    f.write("Counterfactual count: 80\n")
    f.write(f"K values: {K_VALUES}\n")
    f.write("Original V2 artifacts: read-only\n")
    f.write("Batch IDs: " + str(selected_batch_ids.tolist()) + "\n")

print("\n" + "=" * 76)
print("RANDOM-20 COUNTERFACTUAL ANALYSIS COMPLETE")
print("=" * 76)
print("Counterfactuals:", len(subspace_rows) // len(K_VALUES))
print("Subspace rows:", len(subspace_rows))
print("Rank-wise rows:", len(rankwise_rows))
print("Output directory:", OUTPUT_DIR)
print("Original V2 artifacts were read-only.")
