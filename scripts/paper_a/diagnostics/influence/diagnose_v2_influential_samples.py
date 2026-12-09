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

CHECKPOINT_PATH = (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

INDEX_PATH = (
    "experiments/clean_gradient_subspace_v2/"
    "sample_indices.npy"
)

BASE_DIR = (
    "experiments/clean_gradient_subspace_v2/"
    "influential_sample_diagnostic"
)

BATCH_GROUPS = {
    64: [15035, 13747, 13559, 12547],
    68: [2255, 10579, 2310, 6643],
    45: [11469, 7245, 14250, 14485],
}

os.makedirs(BASE_DIR, exist_ok=True)

SAMPLE_CSV = os.path.join(BASE_DIR, "sample_gradient_metrics.csv")
BATCH_CSV = os.path.join(BASE_DIR, "batch_gradient_metrics.csv")

for path in [SAMPLE_CSV, BATCH_CSV]:
    if os.path.exists(path):
        raise RuntimeError(f"Output already exists: {path}")

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.cuda.manual_seed_all(SEED)

print("=" * 70)
print("V2 INFLUENTIAL SAMPLE DIAGNOSTIC")
print("=" * 70)
print("Device:", DEVICE)
print("PyTorch:", torch.__version__)


# ============================================================
# 2. LOAD DATASET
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

indices = np.load(INDEX_PATH).astype(np.int64)

if indices.shape != (320,):
    raise RuntimeError(f"Unexpected indices shape: {indices.shape}")

# Verify that the requested indices match their original V2 batches.
for batch_id, expected in BATCH_GROUPS.items():
    start = batch_id * BATCH_SIZE
    actual = indices[start:start + BATCH_SIZE].tolist()

    if actual != expected:
        raise RuntimeError(
            f"Batch {batch_id} mismatch.\n"
            f"Expected: {expected}\n"
            f"Actual:   {actual}"
        )

    print(f"Batch {batch_id}: index verification PASS")


# ============================================================
# 3. LOAD FIXED CLEAN MODEL
# ============================================================

model = FEDformer(config.Model).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])

if checkpoint["seed"] != SEED or checkpoint["epoch"] != 65:
    raise RuntimeError("Unexpected checkpoint")

model.eval()

named_params = [
    (name, param)
    for name, param in model.named_parameters()
    if param.requires_grad
]

params = [param for _, param in named_params]

P = sum(param.numel() for param in params)

if P != 13_906_278:
    raise RuntimeError(f"Unexpected parameter count: {P}")

parameter_snapshot = [
    param.detach().cpu().clone()
    for param in params
]

if any(param.grad is not None for param in params):
    raise RuntimeError("Unexpected pre-existing parameter gradients")

print("Checkpoint:", CHECKPOINT_PATH)
print("Checkpoint epoch:", checkpoint["epoch"])
print("Trainable parameters:", f"{P:,}")
print("Model mode: eval")


# ============================================================
# 4. PREPARE INPUT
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
        raise RuntimeError("Clean-label target mismatch")

    x_mark = torch.zeros(
        x.shape[0],
        x.shape[1],
        4,
        device=DEVICE
    )

    x_dec = torch.zeros_like(clean_y)

    return x, clean_y, x_mark, x_dec


# ============================================================
# 5. COMPUTE GRADIENT
# ============================================================

def compute_gradient(sample_indices):
    x, target, x_mark, x_dec = prepare_batch(sample_indices)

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
            part = torch.zeros_like(param, device="cpu")
        else:
            part = grad.detach().cpu()

        flat_parts.append(part.reshape(-1))

    flat = torch.cat(flat_parts)

    if not torch.isfinite(flat).all():
        raise RuntimeError("Non-finite gradient")

    loss_value = loss.item()
    norm_value = flat.norm().item()

    del x, target, x_mark, x_dec
    del outputs, loss, gradients, flat_parts

    return loss_value, norm_value, flat


# ============================================================
# 6. ANALYZE THREE BATCHES
# ============================================================

sample_rows = []
batch_rows = []

for batch_id, sample_indices in BATCH_GROUPS.items():

    print("\n" + "=" * 70)
    print("ANALYZING BATCH", batch_id)
    print("=" * 70)

    # Original batch gradient
    batch_loss, batch_norm, batch_grad = compute_gradient(
        sample_indices
    )

    print("Original batch loss:", batch_loss)
    print("Original batch gradient norm:", batch_norm)

    individual_gradients = []
    individual_norms = []
    individual_losses = []

    # Individual sample gradients
    for position, sample_idx in enumerate(sample_indices):

        print(
            f"\nSample {position + 1}/4 "
            f"| dataset index={sample_idx}"
        )

        loss_value, norm_value, grad = compute_gradient(
            [sample_idx]
        )

        individual_losses.append(loss_value)
        individual_norms.append(norm_value)
        individual_gradients.append(grad)

        print("  Loss:", loss_value)
        print("  Gradient norm:", norm_value)

    # --------------------------------------------------------
    # Reconstruct batch gradient from individual gradients
    # --------------------------------------------------------

    reconstructed = torch.zeros_like(batch_grad)

    for grad in individual_gradients:
        reconstructed += grad / BATCH_SIZE

    reconstruction_error = (
        (reconstructed - batch_grad).norm().item()
        / max(batch_norm, 1e-12)
    )

    print("\nRelative reconstruction error:", reconstruction_error)

    # --------------------------------------------------------
    # Cosine similarity and signed contribution
    # --------------------------------------------------------

    batch_norm_sq = torch.dot(batch_grad, batch_grad).item()

    sample_cosines = []
    contribution_scores = []

    for position, (sample_idx, grad) in enumerate(
        zip(sample_indices, individual_gradients)
    ):

        cosine = (
            torch.dot(grad, batch_grad).item()
            / max(individual_norms[position] * batch_norm, 1e-12)
        )

        # The four scores should sum approximately to 1
        # when batch gradient reconstruction is exact.
        contribution = (
            torch.dot(grad, batch_grad).item()
            / max(BATCH_SIZE * batch_norm_sq, 1e-12)
        )

        sample_cosines.append(cosine)
        contribution_scores.append(contribution)

        sample_rows.append({
            "batch_id": batch_id,
            "position": position,
            "dataset_index": sample_idx,
            "loss": individual_losses[position],
            "gradient_norm": individual_norms[position],
            "norm_ratio_to_batch": (
                individual_norms[position] / max(batch_norm, 1e-12)
            ),
            "cosine_with_batch_gradient": cosine,
            "signed_batch_contribution": contribution,
        })

        print(
            f"\nSample {sample_idx}: "
            f"cosine={cosine:.6f}, "
            f"contribution={contribution:.6f}"
        )

    # --------------------------------------------------------
    # Pairwise sample cosine similarities
    # --------------------------------------------------------

    pairwise_cosines = []

    for i in range(BATCH_SIZE):
        for j in range(i + 1, BATCH_SIZE):

            dot = torch.dot(
                individual_gradients[i],
                individual_gradients[j]
            ).item()

            cosine = dot / max(
                individual_norms[i] * individual_norms[j],
                1e-12
            )

            pairwise_cosines.append(cosine)

    mean_pairwise_cosine = float(np.mean(pairwise_cosines))

    batch_rows.append({
        "batch_id": batch_id,
        "batch_loss": batch_loss,
        "batch_gradient_norm": batch_norm,
        "mean_individual_gradient_norm": float(
            np.mean(individual_norms)
        ),
        "max_individual_gradient_norm": float(
            np.max(individual_norms)
        ),
        "min_individual_gradient_norm": float(
            np.min(individual_norms)
        ),
        "mean_cosine_with_batch": float(
            np.mean(sample_cosines)
        ),
        "min_cosine_with_batch": float(
            np.min(sample_cosines)
        ),
        "mean_pairwise_cosine": mean_pairwise_cosine,
        "contribution_sum": float(np.sum(contribution_scores)),
        "relative_reconstruction_error": reconstruction_error,
    })

    print("\nBatch summary:")
    print("Mean pairwise cosine:", mean_pairwise_cosine)
    print("Contribution sum:", np.sum(contribution_scores))
    print("Reconstruction error:", reconstruction_error)

    del individual_gradients
    del batch_grad, reconstructed
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 7. VERIFY MODEL UNCHANGED
# ============================================================

for i, param in enumerate(params):

    current = param.detach().cpu()

    if not torch.equal(current, parameter_snapshot[i]):
        raise RuntimeError(
            f"Model parameter changed: {named_params[i][0]}"
        )

if any(param.grad is not None for param in params):
    raise RuntimeError("Unexpected parameter .grad accumulation")

print("\nModel parameter unchanged: PASS")
print("Parameter .grad accumulation: NONE")


# ============================================================
# 8. SAVE RESULTS
# ============================================================

with open(SAMPLE_CSV, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(sample_rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(sample_rows)

with open(BATCH_CSV, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(batch_rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(batch_rows)

print("\n" + "=" * 70)
print("DIAGNOSTIC COMPLETE")
print("=" * 70)
print("Sample results:", SAMPLE_CSV)
print("Batch results:", BATCH_CSV)
print("Samples analyzed:", len(sample_rows))
print("Batches analyzed:", len(batch_rows))
