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
RECONSTRUCTION_TOL = 1e-5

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
    "influential_sample_diagnostic_shared_graph_reconstruction_check"
)

BATCH_GROUPS = {
    64: [15035, 13747, 13559, 12547],
    68: [2255, 10579, 2310, 6643],
    45: [11469, 7245, 14250, 14485],
}

# Do not overwrite previous results.
os.makedirs(BASE_DIR, exist_ok=False)

SAMPLE_CSV = os.path.join(
    BASE_DIR, "sample_gradient_metrics.csv"
)
BATCH_CSV = os.path.join(
    BASE_DIR, "batch_gradient_metrics.csv"
)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 72)
print("V2 INFLUENTIAL SAMPLE DIAGNOSTIC - SHARED GRAPH")
print("=" * 72)
print("Device:", DEVICE)
print("PyTorch:", torch.__version__)
print("Reconstruction tolerance:", RECONSTRUCTION_TOL)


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
    raise RuntimeError(
        f"Unexpected indices shape: {indices.shape}"
    )

for batch_id, expected in BATCH_GROUPS.items():
    start = batch_id * BATCH_SIZE
    actual = indices[
        start:start + BATCH_SIZE
    ].tolist()

    if actual != expected:
        raise RuntimeError(
            f"Batch {batch_id} mismatch: "
            f"{actual} != {expected}"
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

P = sum(p.numel() for p in params)

if P != 13_906_278:
    raise RuntimeError(
        f"Unexpected parameter count: {P}"
    )

if any(p.grad is not None for p in params):
    raise RuntimeError(
        "Unexpected pre-existing parameter gradients"
    )

print("Checkpoint:", CHECKPOINT_PATH)
print("Checkpoint epoch:", checkpoint["epoch"])
print("Trainable parameters:", f"{P:,}")
print("Model mode: eval")


# ============================================================
# 4. PREPARE BATCH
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


# ============================================================
# 5. FLATTEN GRADIENT TO CPU
# ============================================================

def get_gradient(loss, retain_graph):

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


def cosine(a, b):

    denominator = (
        torch.linalg.vector_norm(a)
        * torch.linalg.vector_norm(b)
    ).clamp_min(1e-30)

    return torch.dot(a, b) / denominator


# ============================================================
# 6. ANALYZE EACH BATCH USING ONE SHARED FORWARD
# ============================================================

sample_rows = []
batch_rows = []

for batch_id, sample_indices in BATCH_GROUPS.items():

    print("\n" + "=" * 72)
    print("ANALYZING BATCH", batch_id)
    print("Indices:", sample_indices)
    print("=" * 72)

    x, target, x_mark, x_dec = prepare_batch(
        sample_indices
    )

    # Exactly ONE forward pass for this batch.
    outputs = model(x, x_mark, x_dec, None)
    outputs = train_set.denormalize(outputs)

    # Target is already in original data scale.
    if not torch.isfinite(outputs).all():
        raise RuntimeError("Non-finite model output")

    # --------------------------------------------------------
    # Per-sample losses from the SAME forward graph
    # --------------------------------------------------------

    individual_losses = []

    for i in range(BATCH_SIZE):

        loss_i = F.smooth_l1_loss(
            outputs[i:i+1],
            target[i:i+1],
            reduction="mean"
        )

        individual_losses.append(loss_i)

    # --------------------------------------------------------
    # Per-sample gradients on shared graph
    # --------------------------------------------------------

    individual_gradients = []
    individual_norms = []

    for i, loss_i in enumerate(individual_losses):

        # Keep graph for the other sample losses
        # and the final batch gradient.
        g_i = get_gradient(
            loss_i,
            retain_graph=True
        )

        norm_i = torch.linalg.vector_norm(g_i).item()

        individual_gradients.append(g_i)
        individual_norms.append(norm_i)

        print(
            f"Sample {sample_indices[i]}: "
            f"loss={loss_i.item():.8f}, "
            f"gradient_norm={norm_i:.8f}"
        )

    # --------------------------------------------------------
    # Batch gradient from the SAME graph
    # --------------------------------------------------------

    batch_loss = F.smooth_l1_loss(
        outputs,
        target,
        reduction="sum"
    ) / target.numel()

    g_batch = get_gradient(
        batch_loss,
        retain_graph=False
    )

    batch_norm = torch.linalg.vector_norm(
        g_batch
    ).item()

    # --------------------------------------------------------
    # Reconstruction
    # --------------------------------------------------------

    g_mean = torch.stack(
        individual_gradients
    ).mean(dim=0)

    reconstruction_error = (
        torch.linalg.vector_norm(g_batch - g_mean)
        / torch.linalg.vector_norm(g_batch).clamp_min(1e-30)
    ).item()

    gradient_cosine = cosine(
        g_batch, g_mean
    ).item()

    absolute_reconstruction_error = (
        torch.linalg.vector_norm(g_batch - g_mean).item()
    )

    sum_reconstruction_error = (
        torch.linalg.vector_norm(
            torch.stack(individual_gradients).sum(dim=0)
            / BATCH_SIZE - g_batch
        ).item()
    )

    print("\nADDITIONAL RECONSTRUCTION CHECK")
    print("Absolute reconstruction error:",
        absolute_reconstruction_error)

    print("Sum/4 reconstruction error:",
        sum_reconstruction_error)

    mean_individual_loss = torch.stack(
        individual_losses
    ).mean().item()

    loss_difference = abs(
        batch_loss.item() - mean_individual_loss
    )

    print("\nLOSS CHECK")
    print("Batch loss:", batch_loss.item())
    print("Mean individual loss:", mean_individual_loss)
    print("Absolute loss difference:", loss_difference)

    print("\nGRADIENT RECONSTRUCTION")
    print("Batch gradient norm:", batch_norm)
    print(
        "Mean individual gradient norm:",
        torch.linalg.vector_norm(g_mean).item()
    )
    print("Relative reconstruction error:", reconstruction_error)
    print("Gradient cosine:", gradient_cosine)

    # Hard validation: do not accept invalid contributions.
    if reconstruction_error > RECONSTRUCTION_TOL:
        raise RuntimeError(
            f"Batch {batch_id}: reconstruction error "
            f"{reconstruction_error:.8e} exceeds tolerance"
        )

    if loss_difference > 1e-4:
        raise RuntimeError(
            f"Batch {batch_id}: loss mismatch"
        )

    print("RECONSTRUCTION VALIDATION: PASS")

    # --------------------------------------------------------
    # Contributions and sample metrics
    # --------------------------------------------------------

    batch_norm_sq = torch.dot(
        g_batch, g_batch
    ).item()

    contributions = []
    sample_cosines = []

    for position, (sample_idx, grad) in enumerate(
        zip(sample_indices, individual_gradients)
    ):

        sample_cosine = cosine(
            grad, g_batch
        ).item()

        contribution = (
            torch.dot(grad, g_batch).item()
            / (BATCH_SIZE * batch_norm_sq)
        )

        sample_cosines.append(sample_cosine)
        contributions.append(contribution)

        sample_rows.append({
            "batch_id": batch_id,
            "position": position,
            "dataset_index": sample_idx,
            "loss": individual_losses[position].item(),
            "gradient_norm": individual_norms[position],
            "norm_ratio_to_batch": (
                individual_norms[position]
                / max(batch_norm, 1e-30)
            ),
            "cosine_with_batch_gradient": sample_cosine,
            "signed_batch_contribution": contribution,
            "reconstruction_error": reconstruction_error,
        })

        print(
            f"Contribution sample {sample_idx}: "
            f"{contribution:.8f} "
            f"({100 * contribution:.4f}%)"
        )

    # --------------------------------------------------------
    # Pairwise cosine
    # --------------------------------------------------------

    pairwise_cosines = []

    for i in range(BATCH_SIZE):
        for j in range(i + 1, BATCH_SIZE):

            pairwise_cosines.append(
                cosine(
                    individual_gradients[i],
                    individual_gradients[j]
                ).item()
            )

    contribution_sum = float(sum(contributions))

    print("\nBATCH SUMMARY")
    print("Contribution sum:", contribution_sum)
    print(
        "Mean cosine with batch:",
        float(np.mean(sample_cosines))
    )
    print(
        "Mean pairwise cosine:",
        float(np.mean(pairwise_cosines))
    )

    batch_rows.append({
        "batch_id": batch_id,
        "batch_loss": batch_loss.item(),
        "mean_individual_loss": mean_individual_loss,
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
        "mean_pairwise_cosine": float(
            np.mean(pairwise_cosines)
        ),
        "contribution_sum": contribution_sum,
        "relative_reconstruction_error": reconstruction_error,
        "gradient_cosine_reconstruction": gradient_cosine,
        "validation": "PASS",
    })

    # Release this batch before processing the next one.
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
    raise RuntimeError("Model unexpectedly entered training mode")

if any(param.grad is not None for param in params):
    raise RuntimeError(
        "Unexpected parameter .grad accumulation"
    )

print("\nMODEL SAFETY CHECK: PASS")
print("Model remains in eval mode")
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


print("\n" + "=" * 72)
print("DIAGNOSTIC COMPLETE")
print("=" * 72)
print("Sample results:", SAMPLE_CSV)
print("Batch results:", BATCH_CSV)

for row in batch_rows:
    print(
        f"Batch {row['batch_id']}: "
        f"reconstruction={row['relative_reconstruction_error']:.8e}, "
        f"contribution_sum={row['contribution_sum']:.8f}, "
        f"validation={row['validation']}"
    )

print("\nALL BATCHES VALIDATED: PASS")
