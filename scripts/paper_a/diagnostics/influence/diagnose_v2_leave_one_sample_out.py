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
    "leave_one_sample_out"
)

BATCH_GROUPS = {
    64: [15035, 13747, 13559, 12547],
    68: [2255, 10579, 2310, 6643],
    45: [11469, 7245, 14250, 14485],
}

# Never overwrite previous results.
os.makedirs(BASE_DIR, exist_ok=False)

SAMPLE_CSV = os.path.join(
    BASE_DIR, "loso_sample_metrics.csv"
)

BATCH_CSV = os.path.join(
    BASE_DIR, "loso_batch_summary.csv"
)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 72)
print("V2 LEAVE-ONE-SAMPLE-OUT DIAGNOSTIC")
print("=" * 72)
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
# 5. GRADIENT UTILITIES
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


def cosine64(a, b):

    a = a.to(torch.float64)
    b = b.to(torch.float64)

    denominator = (
        torch.linalg.vector_norm(a)
        * torch.linalg.vector_norm(b)
    )

    if denominator.item() == 0:
        raise RuntimeError("Zero gradient norm")

    value = torch.dot(a, b) / denominator

    # Only clamp tiny floating-point excursions.
    return torch.clamp(value, -1.0, 1.0).item()


# ============================================================
# 6. LEAVE-ONE-SAMPLE-OUT ANALYSIS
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

    # One shared forward pass.
    outputs = model(x, x_mark, x_dec, None)
    outputs = train_set.denormalize(outputs)

    if not torch.isfinite(outputs).all():
        raise RuntimeError("Non-finite model output")

    # Per-sample losses from the same graph.
    individual_losses = []

    for i in range(BATCH_SIZE):

        loss_i = F.smooth_l1_loss(
            outputs[i:i+1],
            target[i:i+1],
            reduction="mean"
        )

        individual_losses.append(loss_i)

    # Per-sample gradients.
    individual_gradients = []

    for i, loss_i in enumerate(individual_losses):

        g_i = get_gradient(
            loss_i,
            retain_graph=True
        )

        individual_gradients.append(g_i)

        print(
            f"Sample {sample_indices[i]}: "
            f"loss={loss_i.item():.8f}, "
            f"gradient_norm={torch.linalg.vector_norm(g_i).item():.8f}"
        )

    # Batch gradient from the same graph.
    batch_loss = F.smooth_l1_loss(
        outputs,
        target,
        reduction="sum"
    ) / target.numel()

    g_batch = get_gradient(
        batch_loss,
        retain_graph=False
    )

    # Use float64 for all comparisons.
    gradients64 = [
        g.to(torch.float64)
        for g in individual_gradients
    ]

    g_batch64 = g_batch.to(torch.float64)

    reconstructed64 = torch.stack(
        gradients64
    ).mean(dim=0)

    batch_norm = torch.linalg.vector_norm(
        g_batch64
    )

    reconstruction_error = (
        torch.linalg.vector_norm(
            g_batch64 - reconstructed64
        )
        / batch_norm.clamp_min(1e-30)
    ).item()

    reconstruction_cosine = cosine64(
        g_batch64,
        reconstructed64
    )

    print("\nRECONSTRUCTION CHECK")
    print("Relative error (float64):", reconstruction_error)
    print("Cosine (float64):", reconstruction_cosine)

    if reconstruction_error > RECONSTRUCTION_TOL:
        raise RuntimeError(
            f"Batch {batch_id}: reconstruction failed"
        )

    print("RECONSTRUCTION VALIDATION: PASS")

    # Signed contributions and LOSO.
    batch_norm_sq = torch.dot(
        g_batch64, g_batch64
    )

    contributions = []
    relative_changes = []
    loso_cosines = []

    for i, sample_idx in enumerate(sample_indices):

        g_i = gradients64[i]

        # Remove sample i and average the remaining 3 gradients.
        g_minus_i = (
            BATCH_SIZE * g_batch64 - g_i
        ) / (BATCH_SIZE - 1)

        # Compare the leave-one-out gradient with the original.
        difference = g_minus_i - g_batch64

        relative_change = (
            torch.linalg.vector_norm(difference)
            / batch_norm.clamp_min(1e-30)
        ).item()

        loso_cosine = cosine64(
            g_minus_i,
            g_batch64
        )

        contribution = (
            torch.dot(g_i, g_batch64)
            / (BATCH_SIZE * batch_norm_sq)
        ).item()

        original_norm = torch.linalg.vector_norm(
            g_batch64
        ).item()

        loso_norm = torch.linalg.vector_norm(
            g_minus_i
        ).item()

        contributions.append(contribution)
        relative_changes.append(relative_change)
        loso_cosines.append(loso_cosine)

        sample_rows.append({
            "batch_id": batch_id,
            "position": i,
            "dataset_index": sample_idx,
            "signed_batch_contribution": contribution,
            "loso_gradient_norm": loso_norm,
            "original_batch_gradient_norm": original_norm,
            "relative_gradient_change": relative_change,
            "loso_cosine_with_original": loso_cosine,
            "reconstruction_error_float64": reconstruction_error,
        })

        print(
            f"\nRemove sample {sample_idx}:"
        )
        print(
            f"  Contribution:       {contribution:.8f} "
            f"({100 * contribution:.4f}%)"
        )
        print(
            f"  Relative change:    {relative_change:.8f} "
            f"({100 * relative_change:.4f}%)"
        )
        print(
            f"  LOSO cosine:        {loso_cosine:.8f}"
        )
        print(
            f"  LOSO gradient norm: {loso_norm:.8f}"
        )

        del g_minus_i, difference

    contribution_sum = float(sum(contributions))

    if abs(contribution_sum - 1.0) > 1e-4:
        raise RuntimeError(
            f"Batch {batch_id}: contribution sum mismatch"
        )

    max_change_position = int(
        np.argmax(relative_changes)
    )

    batch_rows.append({
        "batch_id": batch_id,
        "batch_gradient_norm": batch_norm.item(),
        "reconstruction_error_float64": reconstruction_error,
        "contribution_sum": contribution_sum,
        "mean_loso_relative_change": float(
            np.mean(relative_changes)
        ),
        "max_loso_relative_change": float(
            np.max(relative_changes)
        ),
        "max_change_sample_index": sample_indices[
            max_change_position
        ],
        "min_loso_cosine": float(
            np.min(loso_cosines)
        ),
        "validation": "PASS",
    })

    print("\nBATCH LOSO SUMMARY")
    print("Contribution sum:", contribution_sum)
    print(
        "Mean relative change:",
        float(np.mean(relative_changes))
    )
    print(
        "Maximum relative change:",
        float(np.max(relative_changes))
    )
    print(
        "Most influential by relative change:",
        sample_indices[max_change_position]
    )
    print("Minimum LOSO cosine:", float(np.min(loso_cosines)))

    # Release memory.
    del x, target, x_mark, x_dec
    del outputs, individual_losses
    del individual_gradients, gradients64
    del g_batch, g_batch64, reconstructed64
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
print("LOSO DIAGNOSTIC COMPLETE")
print("=" * 72)
print("Sample results:", SAMPLE_CSV)
print("Batch results:", BATCH_CSV)

for row in batch_rows:

    print(
        f"Batch {row['batch_id']}: "
        f"max_relative_change="
        f"{row['max_loso_relative_change']:.8f}, "
        f"max_change_sample="
        f"{row['max_change_sample_index']}, "
        f"min_cosine={row['min_loso_cosine']:.8f}, "
        f"validation={row['validation']}"
    )

print("\nALL BATCHES VALIDATED: PASS")
