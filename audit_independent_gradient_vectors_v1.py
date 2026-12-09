import os
import csv
import hashlib
import platform
from pathlib import Path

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

N = 20
BATCH_SIZE = 4
M = N * BATCH_SIZE
P_EXPECTED = 13_906_278

BASE = Path("experiments/clean_gradient_subspace_v2")

COLLECTION_DIR = BASE / "independent_gradient_collection_v1"

TRAIN_INDEX_PATH = BASE / "sample_indices.npy"

TEST_INDEX_PATH = (
    BASE / "independent_validation_test2"
    / "independent_sample_indices_test2.npy"
)

GRADIENT_PATH = (
    COLLECTION_DIR / "independent_gradients_float32.dat"
)

COLLECTION_REPORT = COLLECTION_DIR / "collection_report.csv"

MANIFEST_PATH = COLLECTION_DIR / "parameter_manifest.csv"

STATUS_PATH = COLLECTION_DIR / "run_status.txt"

CHECKPOINT_PATH = Path(
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

OUT = BASE / "independent_gradient_vector_audit_v1"

CHUNK_SIZE = 262144


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def compare_parameter_manifest(named_params):

    with open(MANIFEST_PATH, newline="") as f:
        rows = list(csv.DictReader(f))

    require(
        len(rows) == len(named_params),
        "Parameter manifest length mismatch"
    )

    offset = 0

    for row, (name, param) in zip(rows, named_params):

        numel = param.numel()

        require(
            row["parameter_name"] == name,
            f"Parameter order mismatch at offset {offset}"
        )

        require(
            row["shape"] == str(tuple(param.shape)),
            f"Parameter shape mismatch: {name}"
        )

        require(
            int(row["numel"]) == numel,
            f"Parameter size mismatch: {name}"
        )

        require(
            int(row["offset_start"]) == offset,
            f"Parameter offset mismatch: {name}"
        )

        require(
            int(row["offset_end"]) == offset + numel,
            f"Parameter end offset mismatch: {name}"
        )

        offset += numel

    require(offset == P_EXPECTED, "Total parameter offset mismatch")

    return offset


# ============================================================
# 2. PREFLIGHT
# ============================================================

print("=" * 80)
print("DIRECT INDEPENDENT GRADIENT VECTOR AUDIT V1")
print("=" * 80)

required = [
    CHECKPOINT_PATH,
    TRAIN_INDEX_PATH,
    TEST_INDEX_PATH,
    GRADIENT_PATH,
    COLLECTION_REPORT,
    MANIFEST_PATH,
    STATUS_PATH,
]

for path in required:
    require(path.is_file(), f"Missing input: {path}")

require(not OUT.exists(), f"Output collision: {OUT}")

require(
    STATUS_PATH.read_text().strip() == "COMPLETE",
    "Original collection is not COMPLETE"
)

require(
    torch.cuda.is_available(),
    "Original collection used CUDA. CUDA is required for this audit."
)

DEVICE = torch.device("cuda:0")

expected_bytes = N * P_EXPECTED * 4

require(
    GRADIENT_PATH.stat().st_size == expected_bytes,
    "Original gradient file size mismatch"
)

print("CUDA device:", torch.cuda.get_device_name(0))
print("Original gradient file: READ ONLY")
print("Expected gradient shape:", (N, P_EXPECTED))


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

print("\nRuntime:")
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("CUDA:", torch.version.cuda)
print("Grad enabled:", torch.is_grad_enabled())
print(
    "Deterministic algorithms:",
    torch.are_deterministic_algorithms_enabled()
)
print("cuDNN deterministic:", torch.backends.cudnn.deterministic)
print("cuDNN benchmark:", torch.backends.cudnn.benchmark)


# ============================================================
# 4. LOAD EXACT DATASET
# ============================================================

config = parser_args()

require(config.dataset == "PEMS03", "Unexpected dataset")
require(config.model_name == "FEDformer", "Unexpected model")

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


# ============================================================
# 5. VERIFY SAMPLE INDICES
# ============================================================

train_indices = np.load(TRAIN_INDEX_PATH).astype(np.int64)
test_indices = np.load(TEST_INDEX_PATH).astype(np.int64)

stored_indices = np.load(
    COLLECTION_DIR / "independent_sample_indices.npy"
).astype(np.int64)

require(train_indices.shape == (320,), "Invalid train index shape")
require(test_indices.shape == (M,), "Invalid test index shape")

require(
    np.array_equal(test_indices, stored_indices),
    "Independent index mismatch"
)

require(
    len(np.unique(test_indices)) == M,
    "Duplicate independent indices"
)

require(
    len(np.intersect1d(train_indices, test_indices)) == 0,
    "Train/test overlap"
)

print("\nSample index validation: PASS")


# ============================================================
# 6. LOAD ORIGINAL CHECKPOINT
# ============================================================

checkpoint_hash = sha256_file(CHECKPOINT_PATH)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

require(checkpoint["seed"] == 2026, "Checkpoint seed mismatch")
require(checkpoint["epoch"] == 65, "Checkpoint epoch mismatch")

model = FEDformer(config.Model).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

require(not model.training, "Model must remain in eval mode")

named_params = [
    (name, param)
    for name, param in model.named_parameters()
    if param.requires_grad
]

params = [param for _, param in named_params]

P = sum(param.numel() for param in params)

require(P == P_EXPECTED, "Parameter count mismatch")

compare_parameter_manifest(named_params)

parameter_snapshot = [
    p.detach().cpu().clone()
    for p in params
]

print("Checkpoint SHA256:", checkpoint_hash)
print("Checkpoint seed:", checkpoint["seed"])
print("Checkpoint epoch:", checkpoint["epoch"])
print("Parameter manifest: PASS")
print("Trainable parameters:", P)


# ============================================================
# 7. OPEN ORIGINAL GRADIENTS READ ONLY
# ============================================================

G = np.memmap(
    GRADIENT_PATH,
    dtype=np.float32,
    mode="r",
    shape=(N, P)
)

collection_rows = {}

with open(COLLECTION_REPORT, newline="") as f:
    for row in csv.DictReader(f):
        collection_rows[int(row["batch_id"])] = row

require(
    len(collection_rows) == N,
    "Collection report batch count mismatch"
)


# ============================================================
# 8. EXACT TEST2 RAW BATCH PREPARATION
# ============================================================

def prepare_batch(batch_indices):

    samples = [
        train_set[int(idx)]
        for idx in batch_indices
    ]

    batch = default_collate(samples)

    x, y, clean_y, actual_indices = batch

    if torch.is_tensor(actual_indices):
        actual_indices = actual_indices.detach().cpu().numpy()

    actual_indices = np.asarray(
        actual_indices,
        dtype=np.int64
    )

    require(
        np.array_equal(actual_indices, batch_indices),
        "Actual sample indices mismatch"
    )

    x = x.squeeze(2).to(DEVICE).permute(0, 2, 1)
    y = y.to(DEVICE).permute(0, 2, 1)
    clean_y = clean_y.to(DEVICE).permute(0, 2, 1)

    require(
        torch.equal(y, clean_y),
        "Target differs from clean target"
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
# 9. EXACT TEST2 RAW GRADIENT COMPUTATION
# ============================================================

def collect_gradient(target, x, x_mark, x_dec):

    outputs = model(x, x_mark, x_dec, None)

    outputs = train_set.denormalize(outputs)

    loss = F.smooth_l1_loss(
        outputs,
        target,
        reduction="sum"
    ) / target.numel()

    require(
        torch.isfinite(loss).item(),
        "Non-finite recomputed loss"
    )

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

    require(
        flat.shape == (P,),
        "Recomputed gradient shape mismatch"
    )

    require(
        np.isfinite(flat).all(),
        "Non-finite recomputed gradient"
    )

    return float(loss.item()), flat


# ============================================================
# 10. DIRECT ELEMENT-WISE VECTOR AUDIT
# ============================================================

OUT.mkdir(parents=True, exist_ok=False)

CSV_PATH = OUT / "direct_gradient_vector_comparison.csv"

fieldnames = [
    "batch_id",
    "exact_vector_match",
    "max_absolute_error",
    "mean_absolute_error",
    "relative_l2_error",
    "max_relative_component_error",
    "cosine_similarity",
    "stored_gradient_norm",
    "recomputed_gradient_norm",
    "stored_loss",
    "recomputed_loss",
    "loss_absolute_error",
    "stored_reported_norm",
    "norm_report_error"
]

all_relative_errors = []
all_cosines = []
all_max_errors = []

with open(CSV_PATH, "w", newline="") as f:

    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for batch_id in range(N):

        start = batch_id * BATCH_SIZE
        end = start + BATCH_SIZE

        batch_indices = test_indices[start:end]

        x, y, x_mark, x_dec = prepare_batch(batch_indices)

        with torch.enable_grad():

            recomputed_loss, recomputed = collect_gradient(
                y,
                x,
                x_mark,
                x_dec
            )

        stored = np.asarray(
            G[batch_id],
            dtype=np.float32
        )

        stored64 = stored.astype(np.float64)
        recomputed64 = recomputed.astype(np.float64)

        diff = recomputed64 - stored64

        stored_norm = float(np.linalg.norm(stored64))
        recomputed_norm = float(np.linalg.norm(recomputed64))
        diff_norm = float(np.linalg.norm(diff))

        max_error = float(np.max(np.abs(diff)))
        mean_error = float(np.mean(np.abs(diff)))

        relative_l2 = diff_norm / max(stored_norm, 1e-30)

        max_relative_component = (
            max_error /
            max(float(np.max(np.abs(stored64))), 1e-30)
        )

        cosine = float(
            np.dot(stored64, recomputed64) /
            max(stored_norm * recomputed_norm, 1e-30)
        )

        original_report = collection_rows[batch_id]

        stored_loss = float(original_report["loss"])
        reported_norm = float(original_report["gradient_norm"])

        norm_report_error = abs(
            stored_norm - reported_norm
        )

        loss_error = abs(
            recomputed_loss - stored_loss
        )

        exact_match = bool(
            np.array_equal(stored, recomputed)
        )

        row = {
            "batch_id": batch_id,
            "exact_vector_match": exact_match,
            "max_absolute_error": max_error,
            "mean_absolute_error": mean_error,
            "relative_l2_error": relative_l2,
            "max_relative_component_error": max_relative_component,
            "cosine_similarity": cosine,
            "stored_gradient_norm": stored_norm,
            "recomputed_gradient_norm": recomputed_norm,
            "stored_loss": stored_loss,
            "recomputed_loss": recomputed_loss,
            "loss_absolute_error": loss_error,
            "stored_reported_norm": reported_norm,
            "norm_report_error": norm_report_error
        }

        writer.writerow(row)
        f.flush()

        all_relative_errors.append(relative_l2)
        all_cosines.append(cosine)
        all_max_errors.append(max_error)

        print(
            f"Batch {batch_id + 1:02d}/{N} | "
            f"exact={exact_match} | "
            f"relative_L2={relative_l2:.8e} | "
            f"cosine={cosine:.12f} | "
            f"max_error={max_error:.8e}"
        )

        del x, y, x_mark, x_dec, recomputed


# ============================================================
# 11. MODEL SAFETY CHECKS
# ============================================================

require(
    not model.training,
    "Model unexpectedly entered training mode"
)

require(
    all(param.grad is None for param in params),
    "Unexpected parameter gradient accumulation"
)

for param, before in zip(params, parameter_snapshot):

    require(
        torch.equal(param.detach().cpu(), before),
        "Model parameters changed"
    )


# ============================================================
# 12. SUMMARY
# ============================================================

with open(CSV_PATH, newline="") as f:
    exact_batches = sum(
        row["exact_vector_match"].strip().lower() == "true"
        for row in csv.DictReader(f)
    )

summary = [
    "DIRECT INDEPENDENT GRADIENT VECTOR AUDIT V1",
    "=" * 75,
    f"Checkpoint SHA256: {checkpoint_hash}",
    f"Checkpoint epoch: {checkpoint['epoch']}",
    f"Checkpoint seed: {checkpoint['seed']}",
    f"Collection seed: {SEED}",
    f"Gradient shape: ({N}, {P})",
    f"Exact vector batches: {exact_batches}/{N}",
    f"Maximum relative L2 error: {max(all_relative_errors):.12e}",
    f"Mean relative L2 error: {np.mean(all_relative_errors):.12e}",
    f"Minimum cosine similarity: {min(all_cosines):.15f}",
    f"Maximum absolute error: {max(all_max_errors):.12e}",
    "",
    "INTERPRETATION",
    "Element-wise equality and numerical similarity are reported separately.",
    "No predefined numerical acceptance threshold was imposed.",
    "Original gradient file was opened READ ONLY.",
    "Model parameters remained unchanged.",
    "No model training was performed.",
    "",
    f"Output directory: {OUT}"
]

(OUT / "audit_summary.txt").write_text(
    "\n".join(summary) + "\n"
)

print("\n" + "=" * 80)
print("DIRECT GRADIENT VECTOR AUDIT COMPLETED")
print("=" * 80)

for line in summary:
    print(line)

print("\nOriginal gradient file: READ ONLY")
print("Model parameter integrity: PASS")
print("Audit output:", OUT)
