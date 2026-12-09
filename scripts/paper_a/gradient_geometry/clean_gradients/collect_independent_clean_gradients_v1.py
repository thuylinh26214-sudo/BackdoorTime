import os
import csv
import shutil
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

N_TRAIN_BATCHES = 80
EXPECTED_P = 13_906_278

CHUNK_SIZE = 262144
RESERVE_BYTES = 2 * 1024**3

V2_DIR = "experiments/clean_gradient_subspace_v2"

CHECKPOINT_PATH = (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

TEST_INDEX_PATH = os.path.join(
    V2_DIR,
    "independent_validation_test2",
    "independent_sample_indices_test2.npy"
)

TRAIN_INDEX_PATH = os.path.join(
    V2_DIR,
    "sample_indices.npy"
)

OUTPUT_DIR = os.path.join(
    V2_DIR,
    "independent_gradient_collection_v1"
)

GRADIENT_PATH = os.path.join(
    OUTPUT_DIR,
    "independent_gradients_float32.dat"
)

INDEX_OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "independent_sample_indices.npy"
)

REPORT_PATH = os.path.join(
    OUTPUT_DIR,
    "collection_report.csv"
)

MANIFEST_PATH = os.path.join(
    OUTPUT_DIR,
    "parameter_manifest.csv"
)

METADATA_PATH = os.path.join(
    OUTPUT_DIR,
    "collection_metadata.txt"
)

STATUS_PATH = os.path.join(
    OUTPUT_DIR,
    "run_status.txt"
)

EXPECTED_BYTES = (
    NUM_BATCHES
    * EXPECTED_P
    * np.dtype(np.float32).itemsize
)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 3. PREFLIGHT
# ============================================================

print("=" * 72)
print("COLLECT INDEPENDENT CLEAN GRADIENTS V1")
print("=" * 72)

print("Device:", DEVICE)
print("Batch size:", BATCH_SIZE)
print("Number of batches:", NUM_BATCHES)
print("Number of samples:", NUM_SAMPLES)
print("Expected parameters:", EXPECTED_P)
print("Expected output bytes:", EXPECTED_BYTES)
print("Expected output GiB:", EXPECTED_BYTES / 1024**3)

required_files = [
    CHECKPOINT_PATH,
    TEST_INDEX_PATH,
    TRAIN_INDEX_PATH,
]

for path in required_files:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

if os.path.exists(OUTPUT_DIR):
    raise FileExistsError(
        "Output directory already exists. "
        "Refusing to overwrite:\n" + OUTPUT_DIR
    )

free_bytes = shutil.disk_usage(V2_DIR).free

print("Available disk space:", free_bytes / 1024**3, "GiB")

if free_bytes < EXPECTED_BYTES + RESERVE_BYTES:
    raise RuntimeError(
        "Insufficient disk space. "
        "Need output size plus 2 GiB reserve."
    )


# ============================================================
# 4. LOAD DATASET — EXACTLY AS ORIGINAL TEST2 SCRIPT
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
# 5. LOAD AND VERIFY INDEPENDENT TEST INDICES
# ============================================================

test_indices = np.load(
    TEST_INDEX_PATH
).astype(np.int64)

train_indices = np.load(
    TRAIN_INDEX_PATH
).astype(np.int64)

assert test_indices.shape == (NUM_SAMPLES,)
assert train_indices.shape == (320,)

assert len(np.unique(test_indices)) == NUM_SAMPLES
assert len(np.unique(train_indices)) == 320

assert test_indices.min() >= 0
assert test_indices.max() < len(train_set)

assert train_indices.min() >= 0
assert train_indices.max() < len(train_set)

overlap = np.intersect1d(
    test_indices,
    train_indices
)

if overlap.size != 0:
    raise RuntimeError(
        f"Train/test overlap: {overlap.size}"
    )

min_train_test_distance = min(
    np.min(np.abs(train_indices - idx))
    for idx in test_indices
)

if min_train_test_distance < MIN_INDEX_DISTANCE:
    raise RuntimeError(
        "Train/test minimum distance violation"
    )

min_test_internal_distance = min(
    abs(
        int(test_indices[i])
        - int(test_indices[j])
    )
    for i in range(NUM_SAMPLES)
    for j in range(i + 1, NUM_SAMPLES)
)

if min_test_internal_distance < MIN_INDEX_DISTANCE:
    raise RuntimeError(
        "Internal test minimum distance violation"
    )

print("\nINDEPENDENT TEST SET VALIDATION: PASS")
print("Independent samples:", len(test_indices))
print("Training samples:", len(train_indices))
print("Overlap:", overlap.size)
print("Minimum train/test distance:", min_train_test_distance)
print("Minimum internal test distance:", min_test_internal_distance)


# ============================================================
# 6. LOAD EXACT BASELINE CHECKPOINT
# ============================================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

assert checkpoint["seed"] == 2026
assert checkpoint["epoch"] == 65

model = FEDformer(config.Model).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

if model.training:
    raise RuntimeError("Model must be in eval mode")

named_params = [
    (name, param)
    for name, param in model.named_parameters()
    if param.requires_grad
]

params = [
    param for _, param in named_params
]

P = sum(
    param.numel()
    for param in params
)

if P != EXPECTED_P:
    raise RuntimeError(
        f"Parameter mismatch: {P} != {EXPECTED_P}"
    )

parameter_snapshot = [
    param.detach().cpu().clone()
    for param in params
]

print("\nMODEL VALIDATION: PASS")
print("Checkpoint epoch:", checkpoint["epoch"])
print("Trainable parameters:", P)
print("Model mode: eval")


# ============================================================
# 7. SAVE PARAMETER MANIFEST
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=False)

offset = 0

with open(MANIFEST_PATH, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "parameter_name",
        "shape",
        "numel",
        "offset_start",
        "offset_end"
    ])

    for name, param in named_params:

        numel = param.numel()

        writer.writerow([
            name,
            str(tuple(param.shape)),
            numel,
            offset,
            offset + numel
        ])

        offset += numel

if offset != P:
    raise RuntimeError("Parameter manifest mismatch")

np.save(
    INDEX_OUTPUT_PATH,
    test_indices
)

with open(METADATA_PATH, "w") as f:

    f.write("INDEPENDENT CLEAN GRADIENT COLLECTION V1\n")
    f.write("=" * 60 + "\n")
    f.write(f"Dataset: PEMS03\n")
    f.write(f"Model: FEDformer\n")
    f.write(f"Checkpoint: {CHECKPOINT_PATH}\n")
    f.write(f"Checkpoint seed: 2026\n")
    f.write(f"Checkpoint epoch: 65\n")
    f.write(f"Collection seed: {SEED}\n")
    f.write(f"Batch size: {BATCH_SIZE}\n")
    f.write(f"Number of batches: {NUM_BATCHES}\n")
    f.write(f"Number of samples: {NUM_SAMPLES}\n")
    f.write(f"Parameters: {P}\n")
    f.write(f"Gradient dtype: float32\n")
    f.write(f"Gradient loss: SmoothL1 mean\n")
    f.write(f"Device: {DEVICE}\n")
    f.write(f"Original indices: {TEST_INDEX_PATH}\n")
    f.write(f"Gradient file bytes: {EXPECTED_BYTES}\n")

with open(STATUS_PATH, "w") as f:
    f.write("RUNNING\n")


# ============================================================
# 8. PREPARE BATCH — EXACTLY AS TEST2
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

    if not np.array_equal(
        actual_indices,
        batch_indices
    ):
        raise RuntimeError(
            "Actual sample indices do not match requested indices"
        )

    x = x.squeeze(2).to(DEVICE).permute(0, 2, 1)

    y = y.to(DEVICE).permute(0, 2, 1)

    clean_y = clean_y.to(DEVICE).permute(0, 2, 1)

    if not torch.equal(y, clean_y):
        raise RuntimeError(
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
# 9. COLLECT ONE CLEAN BATCH GRADIENT
# ============================================================

def collect_clean_gradient(target, x, x_mark, x_dec):

    outputs = model(
        x,
        x_mark,
        x_dec,
        None
    )

    outputs = train_set.denormalize(outputs)

    loss = F.smooth_l1_loss(
        outputs,
        target,
        reduction="sum"
    ) / target.numel()

    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite clean loss")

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

    if flat.shape != (P,):
        raise RuntimeError(
            f"Unexpected gradient shape: {flat.shape}"
        )

    if not np.isfinite(flat).all():
        raise RuntimeError("Non-finite clean gradient")

    return float(loss.item()), flat


# ============================================================
# 10. CREATE GRADIENT MEMMAP
# ============================================================

print("\nCreating independent gradient memmap...")

G = np.memmap(
    GRADIENT_PATH,
    dtype=np.float32,
    mode="w+",
    shape=(NUM_BATCHES, P)
)

print("Gradient matrix shape:", G.shape)
print("Gradient matrix mode: write")
print("Gradient matrix dtype: float32")


# ============================================================
# 11. COLLECT INDEPENDENT CLEAN GRADIENTS
# ============================================================

fieldnames = [
    "batch_id",
    "sample_indices",
    "loss",
    "gradient_norm",
    "gradient_max_abs",
    "gradient_dtype",
    "gradient_finite",
    "gradient_reconstruction_status"
]

with open(REPORT_PATH, "w", newline="") as report_file:

    writer = csv.DictWriter(
        report_file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for batch_id in range(NUM_BATCHES):

        start = batch_id * BATCH_SIZE
        end = start + BATCH_SIZE

        batch_indices = test_indices[start:end]

        x, y, x_mark, x_dec = prepare_batch(
            batch_indices
        )

        with torch.enable_grad():

            loss_value, flat = collect_clean_gradient(
                y,
                x,
                x_mark,
                x_dec
            )

        gradient_norm = float(
            np.linalg.norm(
                flat.astype(np.float64)
            )
        )

        gradient_max_abs = float(
            np.max(np.abs(flat))
        )

        if not np.isfinite(gradient_norm) or gradient_norm <= 0:
            raise RuntimeError(
                f"Invalid gradient norm at batch {batch_id}"
            )

        G[batch_id] = flat

        # Flush every batch for safer incremental persistence.
        G.flush()

        writer.writerow({
            "batch_id": batch_id,
            "sample_indices": ";".join(
                str(int(i)) for i in batch_indices
            ),
            "loss": loss_value,
            "gradient_norm": gradient_norm,
            "gradient_max_abs": gradient_max_abs,
            "gradient_dtype": str(flat.dtype),
            "gradient_finite": True,
            "gradient_reconstruction_status": "NOT_APPLICABLE"
        })

        report_file.flush()

        print(
            f"Batch {batch_id + 1:02d}/{NUM_BATCHES} | "
            f"loss={loss_value:.8f} | "
            f"gradient_norm={gradient_norm:.8f} | "
            f"max_abs={gradient_max_abs:.8f}"
        )

        del x, y, x_mark, x_dec, flat

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================
# 12. FLUSH AND VERIFY STORED MATRIX
# ============================================================

G.flush()

del G

actual_bytes = os.path.getsize(GRADIENT_PATH)

if actual_bytes != EXPECTED_BYTES:
    raise RuntimeError(
        f"Gradient file size mismatch: "
        f"expected {EXPECTED_BYTES}, got {actual_bytes}"
    )

print("\nVerifying stored gradient matrix...")

G_check = np.memmap(
    GRADIENT_PATH,
    dtype=np.float32,
    mode="r",
    shape=(NUM_BATCHES, P)
)

verified_norms = []

for batch_id in range(NUM_BATCHES):

    row = np.asarray(
        G_check[batch_id]
    )

    if not np.isfinite(row).all():
        raise RuntimeError(
            f"Non-finite stored gradient at batch {batch_id}"
        )

    norm = float(
        np.linalg.norm(row.astype(np.float64))
    )

    if norm <= 0 or not np.isfinite(norm):
        raise RuntimeError(
            f"Invalid stored gradient norm at batch {batch_id}"
        )

    verified_norms.append(norm)

del G_check


# ============================================================
# 13. MODEL SAFETY CHECKS
# ============================================================

if model.training:
    raise RuntimeError("Model unexpectedly entered training mode")

if any(param.grad is not None for param in params):
    raise RuntimeError(
        "Unexpected parameter .grad accumulation"
    )

for param, before in zip(params, parameter_snapshot):

    if not torch.equal(
        param.detach().cpu(),
        before
    ):
        raise RuntimeError(
            "Model parameters changed during collection"
        )


# ============================================================
# 14. FINAL REPORT
# ============================================================

with open(STATUS_PATH, "w") as f:
    f.write("COMPLETE\n")

print("\n" + "=" * 72)
print("INDEPENDENT CLEAN GRADIENT COLLECTION COMPLETE")
print("=" * 72)

print("Gradient matrix:", GRADIENT_PATH)
print("Gradient shape:", (NUM_BATCHES, P))
print("Gradient dtype: float32")
print("File size:", actual_bytes)
print("Verified batches:", len(verified_norms))

print("Minimum gradient norm:", min(verified_norms))
print("Maximum gradient norm:", max(verified_norms))

print("\nSAFETY CHECKS")
print("All gradients finite: PASS")
print("Gradient file size: PASS")
print("Sample indices preserved: PASS")
print("Model parameters unchanged: PASS")
print("No parameter .grad accumulation: PASS")
print("Model remains in eval mode: PASS")
print("Training gradient file untouched: PASS")

print("\nOUTPUT DIRECTORY:", OUTPUT_DIR)
print("STATUS: COMPLETE")
