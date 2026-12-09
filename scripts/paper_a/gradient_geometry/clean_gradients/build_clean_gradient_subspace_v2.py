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

SEED = 2026
BATCH_SIZE = 4
NUM_BATCHES = 80
NUM_SAMPLES = BATCH_SIZE * NUM_BATCHES

MIN_INDEX_DISTANCE = 24
CHUNK_SIZE = 250_000

BASE_DIR = "experiments/clean_gradient_subspace_v2"
os.makedirs(BASE_DIR, exist_ok=True)

CHECKPOINT_PATH = (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

INDEX_PATH = os.path.join(
    BASE_DIR, "sample_indices.npy"
)

TEST_INDEX_PATH = (
    "experiments/clean_gradient_subspace/"
    "independent_validation/independent_sample_indices.npy"
)

V1_INDEX_PATH = (
    "experiments/clean_gradient_subspace/sample_indices.npy"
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

REPORT_PATH = os.path.join(
    BASE_DIR, "gradient_collection_report.csv"
)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.cuda.manual_seed_all(SEED)

print("=" * 70)
print("BUILD CLEAN-GRADIENT SUBSPACE V2")
print("=" * 70)
print("Device:", DEVICE)
print("Batches:", NUM_BATCHES)
print("Batch size:", BATCH_SIZE)
print("Total windows:", NUM_SAMPLES)


# ============================================================
# 2. PRE-FLIGHT CHECKS
# ============================================================

required_files = [
    CHECKPOINT_PATH,
    INDEX_PATH,
    TEST_INDEX_PATH,
    V1_INDEX_PATH,
]

for path in required_files:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

# Never overwrite existing v2 results.
output_files = [
    GRADIENT_PATH,
    GRAM_PATH,
    EIGEN_PATH,
    REPORT_PATH,
]

existing = [p for p in output_files if os.path.exists(p)]

if existing:
    raise RuntimeError(
        "V2 output files already exist. "
        "Do not overwrite them. Inspect or archive them first:\n"
        + "\n".join(existing)
    )

expected_gradient_bytes = (
    NUM_BATCHES * 13_906_278 * np.dtype(np.float32).itemsize
)

free_bytes = shutil.disk_usage(BASE_DIR).free

print(
    "Expected gradient storage:",
    f"{expected_gradient_bytes / 1024**3:.3f} GiB"
)
print(
    "Available disk space:",
    f"{free_bytes / 1024**3:.3f} GiB"
)

if free_bytes < expected_gradient_bytes * 1.25:
    raise RuntimeError(
        "Insufficient disk space for gradient collection "
        "with safety margin."
    )


# ============================================================
# 3. LOAD DATA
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

print("Dataset: PEMS03")
print("Training windows:", len(train_set))


# ============================================================
# 4. LOAD AND VERIFY SAMPLE INDICES
# ============================================================

indices = np.load(INDEX_PATH).astype(np.int64)
test_indices = np.load(TEST_INDEX_PATH).astype(np.int64)
v1_indices = np.load(V1_INDEX_PATH).astype(np.int64)

if indices.shape != (NUM_SAMPLES,):
    raise RuntimeError(
        f"Expected {NUM_SAMPLES} v2 indices, got {indices.shape}"
    )

if len(np.unique(indices)) != NUM_SAMPLES:
    raise RuntimeError("Duplicate v2 training indices")

if len(np.unique(test_indices)) != 80:
    raise RuntimeError("Unexpected independent test index set")

if np.intersect1d(indices, test_indices).size:
    raise RuntimeError("V2 training overlaps independent test")

if np.intersect1d(indices, v1_indices).size:
    raise RuntimeError("V2 training overlaps V1 training")

if np.abs(indices[:, None] - test_indices[None, :]).min() < MIN_INDEX_DISTANCE:
    raise RuntimeError("V2 training is too close to test samples")

distance_matrix = np.abs(
    indices[:, None] - indices[None, :]
)
np.fill_diagonal(
    distance_matrix,
    np.iinfo(np.int64).max
)

if distance_matrix.min() < MIN_INDEX_DISTANCE:
    raise RuntimeError("V2 training samples violate spacing")

if indices.min() < 0 or indices.max() >= len(train_set):
    raise RuntimeError("Sample index outside training dataset")

print("\nSample checks:")
print("V2 training samples:", len(indices))
print("Independent test samples:", len(test_indices))
print("V1 training overlap:", np.intersect1d(indices, v1_indices).size)
print("V2-test overlap:", np.intersect1d(indices, test_indices).size)
print("Minimum V2-test distance:",
      np.abs(indices[:, None] - test_indices[None, :]).min())
print("Minimum V2 internal distance:", distance_matrix.min())


# ============================================================
# 5. LOAD FIXED CLEAN BASELINE
# ============================================================

model = FEDformer(config.Model).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

if checkpoint["seed"] != SEED:
    raise RuntimeError("Unexpected checkpoint seed")

if checkpoint["epoch"] != 65:
    raise RuntimeError(
        f"Expected best checkpoint epoch 65, got {checkpoint['epoch']}"
    )

named_params = [
    (name, param)
    for name, param in model.named_parameters()
    if param.requires_grad
]

params = [param for _, param in named_params]

P = sum(param.numel() for param in params)
N = NUM_BATCHES

if P != 13_906_278:
    raise RuntimeError(
        f"Unexpected parameter count: {P}"
    )

print("\nCheckpoint:", CHECKPOINT_PATH)
print("Checkpoint seed:", checkpoint["seed"])
print("Checkpoint epoch:", checkpoint["epoch"])
print("Trainable parameters:", f"{P:,}")
print("Gradient matrix shape:", (N, P))


# ============================================================
# 6. SNAPSHOT MODEL PARAMETERS
# ============================================================

parameter_snapshot = [
    param.detach().cpu().clone()
    for param in params
]


# ============================================================
# 7. PREPARE BATCH
# ============================================================

def prepare_batch(batch_indices):
    samples = [
        train_set[int(idx)]
        for idx in batch_indices
    ]

    batch = default_collate(samples)

    x, y, clean_y, sample_indices = batch

    x = x.squeeze(2).to(DEVICE).permute(0, 2, 1)
    y = y.to(DEVICE).permute(0, 2, 1)
    clean_y = clean_y.to(DEVICE).permute(0, 2, 1)

    if not torch.equal(y, clean_y):
        raise RuntimeError("Input target is not clean-label")

    x_mark = torch.zeros(
        x.shape[0],
        x.shape[1],
        4,
        device=DEVICE
    )

    x_dec = torch.zeros_like(clean_y)

    return x, clean_y, x_mark, x_dec


# ============================================================
# 8. COLLECT ONE CLEAN GRADIENT
# ============================================================

def collect_clean_gradient(target, x, x_mark, x_dec):
    outputs = model(x, x_mark, x_dec, None)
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
            grad_cpu = torch.zeros_like(
                param,
                device="cpu"
            )
        else:
            grad_cpu = grad.detach().cpu()

        flat_parts.append(grad_cpu.reshape(-1))

    flat = torch.cat(flat_parts)

    if not torch.isfinite(flat).all():
        raise RuntimeError("Non-finite clean gradient")

    return loss.item(), flat


# ============================================================
# 9. STORE GRADIENTS SEQUENTIALLY
# ============================================================

print("\nCreating gradient memmap...")

G = np.memmap(
    GRADIENT_PATH,
    dtype=np.float32,
    mode="w+",
    shape=(N, P)
)

losses = []
gradient_norms = []

print("\nCollecting clean gradients...")

for batch_id in range(NUM_BATCHES):
    start = batch_id * BATCH_SIZE
    end = start + BATCH_SIZE

    batch_indices = indices[start:end]

    x, target, x_mark, x_dec = prepare_batch(
        batch_indices
    )

    with torch.enable_grad():
        loss_value, flat = collect_clean_gradient(
            target,
            x,
            x_mark,
            x_dec
        )

    G[batch_id] = flat.numpy()

    grad_norm = flat.norm().item()

    losses.append(loss_value)
    gradient_norms.append(grad_norm)

    print(
        f"Batch {batch_id + 1:02d}/{NUM_BATCHES} | "
        f"loss={loss_value:.8f} | "
        f"gradient_norm={grad_norm:.8f}"
    )

    del x, target, x_mark, x_dec, flat

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

G.flush()

print("\nGradient matrix saved:", GRADIENT_PATH)


# ============================================================
# 10. VERIFY GRADIENT MATRIX
# ============================================================

print("\nChecking gradient matrix in chunks...")

row_norm_sq = np.zeros(N, dtype=np.float64)

for start in range(0, P, CHUNK_SIZE):
    end = min(start + CHUNK_SIZE, P)

    chunk = np.asarray(
        G[:, start:end],
        dtype=np.float32
    )

    if not np.isfinite(chunk).all():
        raise RuntimeError(
            f"Non-finite gradient at columns {start}:{end}"
        )

    row_norm_sq += np.sum(
        chunk.astype(np.float64) ** 2,
        axis=1
    )

row_norms = np.sqrt(row_norm_sq)

if not np.isfinite(row_norms).all():
    raise RuntimeError("Invalid gradient row norms")

print("Gradient norm min:", row_norms.min())
print("Gradient norm mean:", row_norms.mean())
print("Gradient norm max:", row_norms.max())


# ============================================================
# 11. COMPUTE GRAM MATRIX IN CHUNKS
# ============================================================

print("\nComputing Gram matrix using chunked matrix multiplication...")

K = np.zeros((N, N), dtype=np.float64)

num_chunks = (P + CHUNK_SIZE - 1) // CHUNK_SIZE

for chunk_id, start in enumerate(
    range(0, P, CHUNK_SIZE),
    start=1
):
    end = min(start + CHUNK_SIZE, P)

    block = np.asarray(
        G[:, start:end],
        dtype=np.float32
    )

    partial = block @ block.T

    K += partial.astype(np.float64)

    print(
        f"Gram chunk {chunk_id}/{num_chunks} "
        f"| columns {start}:{end}"
    )

symmetry_error = np.max(np.abs(K - K.T))

if not np.isfinite(K).all():
    raise RuntimeError("Non-finite Gram matrix")

if symmetry_error > 1e-5:
    raise RuntimeError(
        f"Gram symmetry error too large: {symmetry_error}"
    )

K = 0.5 * (K + K.T)

np.save(GRAM_PATH, K)

print("\nGram matrix saved:", GRAM_PATH)
print("Gram shape:", K.shape)
print("Gram symmetry error:", symmetry_error)


# ============================================================
# 12. EIGENVALUE DECOMPOSITION
# ============================================================

print("\nComputing eigendecomposition...")

eigenvalues, eigenvectors = np.linalg.eigh(K)

order = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]

if eigenvalues.min() < -1e-6:
    raise RuntimeError(
        "Gram matrix has materially negative eigenvalues"
    )

eigenvalues = np.maximum(eigenvalues, 0.0)

total_energy = eigenvalues.sum()

if total_energy <= 0:
    raise RuntimeError("Gram matrix has zero total energy")

explained = eigenvalues / total_energy
cumulative = np.cumsum(explained)

np.savez(
    EIGEN_PATH,
    eigenvalues=eigenvalues,
    eigenvectors=eigenvectors,
    explained_variance=explained,
    cumulative_explained_variance=cumulative
)

print("Eigensystem saved:", EIGEN_PATH)


# ============================================================
# 13. REPORT
# ============================================================

print("\n" + "=" * 70)
print("V2 EIGENVALUE / EXPLAINED VARIANCE REPORT")
print("=" * 70)

print(
    f"{'Component':>10s} | "
    f"{'Eigenvalue':>16s} | "
    f"{'Explained':>12s} | "
    f"{'Cumulative':>12s}"
)

for i in range(N):
    print(
        f"{i + 1:10d} | "
        f"{eigenvalues[i]:16.6e} | "
        f"{explained[i] * 100:11.4f}% | "
        f"{cumulative[i] * 100:11.4f}%"
    )

for threshold in [0.80, 0.90, 0.95, 0.99]:
    k = int(np.searchsorted(cumulative, threshold) + 1)
    print(
        f"{threshold * 100:.0f}% energy requires k={k}"
    )


# ============================================================
# 14. VERIFY MODEL WAS NOT MODIFIED
# ============================================================

print("\nChecking model integrity...")

for (name, param), snapshot in zip(
    named_params,
    parameter_snapshot
):
    if not torch.equal(param.detach().cpu(), snapshot):
        raise RuntimeError(
            f"Model parameter changed: {name}"
        )

if any(param.grad is not None for param in params):
    raise RuntimeError(
        "Unexpected parameter .grad accumulation"
    )

print("Model parameters unchanged: PASS")
print("No parameter .grad accumulation: PASS")


# ============================================================
# 15. SAVE COLLECTION REPORT
# ============================================================

with open(REPORT_PATH, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "batch_id",
        "loss",
        "gradient_norm"
    ])

    for i, (loss_value, grad_norm) in enumerate(
        zip(losses, gradient_norms)
    ):
        writer.writerow([
            i,
            loss_value,
            grad_norm
        ])

print("\nCollection report saved:", REPORT_PATH)

print("\n" + "=" * 70)
print("V2 CLEAN-GRADIENT SUBSPACE COLLECTION COMPLETE")
print("=" * 70)
