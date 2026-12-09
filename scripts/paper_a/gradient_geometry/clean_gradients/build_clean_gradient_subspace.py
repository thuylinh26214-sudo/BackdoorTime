import os
import csv
import random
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
NUM_BATCHES = 20
MIN_INDEX_DISTANCE = 24
CHUNK_SIZE = 1_000_000

CHECKPOINT_PATH = (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

OUTPUT_DIR = "experiments/clean_gradient_subspace"
os.makedirs(OUTPUT_DIR, exist_ok=True)

GRADIENT_PATH = os.path.join(
    OUTPUT_DIR, "clean_gradients_float32.dat"
)

GRAM_PATH = os.path.join(
    OUTPUT_DIR, "clean_gradient_gram.npy"
)

EIGEN_PATH = os.path.join(
    OUTPUT_DIR, "clean_gradient_eigensystem.npz"
)

INDEX_PATH = os.path.join(
    OUTPUT_DIR, "sample_indices.npy"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("BUILD CLEAN-GRADIENT SUBSPACE")
print("=" * 65)
print("Device:", DEVICE)


# ============================================================
# 2. LOAD DATA
# ============================================================

config = parser_args()

assert config.dataset == "PEMS03"
assert config.model_name == "FEDformer"

raw_data = np.load(
    config.Dataset.data_filename
)["data"]

n = raw_data.shape[0]
train_end = int(0.6 * n)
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
# 3. LOAD FIXED CLEAN BASELINE
# ============================================================

model = FEDformer(config.Model).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

assert checkpoint["seed"] == SEED

named_params = [
    (name, param)
    for name, param in model.named_parameters()
    if param.requires_grad
]

params = [param for _, param in named_params]

P = sum(param.numel() for param in params)
N = NUM_BATCHES

print("Checkpoint:", CHECKPOINT_PATH)
print("Checkpoint seed:", checkpoint["seed"])
print("Trainable parameters:", f"{P:,}")
print("Expected gradient matrix:", (N, P))
print("Gradient storage:", f"{N * P * 4 / 1024**3:.3f} GiB")


# ============================================================
# 4. SNAPSHOT MODEL PARAMETERS
# ============================================================

parameter_snapshot = [
    param.detach().cpu().clone()
    for param in params
]


# ============================================================
# 5. REPRODUCE THE SAME 80 SAMPLE INDICES
# ============================================================

def sample_spaced_indices(
    population_size,
    count,
    min_distance,
    seed
):
    rng = random.Random(seed)
    selected = []

    candidates = list(range(population_size))
    rng.shuffle(candidates)

    for idx in candidates:
        if all(
            abs(idx - chosen) >= min_distance
            for chosen in selected
        ):
            selected.append(idx)

        if len(selected) == count:
            return selected

    raise RuntimeError(
        f"Could not select {count} spaced indices"
    )


NUM_SAMPLES = BATCH_SIZE * NUM_BATCHES

indices = sample_spaced_indices(
    population_size=len(train_set),
    count=NUM_SAMPLES,
    min_distance=MIN_INDEX_DISTANCE,
    seed=SEED
)

np.save(INDEX_PATH, np.asarray(indices, dtype=np.int64))

print("Selected windows:", len(indices))
print("Minimum index distance:", MIN_INDEX_DISTANCE)


# ============================================================
# 6. PREPARE BATCH
# ============================================================

def prepare_batch(batch_indices):
    samples = [
        train_set[idx]
        for idx in batch_indices
    ]

    batch = default_collate(samples)

    x, y, clean_y, sample_indices = batch

    x = x.squeeze(2).to(DEVICE).permute(0, 2, 1)
    y = y.to(DEVICE).permute(0, 2, 1)
    clean_y = clean_y.to(DEVICE).permute(0, 2, 1)

    assert torch.equal(y, clean_y)

    x_mark = torch.zeros(
        x.shape[0],
        x.shape[1],
        4,
        device=DEVICE
    )

    x_dec = torch.zeros_like(clean_y)

    return x, clean_y, x_mark, x_dec


# ============================================================
# 7. COLLECT ONE CLEAN GRADIENT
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
# 8. STORE GRADIENTS SEQUENTIALLY
# ============================================================

G = np.memmap(
    GRADIENT_PATH,
    dtype=np.float32,
    mode="w+",
    shape=(N, P)
)

losses = []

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
    losses.append(loss_value)

    print(
        f"Batch {batch_id + 1:02d}/{NUM_BATCHES} | "
        f"loss={loss_value:.8f} | "
        f"gradient_norm={flat.norm().item():.8f}"
    )

    del x, target, x_mark, x_dec, flat

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

G.flush()

print("\nGradient matrix saved:", GRADIENT_PATH)


# ============================================================
# 9. CHECK GRADIENT MATRIX
# ============================================================

# ============================================================
# 9. CHECK GRADIENT MATRIX WITHOUT LARGE MEMORY ALLOCATION
# ============================================================

print("\nChecking gradient matrix in chunks...")

row_norms = np.zeros(N, dtype=np.float64)

for start in range(0, P, CHUNK_SIZE):
    end = min(start + CHUNK_SIZE, P)

    chunk = np.asarray(
        G[:, start:end],
        dtype=np.float64
    )

    if not np.isfinite(chunk).all():
        raise RuntimeError(
            f"Non-finite gradient at columns {start}:{end}"
        )

    row_norms += np.sum(chunk * chunk, axis=1)

row_norms = np.sqrt(row_norms)

print("\nGradient norm statistics:")
print("Min:", row_norms.min())
print("Mean:", row_norms.mean())
print("Max:", row_norms.max())


# ============================================================
# 10. COMPUTE GRAM MATRIX IN CHUNKS
# ============================================================

print("\nComputing Gram matrix...")

K = np.zeros((N, N), dtype=np.float64)

for i in range(N):
    for j in range(i, N):

        value = 0.0

        for start in range(0, P, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, P)

            a = np.asarray(G[i, start:end], dtype=np.float64)
            b = np.asarray(G[j, start:end], dtype=np.float64)

            value += np.dot(a, b)

        K[i, j] = value
        K[j, i] = value

    print(f"Gram row {i + 1}/{N} completed")

np.save(GRAM_PATH, K)


# ============================================================
# 11. EIGENVALUE DECOMPOSITION
# ============================================================

eigenvalues, eigenvectors = np.linalg.eigh(K)

order = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]

# Remove tiny negative values caused by floating-point error.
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


# ============================================================
# 12. REPORT
# ============================================================

print("\n" + "=" * 65)
print("EIGENVALUE / EXPLAINED VARIANCE REPORT")
print("=" * 65)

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
        f"Components for {threshold * 100:.0f}% energy: {k}"
    )


# ============================================================
# 13. VERIFY MODEL UNCHANGED
# ============================================================

for before, param in zip(parameter_snapshot, params):
    if not torch.equal(before, param.detach().cpu()):
        raise RuntimeError("Model parameters changed!")

if any(param.grad is not None for param in params):
    raise RuntimeError("Unexpected parameter.grad accumulation!")

print("\nPASS: model parameters unchanged")
print("PASS: no parameter.grad accumulation")
print("PASS: all clean gradients finite")
print("PASS: Gram matrix and eigensystem saved")

print("\nSaved files:")
print(GRADIENT_PATH)
print(GRAM_PATH)
print(EIGEN_PATH)
print(INDEX_PATH)
