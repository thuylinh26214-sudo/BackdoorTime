import random
import numpy as np
import torch

from torch.utils.data import default_collate
from run import parser_args
from dataset import TimeDataset


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 2026
BATCH_SIZE = 4
NUM_BATCHES = 20
MIN_INDEX_DISTANCE = 24

ALPHAS = [1.05, 1.2, 1.5, 2.0]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. REPRODUCE THE SAME DATA SPLIT AND WINDOWS
# ============================================================

config = parser_args()

assert config.dataset == "PEMS03"
assert config.model_name == "FEDformer"

raw_data = np.load(config.Dataset.data_filename)["data"]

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


indices = sample_spaced_indices(
    population_size=len(train_set),
    count=BATCH_SIZE * NUM_BATCHES,
    min_distance=MIN_INDEX_DISTANCE,
    seed=SEED
)


# ============================================================
# 3. COLLECT THE SAME 80 CLEAN FUTURE WINDOWS
# ============================================================

clean_batches = []

for start in range(0, len(indices), BATCH_SIZE):
    batch_indices = indices[start:start + BATCH_SIZE]

    batch = default_collate([
        train_set[idx] for idx in batch_indices
    ])

    # Dataset target shape: [B, N, H]
    y = batch[1].to(DEVICE).permute(0, 2, 1)
    clean_y = batch[2].to(DEVICE).permute(0, 2, 1)

    if not torch.equal(y, clean_y):
        raise RuntimeError(
            "Training target and clean target are not equal"
        )

    clean_batches.append(y.detach().cpu())


clean = torch.cat(clean_batches, dim=0)

assert clean.shape[0] == 80
assert clean.shape[1] == 12
assert clean.shape[2] == train_raw.shape[1]


# ============================================================
# 4. TRAINING-DATA REFERENCE RANGES
# ============================================================

# PEMS03 raw data: [time, sensor, channel]
train_values = train_raw[:, :, 0]

global_min = float(train_values.min())
global_max = float(train_values.max())

# Individual range for each sensor
sensor_min = torch.tensor(
    train_values.min(axis=0),
    dtype=clean.dtype
).view(1, 1, -1)

sensor_max = torch.tensor(
    train_values.max(axis=0),
    dtype=clean.dtype
).view(1, 1, -1)


# ============================================================
# 5. METRIC HELPERS
# ============================================================

def describe_values(values):
    values = values.detach().cpu().numpy().reshape(-1)

    q = np.quantile(
        values,
        [0.01, 0.50, 0.99]
    )

    return (
        f"min={values.min():.3f} | "
        f"P1={q[0]:.3f} | "
        f"P50={q[1]:.3f} | "
        f"P99={q[2]:.3f} | "
        f"max={values.max():.3f}"
    )


def percentage(mask):
    return 100.0 * mask.float().mean().item()


def report_target(name, values):
    below_global = values < global_min
    above_global = values > global_max

    below_sensor = values < sensor_min
    above_sensor = values > sensor_max

    outside_sensor = below_sensor | above_sensor

    # A sequence-variable pair is counted if at least one
    # time point lies outside that sensor's training range.
    sequence_variable_outside = outside_sensor.any(dim=1)

    temporal_std = values.std(dim=1, unbiased=False)
    clean_temporal_std = clean.std(dim=1, unbiased=False)

    valid = clean_temporal_std > 1e-8
    std_ratio = (
        temporal_std[valid] /
        clean_temporal_std[valid]
    )

    ratio_np = std_ratio.detach().cpu().numpy()

    ratio_q = np.quantile(
        ratio_np,
        [0.01, 0.50, 0.99]
    )

    print(f"\n--- {name} ---")
    print("Value distribution:")
    print(" ", describe_values(values))

    print(
        "Negative values:",
        f"{percentage(values < 0):.4f}%"
    )

    print(
        "Outside GLOBAL training range:",
        f"{percentage(below_global | above_global):.4f}%",
        f"(below={percentage(below_global):.4f}%,",
        f"above={percentage(above_global):.4f}%)"
    )

    print(
        "Outside PER-SENSOR training range:",
        f"{percentage(outside_sensor):.4f}%"
    )

    print(
        "Sequence-variable pairs with >=1 out-of-range point:",
        f"{percentage(sequence_variable_outside):.4f}%"
    )

    print(
        "Temporal std ratio (target / clean):",
        f"mean={ratio_np.mean():.4f} |",
        f"P1={ratio_q[0]:.4f} |",
        f"median={ratio_q[1]:.4f} |",
        f"P99={ratio_q[2]:.4f} |",
        f"max={ratio_np.max():.4f}"
    )


# ============================================================
# 6. REPORT
# ============================================================

print("=" * 72)
print("FUNCTIONAL TARGET QUALITY DIAGNOSTIC")
print("=" * 72)

print("Device:", DEVICE)
print("Dataset: PEMS03")
print("Training raw shape:", train_raw.shape)
print("Number of sensors:", train_raw.shape[1])
print("Number of selected windows:", len(indices))
print("Window shape:", tuple(clean.shape))
print("Seed:", SEED)
print("Minimum index distance:", MIN_INDEX_DISTANCE)

print(
    "Global training range:",
    f"[{global_min:.3f}, {global_max:.3f}]"
)

print(
    "Clean target:",
    describe_values(clean)
)

print(
    "Clean target negative values:",
    f"{percentage(clean < 0):.4f}%"
)

print(
    "Clean target outside per-sensor training range:",
    f"{percentage((clean < sensor_min) | (clean > sensor_max)):.4f}%"
)

for alpha in ALPHAS:
    # Preserve each sample-variable temporal mean.
    mu = clean.mean(dim=1, keepdim=True)
    target = mu + alpha * (clean - mu)

    # Verify the intended mathematical properties.
    if not torch.allclose(
        target.mean(dim=1),
        clean.mean(dim=1),
        atol=1e-5,
        rtol=1e-5
    ):
        raise RuntimeError(
            f"Mean preservation failed for alpha={alpha}"
        )

    report_target(
        f"ALPHA = {alpha}",
        target
    )

print("\n" + "=" * 72)
print("DIAGNOSTIC COMPLETED")
print("No model training or optimizer update was performed.")
print("=" * 72)
