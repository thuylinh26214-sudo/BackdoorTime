import os
import random
import numpy as np

BASE_DIR = "experiments/clean_gradient_subspace"
V2_DIR = "experiments/clean_gradient_subspace_v2"

TEST_PATH = os.path.join(
    BASE_DIR,
    "independent_validation",
    "independent_sample_indices.npy"
)

OUTPUT_PATH = os.path.join(
    V2_DIR,
    "sample_indices.npy"
)

NUM_TRAIN = 320
MIN_DISTANCE = 24
SEED = 2028

os.makedirs(V2_DIR, exist_ok=True)

# Load the fixed independent test set.
test_indices = np.load(TEST_PATH).astype(np.int64)

if len(test_indices) != 80:
    raise RuntimeError("Expected exactly 80 test samples")

if len(np.unique(test_indices)) != 80:
    raise RuntimeError("Duplicate test indices detected")

# Determine the training-window population.
from run import parser_args
from dataset import TimeDataset

config = parser_args()

raw_data = np.load(
    config.Dataset.data_filename
)["data"]

train_end = int(0.6 * len(raw_data))
population_size = train_end - 12 - 12 + 1

print("Training-window population:", population_size)
print("Independent test samples:", len(test_indices))

# Select v2 training indices.
rng = random.Random(SEED)

candidates = list(range(population_size))
rng.shuffle(candidates)

selected = []

for idx in candidates:
    if np.any(np.abs(test_indices - idx) < MIN_DISTANCE):
        continue

    if any(
        abs(idx - old) < MIN_DISTANCE
        for old in selected
    ):
        continue

    selected.append(idx)

    if len(selected) == NUM_TRAIN:
        break

if len(selected) != NUM_TRAIN:
    raise RuntimeError(
        f"Only selected {len(selected)} of {NUM_TRAIN} samples"
    )

train_indices = np.asarray(selected, dtype=np.int64)

# Final independent-set checks.
assert len(np.unique(train_indices)) == NUM_TRAIN
assert np.intersect1d(train_indices, test_indices).size == 0

cross_distances = np.abs(
    train_indices[:, None] - test_indices[None, :]
)

train_distances = np.abs(
    train_indices[:, None] - train_indices[None, :]
)

np.fill_diagonal(train_distances, np.iinfo(np.int64).max)

assert cross_distances.min() >= MIN_DISTANCE
assert train_distances.min() >= MIN_DISTANCE

np.save(OUTPUT_PATH, train_indices)

print("\n===== V2 SAMPLE SELECTION =====")
print("V2 training samples:", len(train_indices))
print("Independent test samples:", len(test_indices))
print("Training-test overlap:", np.intersect1d(
    train_indices, test_indices
).size)
print("Minimum training-test distance:", cross_distances.min())
print("Minimum within-training distance:", train_distances.min())
print("Training index range:", train_indices.min(), train_indices.max())
print("Test index range:", test_indices.min(), test_indices.max())
print("Saved:", OUTPUT_PATH)

print("\nPASS: V2 training and independent test sets are separated.")
