import os
import csv
import numpy as np

BASE = "experiments/clean_gradient_subspace_v2"

TRAIN_PATH = os.path.join(
    BASE, "clean_gradients_float32.dat"
)

INDEPENDENT_DIR = os.path.join(
    BASE, "independent_gradient_collection_v1"
)

TEST_PATH = os.path.join(
    INDEPENDENT_DIR, "independent_gradients_float32.dat"
)

INDEX_PATH = os.path.join(
    INDEPENDENT_DIR, "independent_sample_indices.npy"
)

TEST2_INDEX_PATH = os.path.join(
    BASE,
    "independent_validation_test2",
    "independent_sample_indices_test2.npy"
)

OUT = os.path.join(
    BASE, "mean_gradient_direction_test_v1"
)

N_TRAIN = 80
N_TEST = 20
P = 13906278
CHUNK = 250000

print("=" * 70)
print("V2 MEAN-GRADIENT DIRECTION ANALYSIS")
print("=" * 70)

# --------------------------------------------------
# 1. PREFLIGHT
# --------------------------------------------------

for path in [
    TRAIN_PATH,
    TEST_PATH,
    INDEX_PATH,
    TEST2_INDEX_PATH
]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

expected_train = N_TRAIN * P * 4
expected_test = N_TEST * P * 4

if os.path.getsize(TRAIN_PATH) != expected_train:
    raise RuntimeError("Training gradient file size mismatch")

if os.path.getsize(TEST_PATH) != expected_test:
    raise RuntimeError("Independent gradient file size mismatch")

indices = np.load(INDEX_PATH)
test2_indices = np.load(TEST2_INDEX_PATH)

if not np.array_equal(indices, test2_indices):
    raise RuntimeError("Independent indices mismatch")

G = np.memmap(
    TRAIN_PATH,
    dtype=np.float32,
    mode="r",
    shape=(N_TRAIN, P)
)

T = np.memmap(
    TEST_PATH,
    dtype=np.float32,
    mode="r",
    shape=(N_TEST, P)
)

if os.path.exists(OUT):
    raise FileExistsError(
        "Output already exists. Refusing to overwrite: " + OUT
    )

os.makedirs(OUT)

print("Training gradients:", G.shape)
print("Independent gradients:", T.shape)
print("Index verification: PASS")

# --------------------------------------------------
# 2. COMPUTE MEAN GRADIENT
# --------------------------------------------------

print("\nComputing mean training gradient...")

mean_gradient = np.zeros(P, dtype=np.float64)

for start in range(0, P, CHUNK):
    end = min(start + CHUNK, P)

    block = np.asarray(
        G[:, start:end],
        dtype=np.float64
    )

    if not np.isfinite(block).all():
        raise RuntimeError("Non-finite training gradients")

    mean_gradient[start:end] = block.mean(axis=0)

mean_norm = np.linalg.norm(mean_gradient)

if not np.isfinite(mean_norm) or mean_norm <= 0:
    raise RuntimeError("Invalid mean gradient norm")

print("Mean gradient norm:", mean_norm)

mean_direction = mean_gradient / mean_norm

# --------------------------------------------------
# 3. PROJECT INDEPENDENT GRADIENTS
# --------------------------------------------------

print("\nProjecting independent gradients...")

rows = []

for i in range(N_TEST):

    dot = 0.0
    test_norm_sq = 0.0

    for start in range(0, P, CHUNK):
        end = min(start + CHUNK, P)

        t = np.asarray(
            T[i, start:end],
            dtype=np.float64
        )

        u = mean_direction[start:end]

        if not np.isfinite(t).all():
            raise RuntimeError("Non-finite test gradient")

        dot += np.dot(u, t)
        test_norm_sq += np.dot(t, t)

    test_norm = np.sqrt(test_norm_sq)

    if test_norm <= 0:
        raise RuntimeError("Invalid test gradient norm")

    cosine = dot / test_norm

    projection_fraction = cosine ** 2

    residual_fraction = 1.0 - projection_fraction

    rows.append({
        "independent_batch": i + 1,
        "mean_direction_dot": dot,
        "independent_gradient_norm": test_norm,
        "mean_direction_cosine": cosine,
        "mean_direction_projection_fraction":
            projection_fraction,
        "residual_fraction": residual_fraction
    })

    print(
        f"Batch {i+1:02d} | "
        f"cosine={cosine:.6f} | "
        f"projection={projection_fraction:.6%}"
    )

# --------------------------------------------------
# 4. SAVE RESULTS
# --------------------------------------------------

batch_path = os.path.join(
    OUT, "mean_direction_batch_results.csv"
)

with open(batch_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)

# --------------------------------------------------
# 5. SUMMARY
# --------------------------------------------------

values = np.array(
    [
        r["mean_direction_projection_fraction"]
        for r in rows
    ],
    dtype=np.float64
)

cosines = np.array(
    [
        r["mean_direction_cosine"]
        for r in rows
    ],
    dtype=np.float64
)

summary = {
    "num_training_gradients": N_TRAIN,
    "num_independent_gradients": N_TEST,
    "parameter_dimension": P,
    "mean_gradient_norm": mean_norm,
    "projection_fraction_mean": values.mean(),
    "projection_fraction_std": values.std(ddof=1),
    "projection_fraction_min": values.min(),
    "projection_fraction_max": values.max(),
    "mean_cosine": cosines.mean(),
    "mean_absolute_cosine": np.abs(cosines).mean(),
    "positive_cosine_batches": int(np.sum(cosines > 0)),
    "negative_cosine_batches": int(np.sum(cosines < 0)),
}

summary_path = os.path.join(
    OUT, "mean_direction_summary.csv"
)

with open(summary_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(summary.keys())
    )
    writer.writeheader()
    writer.writerow(summary)

# --------------------------------------------------
# 6. FINAL REPORT
# --------------------------------------------------

print("\n" + "=" * 70)
print("MEAN-GRADIENT DIRECTION SUMMARY")
print("=" * 70)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nOutput:", OUT)
print("Original V2 files: READ ONLY")
print("Analysis complete: PASS")
