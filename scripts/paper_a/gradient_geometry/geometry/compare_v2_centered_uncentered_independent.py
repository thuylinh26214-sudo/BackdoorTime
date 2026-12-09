import os
import csv
import numpy as np

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE = "experiments/clean_gradient_subspace_v2"

TRAIN_PATH = os.path.join(
    BASE, "clean_gradients_float32.dat"
)

TEST_DIR = os.path.join(
    BASE, "independent_gradient_collection_v1"
)

TEST_PATH = os.path.join(
    TEST_DIR, "independent_gradients_float32.dat"
)

TEST_INDEX_PATH = os.path.join(
    TEST_DIR, "independent_sample_indices.npy"
)

SOURCE_INDEX_PATH = os.path.join(
    BASE,
    "independent_validation_test2",
    "independent_sample_indices_test2.npy"
)

TRAIN_INDEX_PATH = os.path.join(
    BASE, "sample_indices.npy"
)

STATUS_PATH = os.path.join(
    TEST_DIR, "run_status.txt"
)

OUT = os.path.join(
    BASE,
    "independent_centered_uncentered_comparison_v1"
)

N = 80
M = 20
P = 13906278

BATCH_SIZE = 4
RANKS = [5, 10, 20, 30]

CHUNK_SIZE = 131072

TRAIN_BYTES = N * P * 4
TEST_BYTES = M * P * 4


# ============================================================
# 2. PREFLIGHT
# ============================================================

print("=" * 72)
print("CENTERED VS UNCENTERED INDEPENDENT VALIDATION")
print("=" * 72)

required = [
    TRAIN_PATH,
    TEST_PATH,
    TEST_INDEX_PATH,
    SOURCE_INDEX_PATH,
    TRAIN_INDEX_PATH,
    STATUS_PATH
]

for path in required:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

if os.path.exists(OUT):
    raise FileExistsError(
        "Refusing to overwrite existing output: " + OUT
    )

with open(STATUS_PATH) as f:
    status = f.read().strip()

if status != "COMPLETE":
    raise RuntimeError("Independent collection is incomplete")

if os.path.getsize(TRAIN_PATH) != TRAIN_BYTES:
    raise RuntimeError("Training gradient file size mismatch")

if os.path.getsize(TEST_PATH) != TEST_BYTES:
    raise RuntimeError("Independent gradient file size mismatch")

train_indices = np.load(TRAIN_INDEX_PATH)
test_indices = np.load(TEST_INDEX_PATH)
source_indices = np.load(SOURCE_INDEX_PATH)

if not np.array_equal(test_indices, source_indices):
    raise RuntimeError("Independent indices do not match Test 2")

if len(np.intersect1d(train_indices, test_indices)) != 0:
    raise RuntimeError("Training/test index overlap")

print("Training matrix: ", (N, P))
print("Independent matrix:", (M, P))
print("Sample indices: PASS")
print("Collection status: COMPLETE")


# ============================================================
# 3. LOAD MEMMAP READ-ONLY
# ============================================================

G = np.memmap(
    TRAIN_PATH,
    dtype=np.float32,
    mode="r",
    shape=(N, P)
)

T = np.memmap(
    TEST_PATH,
    dtype=np.float32,
    mode="r",
    shape=(M, P)
)

print("\nTraining gradients: READ ONLY")
print("Independent gradients: READ ONLY")


# ============================================================
# 4. CONSTRUCT GRAM AND CROSS-GRAM
# ============================================================

print("\nConstructing training Gram and independent cross-Gram...")

K = np.zeros((N, N), dtype=np.float64)

Q = np.zeros((N, M), dtype=np.float64)

test_norm_sq = np.zeros(M, dtype=np.float64)

num_chunks = (P + CHUNK_SIZE - 1) // CHUNK_SIZE

for chunk_id, start in enumerate(
    range(0, P, CHUNK_SIZE), start=1
):
    end = min(start + CHUNK_SIZE, P)

    gb = np.asarray(
        G[:, start:end],
        dtype=np.float64
    )

    tb = np.asarray(
        T[:, start:end],
        dtype=np.float64
    )

    if not np.isfinite(gb).all():
        raise RuntimeError("Non-finite training gradient")

    if not np.isfinite(tb).all():
        raise RuntimeError("Non-finite independent gradient")

    K += gb @ gb.T

    Q += gb @ tb.T

    test_norm_sq += np.sum(tb * tb, axis=1)

    print(
        f"Chunk {chunk_id}/{num_chunks} "
        f"| columns {start}:{end}"
    )

K = 0.5 * (K + K.T)

if not np.isfinite(K).all():
    raise RuntimeError("Invalid training Gram")

if not np.isfinite(Q).all():
    raise RuntimeError("Invalid cross-Gram")

if np.any(test_norm_sq <= 0):
    raise RuntimeError("Zero independent gradient")

print("\nGram construction: PASS")


# ============================================================
# 5. CONSTRUCT CENTERED GRAM AND CROSS-GRAM
# ============================================================

print("\nConstructing centered Gram...")

row_mean = K.mean(axis=1)

grand_mean = K.mean()

K_centered = (
    K
    - row_mean[:, None]
    - row_mean[None, :]
    + grand_mean
)

K_centered = 0.5 * (
    K_centered + K_centered.T
)

# H @ T.T = (G - mean(G)) @ T.T
Q_centered = (
    Q - Q.mean(axis=0, keepdims=True)
)

centered_symmetry_error = float(
    np.max(np.abs(K_centered - K_centered.T))
)

print("Centered symmetry error:", centered_symmetry_error)

if centered_symmetry_error > 1e-8:
    raise RuntimeError("Centered Gram symmetry failed")


# ============================================================
# 6. EIGENVALUE DECOMPOSITION
# ============================================================

def decompose(K_matrix, name):

    eigenvalues, eigenvectors = np.linalg.eigh(
        K_matrix
    )

    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    scale = max(float(eigenvalues[0]), 1.0)

    if eigenvalues.min() < -1e-7 * scale:
        raise RuntimeError(
            f"{name}: materially negative eigenvalue"
        )

    eigenvalues = np.maximum(eigenvalues, 0.0)

    threshold = max(
        eigenvalues[0] * 1e-10,
        1e-12
    )

    numerical_rank = int(
        np.sum(eigenvalues > threshold)
    )

    if numerical_rank < max(RANKS):
        raise RuntimeError(
            f"{name}: insufficient numerical rank"
        )

    total_energy = eigenvalues.sum()

    explained = eigenvalues / total_energy

    cumulative = np.cumsum(explained)

    print("\n", name)
    print("Numerical rank:", numerical_rank)
    print("Total energy:", total_energy)
    print("Top-1 EVR:", explained[0])
    print("Top-5 cumulative:", cumulative[4])
    print("Top-10 cumulative:", cumulative[9])
    print("Top-20 cumulative:", cumulative[19])
    print("Top-30 cumulative:", cumulative[29])

    return {
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "explained": explained,
        "cumulative": cumulative,
        "numerical_rank": numerical_rank,
        "total_energy": total_energy
    }


raw = decompose(K, "UNCENTERED")

centered = decompose(
    K_centered,
    "CENTERED"
)


# ============================================================
# 7. BUILD GRAM-SPACE ORTHONORMAL BASIS
# ============================================================

def make_basis(eigensystem, K_matrix, name):

    values = eigensystem["eigenvalues"]
    vectors = eigensystem["eigenvectors"]

    lam = values[:max(RANKS)]
    V = vectors[:, :max(RANKS)]

    if np.any(lam <= 0):
        raise RuntimeError(
            f"{name}: invalid selected eigenvalues"
        )

    W = V / np.sqrt(lam)[None, :]

    identity = np.eye(max(RANKS))

    basis_gram = W.T @ K_matrix @ W

    error = float(
        np.max(np.abs(basis_gram - identity))
    )

    print(
        f"{name} orthonormality error:",
        error
    )

    if error > 1e-6:
        raise RuntimeError(
            f"{name}: orthonormality validation failed"
        )

    return W, error


W_raw, raw_orth_error = make_basis(
    raw, K, "UNCENTERED"
)

W_centered, centered_orth_error = make_basis(
    centered, K_centered, "CENTERED"
)


# ============================================================
# 8. PROJECT INDEPENDENT GRADIENTS
# ============================================================

def evaluate_basis(
    name,
    W,
    cross_gram,
    orth_error
):

    coefficients = W.T @ cross_gram

    results = {}

    for rank in RANKS:

        projected_energy = np.sum(
            coefficients[:rank, :] ** 2,
            axis=0
        )

        total_energy = test_norm_sq

        fraction = projected_energy / total_energy

        if np.any(fraction < -1e-8):
            raise RuntimeError("Negative projection energy")

        if np.any(fraction > 1.00001):
            raise RuntimeError(
                f"{name} rank {rank}: projection exceeds total energy"
            )

        residual_energy = total_energy - projected_energy

        if np.any(residual_energy < -1e-6 * total_energy):
            raise RuntimeError("Negative residual energy")

        residual_energy = np.maximum(
            residual_energy, 0.0
        )

        residual_fraction = residual_energy / total_energy

        results[rank] = {
            "projected_energy": projected_energy,
            "projected_fraction": fraction,
            "residual_energy": residual_energy,
            "residual_fraction": residual_fraction,
            "orth_error": orth_error
        }

    return results


raw_results = evaluate_basis(
    "UNCENTERED",
    W_raw,
    Q,
    raw_orth_error
)

centered_results = evaluate_basis(
    "CENTERED",
    W_centered,
    Q_centered,
    centered_orth_error
)


# ============================================================
# 9. BATCH-LEVEL RESULTS
# ============================================================

batch_rows = []

for name, results in [
    ("uncentered", raw_results),
    ("centered", centered_results)
]:

    for rank in RANKS:

        metrics = results[rank]

        for i in range(M):

            indices = test_indices[
                i * BATCH_SIZE:(i + 1) * BATCH_SIZE
            ]

            total = test_norm_sq[i]

            projected = metrics["projected_energy"][i]

            residual = metrics["residual_energy"][i]

            batch_rows.append({
                "test_batch_id": i + 1,
                "test_sample_indices": ";".join(
                    str(int(v)) for v in indices
                ),
                "basis": name,
                "rank": rank,
                "gradient_norm": np.sqrt(total),
                "projected_energy": projected,
                "projected_norm": np.sqrt(projected),
                "projection_energy_fraction":
                    metrics["projected_fraction"][i],
                "residual_energy": residual,
                "residual_norm": np.sqrt(residual),
                "residual_energy_fraction":
                    metrics["residual_fraction"][i],
                "orthonormality_error":
                    metrics["orth_error"]
            })


# ============================================================
# 10. SUMMARY RESULTS
# ============================================================

summary_rows = []

def stats(values):
    values = np.asarray(values, dtype=np.float64)

    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "min": float(values.min()),
        "max": float(values.max())
    }


summary_lookup = {}

for name, results in [
    ("uncentered", raw_results),
    ("centered", centered_results)
]:

    for rank in RANKS:

        metrics = results[rank]

        projection_stats = stats(
            metrics["projected_fraction"]
        )

        residual_stats = stats(
            metrics["residual_fraction"]
        )

        row = {
            "basis": name,
            "rank": rank,
            "num_independent_batches": M,
            "projection_fraction_mean":
                projection_stats["mean"],
            "projection_fraction_std":
                projection_stats["std"],
            "projection_fraction_min":
                projection_stats["min"],
            "projection_fraction_max":
                projection_stats["max"],
            "residual_fraction_mean":
                residual_stats["mean"],
            "residual_fraction_std":
                residual_stats["std"],
            "residual_fraction_min":
                residual_stats["min"],
            "residual_fraction_max":
                residual_stats["max"],
            "orthonormality_error":
                metrics["orth_error"]
        }

        summary_rows.append(row)

        summary_lookup[(name, rank)] = metrics


# ============================================================
# 11. PAIRED COMPARISON
# ============================================================

paired_rows = []
paired_summary = []

for rank in RANKS:

    raw_fraction = raw_results[rank]["projected_fraction"]

    centered_fraction = (
        centered_results[rank]["projected_fraction"]
    )

    difference = centered_fraction - raw_fraction

    difference_stats = stats(difference)

    paired_summary.append({
        "rank": rank,
        "num_batches": M,
        "centered_minus_uncentered_mean":
            difference_stats["mean"],
        "paired_difference_std":
            difference_stats["std"],
        "paired_difference_min":
            difference_stats["min"],
        "paired_difference_max":
            difference_stats["max"],
        "centered_better_batches":
            int(np.sum(difference > 0)),
        "uncentered_better_batches":
            int(np.sum(difference < 0)),
        "equal_batches":
            int(np.sum(difference == 0))
    })

    for i in range(M):

        paired_rows.append({
            "test_batch_id": i + 1,
            "rank": rank,
            "uncentered_projection_fraction":
                raw_fraction[i],
            "centered_projection_fraction":
                centered_fraction[i],
            "centered_minus_uncentered":
                difference[i]
        })


# ============================================================
# 12. EIGENVALUE REPORT
# ============================================================

eigen_rows = []

for i in range(N):

    eigen_rows.append({
        "component": i + 1,
        "uncentered_eigenvalue":
            raw["eigenvalues"][i],
        "uncentered_explained_variance":
            raw["explained"][i],
        "uncentered_cumulative":
            raw["cumulative"][i],
        "centered_eigenvalue":
            centered["eigenvalues"][i],
        "centered_explained_variance":
            centered["explained"][i],
        "centered_cumulative":
            centered["cumulative"][i]
    })


# ============================================================
# 13. SAVE RESULTS — NEVER OVERWRITE
# ============================================================

os.makedirs(OUT, exist_ok=False)


def save_csv(filename, rows):

    if not rows:
        raise RuntimeError("Empty output: " + filename)

    path = os.path.join(OUT, filename)

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


save_csv(
    "independent_projection_batches.csv",
    batch_rows
)

save_csv(
    "independent_projection_summary.csv",
    summary_rows
)

save_csv(
    "paired_centered_uncentered.csv",
    paired_rows
)

save_csv(
    "paired_comparison_summary.csv",
    paired_summary
)

save_csv(
    "eigenvalue_comparison.csv",
    eigen_rows
)


# ============================================================
# 14. SUMMARY TEXT
# ============================================================

with open(
    os.path.join(OUT, "experiment_summary.txt"),
    "w"
) as f:

    f.write("CENTERED VS UNCENTERED INDEPENDENT VALIDATION\n")
    f.write("=" * 65 + "\n")

    f.write(f"Training gradients: {N}\n")
    f.write(f"Independent gradients: {M}\n")
    f.write(f"Parameter dimension: {P}\n")
    f.write(f"Ranks: {RANKS}\n")

    f.write(
        f"Uncentered numerical rank: "
        f"{raw['numerical_rank']}\n"
    )

    f.write(
        f"Centered numerical rank: "
        f"{centered['numerical_rank']}\n"
    )

    f.write(
        f"Uncentered orthonormality error: "
        f"{raw_orth_error}\n"
    )

    f.write(
        f"Centered orthonormality error: "
        f"{centered_orth_error}\n"
    )

    f.write("\nPAIRED COMPARISON\n")

    for row in paired_summary:

        f.write(
            f"\nRank {row['rank']}\n"
            f"Centered - Uncentered mean: "
            f"{row['centered_minus_uncentered_mean']:.8f}\n"
            f"Paired difference std: "
            f"{row['paired_difference_std']:.8f}\n"
            f"Centered better batches: "
            f"{row['centered_better_batches']}\n"
            f"Uncentered better batches: "
            f"{row['uncentered_better_batches']}\n"
        )


# ============================================================
# 15. FINAL REPORT
# ============================================================

print("\n" + "=" * 72)
print("INDEPENDENT CENTERED VS UNCENTERED VALIDATION COMPLETE")
print("=" * 72)

print("\nPROJECTION ENERGY FRACTIONS")

for row in summary_rows:

    print(
        f"{row['basis']:12s} "
        f"rank={row['rank']:2d} | "
        f"projection={row['projection_fraction_mean']:.6f} "
        f"+/- {row['projection_fraction_std']:.6f} | "
        f"residual={row['residual_fraction_mean']:.6f}"
    )

print("\nPAIRED DIFFERENCES")

for row in paired_summary:

    print(
        f"rank={row['rank']:2d} | "
        f"centered - uncentered="
        f"{row['centered_minus_uncentered_mean']:.6f} | "
        f"centered better="
        f"{row['centered_better_batches']}/20"
    )

print("\nSAFETY")
print("Training gradients read-only: PASS")
print("Independent gradients read-only: PASS")
print("Original sample indices preserved: PASS")
print("Gram symmetry: PASS")
print("Both basis orthonormality checks: PASS")
print("Projection energy validation: PASS")

print("\nOUTPUT DIRECTORY:")
print(OUT)

print("\nALL EXPERIMENTS COMPLETE")
