import os
import csv
import numpy as np

BASE = "experiments/clean_gradient_subspace_v2"

TRAIN_PATH = os.path.join(
    BASE, "clean_gradients_float32.dat"
)

TEST_PATH = os.path.join(
    BASE,
    "independent_gradient_collection_v1",
    "independent_gradients_float32.dat"
)

INDEX_PATH = os.path.join(
    BASE,
    "independent_gradient_collection_v1",
    "independent_sample_indices.npy"
)

TEST2_INDEX_PATH = os.path.join(
    BASE,
    "independent_validation_test2",
    "independent_sample_indices_test2.npy"
)

OUT = os.path.join(
    BASE,
    "orthogonalized_mean_contribution_v1"
)

N = 80
M = 20
P = 13906278
CHUNK = 250000
RANKS = [5, 10, 20, 30]
MAX_RANK = max(RANKS)

print("=" * 75)
print("ORTHOGONALIZED MEAN-GRADIENT CONTRIBUTION ANALYSIS")
print("=" * 75)

# ============================================================
# 1. PREFLIGHT
# ============================================================

for path in [
    TRAIN_PATH,
    TEST_PATH,
    INDEX_PATH,
    TEST2_INDEX_PATH
]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

if os.path.exists(OUT):
    raise FileExistsError(
        "Refusing to overwrite existing output: " + OUT
    )

if os.path.getsize(TRAIN_PATH) != N * P * 4:
    raise RuntimeError("Training gradient file size mismatch")

if os.path.getsize(TEST_PATH) != M * P * 4:
    raise RuntimeError("Test gradient file size mismatch")

indices = np.load(INDEX_PATH)
test2_indices = np.load(TEST2_INDEX_PATH)

if not np.array_equal(indices, test2_indices):
    raise RuntimeError("Test 2 indices mismatch")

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

print("Training gradients:", G.shape)
print("Independent gradients:", T.shape)
print("Index verification: PASS")

# ============================================================
# 2. COMPUTE MEAN GRADIENT
# ============================================================

print("\nComputing mean gradient...")

mean_gradient = np.zeros(P, dtype=np.float64)

for start in range(0, P, CHUNK):
    end = min(start + CHUNK, P)

    block = np.asarray(
        G[:, start:end],
        dtype=np.float64
    )

    if not np.isfinite(block).all():
        raise RuntimeError("Non-finite training gradient")

    mean_gradient[start:end] = block.mean(axis=0)

mean_norm = np.linalg.norm(mean_gradient)

if mean_norm <= 0 or not np.isfinite(mean_norm):
    raise RuntimeError("Invalid mean gradient")

mean_direction = mean_gradient / mean_norm

print("Mean gradient norm:", mean_norm)

# ============================================================
# 3. BUILD RAW AND CENTERED GRAM MATRICES
# ============================================================

print("\nBuilding Gram matrices...")

K_raw = np.zeros((N, N), dtype=np.float64)
K_centered = np.zeros((N, N), dtype=np.float64)

for chunk_id, start in enumerate(
    range(0, P, CHUNK), start=1
):
    end = min(start + CHUNK, P)

    block = np.asarray(
        G[:, start:end],
        dtype=np.float64
    )

    centered = (
        block - mean_gradient[start:end][None, :]
    )

    K_raw += block @ block.T
    K_centered += centered @ centered.T

    print(
        f"Gram chunk {chunk_id}/"
        f"{(P + CHUNK - 1) // CHUNK}"
    )

K_raw = 0.5 * (K_raw + K_raw.T)
K_centered = 0.5 * (K_centered + K_centered.T)

# ============================================================
# 4. EIGENDECOMPOSITION
# ============================================================

print("\nComputing eigendecompositions...")

def decompose(K, name):

    eigenvalues, eigenvectors = np.linalg.eigh(K)

    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    if eigenvalues.min() < -1e-7:
        raise RuntimeError(
            f"{name}: materially negative eigenvalue"
        )

    eigenvalues = np.maximum(eigenvalues, 0.0)

    threshold = max(
        eigenvalues[0] * 1e-12,
        1e-12
    )

    numerical_rank = int(
        np.sum(eigenvalues > threshold)
    )

    if numerical_rank < MAX_RANK:
        raise RuntimeError(
            f"{name}: insufficient numerical rank"
        )

    return eigenvalues, eigenvectors, numerical_rank


eval_raw, V_raw, rank_raw = decompose(
    K_raw, "Raw"
)

eval_center, V_center, rank_center = decompose(
    K_centered, "Centered"
)

print("Raw numerical rank:", rank_raw)
print("Centered numerical rank:", rank_center)

# ============================================================
# 5. VALIDATE ORTHONORMALITY IN GRAM SPACE
# ============================================================

W_raw = (
    V_raw[:, :MAX_RANK]
    / np.sqrt(eval_raw[:MAX_RANK])[None, :]
)

W_center = (
    V_center[:, :MAX_RANK]
    / np.sqrt(eval_center[:MAX_RANK])[None, :]
)

raw_identity = W_raw.T @ K_raw @ W_raw

center_identity = (
    W_center.T @ K_centered @ W_center
)

raw_error = np.max(
    np.abs(raw_identity - np.eye(MAX_RANK))
)

center_error = np.max(
    np.abs(center_identity - np.eye(MAX_RANK))
)

if max(raw_error, center_error) > 1e-7:
    raise RuntimeError("Orthonormality validation failed")

print("Raw orthonormality error:", raw_error)
print("Centered orthonormality error:", center_error)

# ============================================================
# 6. PROJECT MEAN DIRECTION ON CENTERED BASIS
# ============================================================

print("\nComputing mean-direction overlap...")

q_mean = np.zeros(N, dtype=np.float64)

for start in range(0, P, CHUNK):
    end = min(start + CHUNK, P)

    block = np.asarray(
        G[:, start:end],
        dtype=np.float64
    )

    centered = (
        block - mean_gradient[start:end][None, :]
    )

    q_mean += centered @ mean_direction[start:end]

mean_coeff = (
    V_center[:, :MAX_RANK].T @ q_mean
) / np.sqrt(eval_center[:MAX_RANK])

# ============================================================
# 7. ANALYZE INDEPENDENT GRADIENTS
# ============================================================

print("\nAnalyzing independent gradients...")

rows = []

for test_id in range(M):

    raw_q = np.zeros(N, dtype=np.float64)
    center_q = np.zeros(N, dtype=np.float64)

    mean_dot = 0.0
    norm_sq = 0.0

    for start in range(0, P, CHUNK):
        end = min(start + CHUNK, P)

        block = np.asarray(
            G[:, start:end],
            dtype=np.float64
        )

        centered = (
            block - mean_gradient[start:end][None, :]
        )

        t = np.asarray(
            T[test_id, start:end],
            dtype=np.float64
        )

        if not np.isfinite(t).all():
            raise RuntimeError("Non-finite independent gradient")

        raw_q += block @ t
        center_q += centered @ t

        mean_dot += np.dot(
            mean_direction[start:end], t
        )

        norm_sq += np.dot(t, t)

    if norm_sq <= 0:
        raise RuntimeError("Invalid test gradient norm")

    # Parameter-space projection coefficients
    raw_coeff = (
        V_raw[:, :MAX_RANK].T @ raw_q
    ) / np.sqrt(eval_raw[:MAX_RANK])

    center_coeff = (
        V_center[:, :MAX_RANK].T @ center_q
    ) / np.sqrt(eval_center[:MAX_RANK])

    mean_only = mean_dot ** 2 / norm_sq

    for r in RANKS:

        # ------------------------------------------------
        # A. ORIGINAL RAW BASIS
        # ------------------------------------------------

        raw_energy = np.sum(
            raw_coeff[:r] ** 2
        )

        raw_fraction = raw_energy / norm_sq

        # ------------------------------------------------
        # B. CENTERED TOP-r
        # ------------------------------------------------

        center_energy = np.sum(
            center_coeff[:r] ** 2
        )

        center_fraction = center_energy / norm_sq

        # ------------------------------------------------
        # C. CENTERED TOP-(r-1) + ORTHOGONALIZED MEAN
        # Same total dimension r
        # ------------------------------------------------

        base = r - 1

        a = mean_coeff[:base]
        c = center_coeff[:base]

        overlap_energy = np.sum(a ** 2)

        residual_norm_sq = 1.0 - overlap_energy

        if residual_norm_sq <= 1e-10:
            raise RuntimeError(
                "Mean direction has negligible residual "
                f"after centered rank {base}"
            )

        residual_dot = (
            mean_dot - np.dot(a, c)
        )

        incremental_energy = (
            residual_dot ** 2 / residual_norm_sq
        )

        matched_energy = (
            np.sum(c ** 2) + incremental_energy
        )

        matched_fraction = matched_energy / norm_sq

        # ------------------------------------------------
        # D. CENTERED TOP-r + ORTHOGONALIZED MEAN
        # Total dimension r+1
        # ------------------------------------------------

        a_r = mean_coeff[:r]
        c_r = center_coeff[:r]

        residual_norm_sq_r = (
            1.0 - np.sum(a_r ** 2)
        )

        if residual_norm_sq_r <= 1e-10:
            raise RuntimeError(
                "Invalid rank-r mean residual"
            )

        residual_dot_r = (
            mean_dot - np.dot(a_r, c_r)
        )

        incremental_r = (
            residual_dot_r ** 2 / residual_norm_sq_r
        )

        augmented_energy = (
            center_energy + incremental_r
        )

        augmented_fraction = (
            augmented_energy / norm_sq
        )

        # ------------------------------------------------
        # E. VALIDATION
        # ------------------------------------------------

        fractions = [
            raw_fraction,
            center_fraction,
            mean_only,
            matched_fraction,
            augmented_fraction
        ]

        if not np.isfinite(fractions).all():
            raise RuntimeError("Non-finite projection result")

        if min(fractions) < -1e-8:
            raise RuntimeError("Negative projection fraction")

        if max(fractions) > 1.0 + 1e-7:
            raise RuntimeError("Projection energy exceeds total")

        rows.append({
            "independent_batch": test_id + 1,
            "rank": r,
            "uncentered_fraction": raw_fraction,
            "centered_fraction": center_fraction,
            "mean_only_fraction": mean_only,
            "mean_overlap_with_centered":
                overlap_energy,
            "mean_residual_norm_sq":
                residual_norm_sq,
            "matched_augmented_fraction":
                matched_fraction,
            "augmented_rank_plus_one_fraction":
                augmented_fraction,
            "mean_increment_after_centered_r":
                incremental_r / norm_sq,
            "matched_minus_uncentered":
                matched_fraction - raw_fraction
        })

    print(
        f"Batch {test_id + 1:02d}/{M} complete"
    )

# ============================================================
# 8. SAVE BATCH RESULTS
# ============================================================

os.makedirs(OUT)

batch_path = os.path.join(
    OUT, "orthogonalized_mean_batch_results.csv"
)

with open(batch_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

# ============================================================
# 9. SUMMARY BY RANK
# ============================================================

summary_rows = []

for r in RANKS:

    selected = [
        x for x in rows
        if x["rank"] == r
    ]

    def vals(key):
        return np.array(
            [x[key] for x in selected],
            dtype=np.float64
        )

    summary_rows.append({

        "rank": r,

        "num_batches": len(selected),

        "uncentered_mean":
            vals("uncentered_fraction").mean(),

        "centered_mean":
            vals("centered_fraction").mean(),

        "mean_direction_only_mean":
            vals("mean_only_fraction").mean(),

        "mean_overlap_mean":
            vals("mean_overlap_with_centered").mean(),

        "matched_augmented_mean":
            vals("matched_augmented_fraction").mean(),

        "augmented_rank_plus_one_mean":
            vals("augmented_rank_plus_one_fraction").mean(),

        "mean_increment_after_centered_mean":
            vals("mean_increment_after_centered_r").mean(),

        "matched_minus_uncentered_mean":
            vals("matched_minus_uncentered").mean(),

        "matched_minus_uncentered_std":
            vals("matched_minus_uncentered").std(ddof=1)
    })

summary_path = os.path.join(
    OUT, "orthogonalized_mean_summary.csv"
)

with open(summary_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(summary_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary_rows)

# ============================================================
# 10. FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("ORTHOGONALIZED MEAN CONTRIBUTION SUMMARY")
print("=" * 75)

print(
    "Rank | Raw | Centered | Mean only | "
    "Matched augmented | Rank+1 augmented"
)

for x in summary_rows:

    print(
        f"{x['rank']:4d} | "
        f"{x['uncentered_mean']:.6f} | "
        f"{x['centered_mean']:.6f} | "
        f"{x['mean_direction_only_mean']:.6f} | "
        f"{x['matched_augmented_mean']:.6f} | "
        f"{x['augmented_rank_plus_one_mean']:.6f}"
    )

print("\nOutput directory:", OUT)
print("Training gradients: READ ONLY")
print("Independent gradients: READ ONLY")
print("Original V2 files: NOT MODIFIED")
print("Orthonormality: PASS")
print("Analysis: COMPLETE")
