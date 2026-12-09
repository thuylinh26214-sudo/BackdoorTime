import os
import csv
import numpy as np

BASE = "experiments/clean_gradient_subspace_v2"

TRAIN_PATH = os.path.join(
    BASE, "clean_gradients_float32.dat"
)

OUT = os.path.join(
    BASE, "hybrid_uncentered_subspace_geometry_v1"
)

N = 80
P = 13906278
CHUNK = 250000
RANKS = [5, 10, 20, 30]
MAX_RANK = max(RANKS)

print("=" * 70)
print("HYBRID VS UNCENTERED PRINCIPAL ANGLE ANALYSIS")
print("=" * 70)

if not os.path.isfile(TRAIN_PATH):
    raise FileNotFoundError(TRAIN_PATH)

if os.path.exists(OUT):
    raise FileExistsError(
        "Refusing to overwrite: " + OUT
    )

if os.path.getsize(TRAIN_PATH) != N * P * 4:
    raise RuntimeError("Gradient file size mismatch")

G = np.memmap(
    TRAIN_PATH,
    dtype=np.float32,
    mode="r",
    shape=(N, P)
)

# --------------------------------------------------
# 1. MEAN GRADIENT
# --------------------------------------------------

print("\nComputing mean gradient...")

mean_gradient = np.zeros(P, dtype=np.float64)

for start in range(0, P, CHUNK):
    end = min(start + CHUNK, P)

    block = np.asarray(
        G[:, start:end],
        dtype=np.float64
    )

    if not np.isfinite(block).all():
        raise RuntimeError("Non-finite gradients")

    mean_gradient[start:end] = block.mean(axis=0)

mean_norm = np.linalg.norm(mean_gradient)

if mean_norm <= 0:
    raise RuntimeError("Invalid mean gradient")

mean_direction = mean_gradient / mean_norm

# --------------------------------------------------
# 2. GRAM MATRICES
# --------------------------------------------------

print("\nBuilding Gram matrices...")

K_raw = np.zeros((N, N), dtype=np.float64)
K_centered = np.zeros((N, N), dtype=np.float64)

q_mean = np.zeros(N, dtype=np.float64)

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

    q_mean += centered @ mean_direction[start:end]

    print(f"Chunk {chunk_id} complete")

K_raw = 0.5 * (K_raw + K_raw.T)
K_centered = 0.5 * (K_centered + K_centered.T)

# --------------------------------------------------
# 3. EIGENDECOMPOSITION
# --------------------------------------------------

def decompose(K, name):

    values, vectors = np.linalg.eigh(K)

    order = np.argsort(values)[::-1]

    values = values[order]
    vectors = vectors[:, order]

    if values.min() < -1e-7:
        raise RuntimeError(
            f"{name}: negative eigenvalue"
        )

    values = np.maximum(values, 0.0)

    threshold = max(values[0] * 1e-12, 1e-12)

    numerical_rank = int(
        np.sum(values > threshold)
    )

    if numerical_rank < MAX_RANK:
        raise RuntimeError(
            f"{name}: insufficient rank"
        )

    return values, vectors, numerical_rank


eval_raw, V_raw, rank_raw = decompose(
    K_raw, "Raw"
)

eval_center, V_center, rank_center = decompose(
    K_centered, "Centered"
)

W_raw = (
    V_raw[:, :MAX_RANK]
    / np.sqrt(eval_raw[:MAX_RANK])[None, :]
)

W_center = (
    V_center[:, :MAX_RANK]
    / np.sqrt(eval_center[:MAX_RANK])[None, :]
)

# Verify centered eigenvectors are orthogonal to ones.
nullspace_error = np.max(
    np.abs(
        np.ones(N) @ W_center
    )
)

print("\nRaw numerical rank:", rank_raw)
print("Centered numerical rank:", rank_center)
print("Centered nullspace error:", nullspace_error)

if nullspace_error > 1e-7:
    raise RuntimeError(
        "Centered eigenvectors are not orthogonal to mean coefficients"
    )

# --------------------------------------------------
# 4. CONSTRUCT HYBRID AND COMPARE SUBSPACES
# --------------------------------------------------

mean_coeff = (
    V_center[:, :MAX_RANK].T @ q_mean
) / np.sqrt(eval_center[:MAX_RANK])

mean_raw_coeff = (
    np.ones(N, dtype=np.float64)
    / (N * mean_norm)
)

rows = []

for r in RANKS:

    print(f"\nAnalyzing rank {r}...")

    base = r - 1

    # Mean direction projection coefficients
    a = mean_coeff[:base]

    # Residual mean direction norm squared
    residual_norm_sq = 1.0 - np.dot(a, a)

    if residual_norm_sq <= 1e-10:
        raise RuntimeError(
            f"Invalid residual mean norm at rank {r}"
        )

    # Coefficient representation of orthogonalized mean.
    residual_coeff = (
        mean_raw_coeff
        - W_center[:, :base] @ a
    )

    residual_coeff /= np.sqrt(residual_norm_sq)

    # Hybrid basis in Gram-space representation.
    B = np.column_stack([
        W_center[:, :base],
        residual_coeff
    ])

    # Verify hybrid orthonormality.
    hybrid_gram = B.T @ K_raw @ B

    orth_error = np.max(
        np.abs(hybrid_gram - np.eye(r))
    )

    if orth_error > 1e-7:
        raise RuntimeError(
            f"Hybrid orthonormality failed at rank {r}: "
            f"{orth_error}"
        )

    # Cross-Gram matrix between Raw and Hybrid.
    cross = (
        W_raw[:, :r].T
        @ K_raw
        @ B
    )

    singular_values = np.linalg.svd(
        cross,
        compute_uv=False
    )

    singular_values = np.clip(
        singular_values, 0.0, 1.0
    )

    angles = np.degrees(
        np.arccos(singular_values)
    )

    chordal = np.sqrt(
        np.sum(1.0 - singular_values ** 2)
    )

    projection_distance = np.sqrt(2.0) * chordal

    rows.append({
        "rank": r,
        "max_principal_angle_deg": angles.max(),
        "mean_principal_angle_deg": angles.mean(),
        "min_principal_angle_deg": angles.min(),
        "chordal_distance": chordal,
        "projection_frobenius_distance":
            projection_distance,
        "hybrid_orthonormality_error": orth_error,
        "mean_overlap_with_centered":
            np.sum(a ** 2),
        "mean_residual_norm_sq":
            residual_norm_sq
    })

    print(
        f"Rank {r} | "
        f"max angle={angles.max():.6f} | "
        f"mean angle={angles.mean():.6f} | "
        f"chordal={chordal:.6f} | "
        f"orth_error={orth_error:.3e}"
    )

# --------------------------------------------------
# 5. SAVE
# --------------------------------------------------

os.makedirs(OUT)

summary_path = os.path.join(
    OUT, "hybrid_uncentered_principal_angles.csv"
)

with open(summary_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)

print("Output:", OUT)
print("Training gradients: READ ONLY")
print("Original V2 files: NOT MODIFIED")
print("Hybrid orthonormality: PASS")
print("Principal angle analysis: PASS")
