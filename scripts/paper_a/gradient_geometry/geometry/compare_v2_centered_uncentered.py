import os
import csv
import numpy as np

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = "experiments/clean_gradient_subspace_v2"

N = 80
P = 13_906_278
CHUNK_SIZE = 250_000
RANKS = [5, 10, 20, 30]

G_PATH = os.path.join(
    ROOT, "clean_gradients_float32.dat"
)

K_PATH = os.path.join(
    ROOT, "clean_gradient_gram.npy"
)

OUT_DIR = os.path.join(
    ROOT, "centered_uncentered_comparison_v1"
)

if os.path.exists(OUT_DIR):
    raise FileExistsError(
        f"Output already exists: {OUT_DIR}. "
        "Preserve previous results."
    )

for path in [G_PATH, K_PATH]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

print("=" * 72)
print("V2 CENTERED VS UNCENTERED COMPARISON")
print("=" * 72)

# ============================================================
# 2. LOAD ORIGINAL DATA - READ ONLY
# ============================================================

G = np.memmap(
    G_PATH,
    dtype=np.float32,
    mode="r",
    shape=(N, P)
)

K_unc = np.load(K_PATH).astype(np.float64)

if K_unc.shape != (N, N):
    raise RuntimeError("Unexpected Gram matrix shape")

if not np.isfinite(K_unc).all():
    raise RuntimeError("Non-finite Gram matrix")

K_unc = 0.5 * (K_unc + K_unc.T)

print("Gradient matrix:", G.shape)
print("Gram matrix:", K_unc.shape)

# ============================================================
# 3. CONSTRUCT CENTERED GRAM MATRIX
# ============================================================

print("\nConstructing centered Gram matrix...")

one = np.ones(N, dtype=np.float64)

H = np.eye(N, dtype=np.float64) - (
    np.outer(one, one) / N
)

K_centered = H @ K_unc @ H

K_centered = 0.5 * (
    K_centered + K_centered.T
)

if not np.isfinite(K_centered).all():
    raise RuntimeError("Non-finite centered Gram matrix")

print("Centered Gram constructed.")

print(
    "Centered Gram symmetry error:",
    np.max(np.abs(K_centered - K_centered.T))
)

# ============================================================
# 4. MEAN GRADIENT ENERGY ANALYSIS
# ============================================================

print("\nAnalyzing mean-gradient energy...")

total_energy = float(np.trace(K_unc))

mean_component_energy = float(
    one @ K_unc @ one / N
)

centered_energy = float(
    np.trace(K_centered)
)

mean_energy_fraction = (
    mean_component_energy / total_energy
)

centered_energy_fraction = (
    centered_energy / total_energy
)

print("Uncentered total energy:", total_energy)
print("Mean component energy:", mean_component_energy)
print("Centered energy:", centered_energy)
print(
    "Mean energy fraction:",
    mean_energy_fraction
)
print(
    "Centered energy fraction:",
    centered_energy_fraction
)

if not np.isclose(
    total_energy,
    mean_component_energy + centered_energy,
    rtol=1e-7,
    atol=1e-5
):
    raise RuntimeError(
        "Energy decomposition validation failed"
    )

# ============================================================
# 5. EIGENVALUE DECOMPOSITION
# ============================================================

def eigendecompose(K, name):

    print(f"\nEigendecomposition: {name}")

    eigenvalues, eigenvectors = np.linalg.eigh(K)

    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    if eigenvalues[0] <= 0:
        raise RuntimeError(
            f"{name}: no positive eigenvalues"
        )

    negative_tolerance = max(
        eigenvalues[0] * 1e-10,
        1e-12
    )

    if eigenvalues[-1] < -negative_tolerance:
        raise RuntimeError(
            f"{name}: materially negative eigenvalue"
        )

    eigenvalues = np.maximum(eigenvalues, 0.0)

    numerical_tolerance = max(
        eigenvalues[0] * 1e-12,
        1e-14
    )

    positive_rank = int(
        np.sum(eigenvalues > numerical_tolerance)
    )

    total = float(eigenvalues.sum())

    explained = eigenvalues / total
    cumulative = np.cumsum(explained)

    print("Positive numerical rank:", positive_rank)
    print("Total energy:", total)
    print("Top-1 explained variance:", explained[0])
    print("Top-5 cumulative:", cumulative[4])
    print("Top-10 cumulative:", cumulative[9])
    print("Top-20 cumulative:", cumulative[19])
    print("Top-30 cumulative:", cumulative[29])

    return (
        eigenvalues,
        eigenvectors,
        explained,
        cumulative,
        positive_rank
    )


(
    eval_unc,
    evec_unc,
    evr_unc,
    cum_unc,
    rank_unc
) = eigendecompose(K_unc, "UNCENTERED")

(
    eval_c,
    evec_c,
    evr_c,
    cum_c,
    rank_c
) = eigendecompose(K_centered, "CENTERED")

# ============================================================
# 6. PARAMETER-SPACE ORTHONORMALITY VALIDATION
# ============================================================

def orthonormality_error(K, eigenvalues, eigenvectors, rank):

    V = eigenvectors[:, :rank]
    lam = eigenvalues[:rank]

    normalized = (
        V.T @ K @ V
    ) / np.sqrt(
        lam[:, None] * lam[None, :]
    )

    identity = np.eye(rank)

    return float(
        np.linalg.norm(
            normalized - identity,
            ord="fro"
        )
    )


# ============================================================
# 7. PRINCIPAL ANGLE COMPARISON
# ============================================================

print("\nComparing parameter-space subspaces...")

# G_centered = H @ G
#
# Cross Gram:
# G @ G_centered.T = K_unc @ H
#
# No parameter-space basis of size P x rank
# needs to be materialized.

cross_gram = K_unc @ H

result_rows = []

for rank in RANKS:

    if rank > rank_unc or rank > rank_c:
        raise RuntimeError(
            f"Rank {rank} exceeds numerical rank"
        )

    Vu = evec_unc[:, :rank]
    Vc = evec_c[:, :rank]

    lu = eval_unc[:rank]
    lc = eval_c[:rank]

    inv_sqrt_u = 1.0 / np.sqrt(lu)
    inv_sqrt_c = 1.0 / np.sqrt(lc)

    cross = (
        inv_sqrt_u[:, None]
        * (Vu.T @ cross_gram @ Vc)
        * inv_sqrt_c[None, :]
    )

    singular_values = np.linalg.svd(
        cross,
        compute_uv=False
    )

    singular_values = np.clip(
        singular_values,
        0.0,
        1.0
    )

    angles = np.degrees(
        np.arccos(singular_values)
    )

    chordal = float(
        np.sqrt(
            np.sum(1.0 - singular_values ** 2)
        )
    )

    projection_distance = float(
        np.sqrt(2.0) * chordal
    )

    ortho_unc = orthonormality_error(
        K_unc,
        eval_unc,
        evec_unc,
        rank
    )

    ortho_c = orthonormality_error(
        K_centered,
        eval_c,
        evec_c,
        rank
    )

    row = {
        "rank": rank,
        "uncentered_cumulative_evr": float(cum_unc[rank - 1]),
        "centered_cumulative_evr": float(cum_c[rank - 1]),
        "uncentered_top_eigenvalue": float(eval_unc[0]),
        "centered_top_eigenvalue": float(eval_c[0]),
        "max_principal_angle_deg": float(np.max(angles)),
        "mean_principal_angle_deg": float(np.mean(angles)),
        "min_principal_angle_deg": float(np.min(angles)),
        "chordal_distance": chordal,
        "projection_frobenius_distance": projection_distance,
        "uncentered_orthonormality_error": ortho_unc,
        "centered_orthonormality_error": ortho_c
    }

    result_rows.append(row)

    print("\n" + "-" * 60)
    print("RANK:", rank)

    for key, value in row.items():
        if key != "rank":
            print(f"{key}: {value:.10f}")

# ============================================================
# 8. SAVE EIGENVALUE REPORT
# ============================================================

eigenvalue_rows = []

for i in range(N):

    eigenvalue_rows.append({
        "component": i + 1,
        "uncentered_eigenvalue": float(eval_unc[i]),
        "centered_eigenvalue": float(eval_c[i]),
        "uncentered_explained_variance": float(evr_unc[i]),
        "centered_explained_variance": float(evr_c[i]),
        "uncentered_cumulative_variance": float(cum_unc[i]),
        "centered_cumulative_variance": float(cum_c[i])
    })

# ============================================================
# 9. SAVE RESULTS WITHOUT OVERWRITING
# ============================================================

os.makedirs(OUT_DIR, exist_ok=False)

comparison_path = os.path.join(
    OUT_DIR,
    "centered_uncentered_rank_comparison.csv"
)

eigenvalue_path = os.path.join(
    OUT_DIR,
    "centered_uncentered_eigenvalues.csv"
)

summary_path = os.path.join(
    OUT_DIR,
    "centered_uncentered_summary.txt"
)

with open(comparison_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(result_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(result_rows)


with open(eigenvalue_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(eigenvalue_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(eigenvalue_rows)


with open(summary_path, "w") as f:

    f.write("CENTERED VS UNCENTERED V2 COMPARISON\n")
    f.write("=" * 60 + "\n")

    f.write(f"Observations: {N}\n")
    f.write(f"Parameters: {P}\n")

    f.write(
        f"Uncentered numerical rank: {rank_unc}\n"
    )

    f.write(
        f"Centered numerical rank: {rank_c}\n"
    )

    f.write(
        f"Mean energy fraction: {mean_energy_fraction:.12f}\n"
    )

    f.write(
        f"Centered energy fraction: {centered_energy_fraction:.12f}\n"
    )

    f.write("\nRANK COMPARISON\n")

    for row in result_rows:
        f.write("\n" + str(row) + "\n")


# ============================================================
# 10. FINAL REPORT
# ============================================================

print("\n" + "=" * 72)
print("CENTERED VS UNCENTERED ANALYSIS COMPLETE")
print("=" * 72)

print("Output directory:", OUT_DIR)
print("Rank comparison:", comparison_path)
print("Eigenvalue report:", eigenvalue_path)
print("Summary:", summary_path)

print("\nORIGINAL V2 FILES WERE NOT MODIFIED.")
print("ALL CHECKS PASSED.")
