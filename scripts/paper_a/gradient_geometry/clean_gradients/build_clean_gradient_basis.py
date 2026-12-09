
import os
import numpy as np

# ============================================================
# CONFIG
# ============================================================

BASE_DIR = "experiments/clean_gradient_subspace"

GRADIENT_PATH = os.path.join(
    BASE_DIR, "clean_gradients_float32.dat"
)

EIGEN_PATH = os.path.join(
    BASE_DIR, "clean_gradient_eigensystem.npz"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "basis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

N = 20
K_VALUES = [11, 15]
CHUNK_SIZE = 250_000

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("BUILD CLEAN-GRADIENT BASIS")
print("=" * 65)

eigen = np.load(EIGEN_PATH)

eigenvalues = eigen["eigenvalues"]
eigenvectors = eigen["eigenvectors"]

P = os.path.getsize(GRADIENT_PATH) // (N * 4)

print("Number of gradients:", N)
print("Number of parameters:", f"{P:,}")
print("Eigenvalues shape:", eigenvalues.shape)
print("Eigenvectors shape:", eigenvectors.shape)

if eigenvectors.shape != (N, N):
    raise RuntimeError("Unexpected eigenvector shape")

if np.any(eigenvalues <= 0):
    raise RuntimeError(
        "Non-positive eigenvalue encountered; "
        "inspect numerical rank before constructing basis"
    )

# ============================================================
# LOAD GRADIENT MATRIX
# ============================================================

G = np.memmap(
    GRADIENT_PATH,
    dtype=np.float32,
    mode="r",
    shape=(N, P)
)

# ============================================================
# BUILD BASIS
# ============================================================

for k in K_VALUES:

    print("\n" + "=" * 65)
    print(f"BUILDING BASIS: k={k}")
    print("=" * 65)

    Q = eigenvectors[:, :k]
    lam = eigenvalues[:k]

    # U = G.T @ Q @ Lambda^(-1/2)
    coefficients = Q / np.sqrt(lam)[None, :]

    basis_path = os.path.join(
        OUTPUT_DIR,
        f"clean_gradient_basis_k{k}.dat"
    )

    U = np.memmap(
        basis_path,
        dtype=np.float32,
        mode="w+",
        shape=(P, k)
    )

    # Compute U in chunks to avoid allocating P x k
    # as a large float64 temporary.
    for start in range(0, P, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, P)

        g_chunk = np.asarray(
            G[:, start:end],
            dtype=np.float64
        )

        u_chunk = g_chunk.T @ coefficients

        U[start:end] = u_chunk.astype(np.float32)

    U.flush()

    # ========================================================
    # CHECK ORTHONORMALITY
    # ========================================================

    gram_u = np.zeros((k, k), dtype=np.float64)

    for start in range(0, P, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, P)

        u_chunk = np.asarray(
            U[start:end],
            dtype=np.float64
        )

        gram_u += u_chunk.T @ u_chunk

    identity = np.eye(k)

    error = gram_u - identity

    max_error = np.max(np.abs(error))
    fro_error = np.linalg.norm(error, ord="fro")

    print("Basis shape:", (P, k))
    print("U.T @ U:")
    print(gram_u)

    print("Max orthonormality error:", max_error)
    print("Frobenius error:", fro_error)

    if not np.isfinite(gram_u).all():
        raise RuntimeError("Non-finite basis Gram matrix")

    if max_error > 5e-3:
        raise RuntimeError(
            f"Orthonormality check failed for k={k}"
        )

    print(f"PASS: basis k={k} is approximately orthonormal")
    print("Saved:", basis_path)

print("\nALL BASIS CHECKS PASSED")
