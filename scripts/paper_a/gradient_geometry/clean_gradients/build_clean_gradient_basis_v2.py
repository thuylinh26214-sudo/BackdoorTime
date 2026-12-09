import os
import numpy as np

BASE = "experiments/clean_gradient_subspace_v2"
G_PATH = os.path.join(BASE, "clean_gradients_float32.dat")
EIG_PATH = os.path.join(BASE, "clean_gradient_eigensystem.npz")

OUT_PATH = os.path.join(BASE, "clean_gradient_basis_U70_float32.dat")
REPORT_PATH = os.path.join(BASE, "basis_orthonormality_report.csv")

N = 80
P = 13_906_278
K_MAX = 70
CHUNK_SIZE = 250_000
K_VALUES = [15, 30, 50, 70]

# --------------------------------------------------
# 1. Pre-flight checks
# --------------------------------------------------
print("=" * 65)
print("BUILD CLEAN GRADIENT BASIS V2")
print("=" * 65)

expected_g_bytes = N * P * 4
expected_u_bytes = P * K_MAX * 4

if os.path.getsize(G_PATH) != expected_g_bytes:
    raise RuntimeError("Gradient file size mismatch.")

if os.path.exists(OUT_PATH) or os.path.exists(REPORT_PATH):
    raise RuntimeError(
        "Output already exists. Refusing to overwrite."
    )

stat = os.statvfs(BASE)
free_bytes = stat.f_bavail * stat.f_frsize

print(f"Gradient matrix: {N} x {P}")
print(f"Expected basis size: {expected_u_bytes / 1024**3:.3f} GiB")
print(f"Free disk: {free_bytes / 1024**3:.3f} GiB")

if free_bytes < expected_u_bytes * 1.15:
    raise RuntimeError("Insufficient free disk space.")

# --------------------------------------------------
# 2. Load eigensystem
# --------------------------------------------------
data = np.load(EIG_PATH)

eigenvalues = data["eigenvalues"]
eigenvectors = data["eigenvectors"]

assert eigenvalues.shape == (N,)
assert eigenvectors.shape == (N, N)
assert np.isfinite(eigenvalues).all()
assert np.isfinite(eigenvectors).all()

if np.any(eigenvalues[:K_MAX] <= 0):
    raise RuntimeError("Non-positive eigenvalue in selected components.")

if not np.all(np.diff(eigenvalues) <= 1e-8):
    raise RuntimeError("Eigenvalues are not sorted descending.")

Q = eigenvectors[:, :K_MAX]
lam = eigenvalues[:K_MAX]

eigen_orth_error = np.max(
    np.abs(Q.T @ Q - np.eye(K_MAX))
)

print(f"\nEigenvector orthogonality error: {eigen_orth_error:.3e}")

if eigen_orth_error > 1e-6:
    raise RuntimeError("Eigenvectors are not sufficiently orthogonal.")

# Coefficients: Q * Lambda^(-1/2)
coeff = (
    Q / np.sqrt(lam)[None, :]
).astype(np.float32)

# --------------------------------------------------
# 3. Open gradient matrix
# --------------------------------------------------
G = np.memmap(
    G_PATH,
    dtype=np.float32,
    mode="r",
    shape=(N, P)
)

# --------------------------------------------------
# 4. Build U70 in chunks
# --------------------------------------------------
U = np.memmap(
    OUT_PATH,
    dtype=np.float32,
    mode="w+",
    shape=(P, K_MAX)
)

print("\nBuilding U70...")

for start in range(0, P, CHUNK_SIZE):
    end = min(start + CHUNK_SIZE, P)

    # G_chunk: [80, chunk]
    G_chunk = np.asarray(
        G[:, start:end],
        dtype=np.float32
    )

    # U_chunk = G_chunk.T @ Q @ Lambda^(-1/2)
    U_chunk = G_chunk.T @ coeff

    U[start:end, :] = U_chunk

    print(
        f"  Parameters {start:,} - {end:,} / {P:,}"
    )

U.flush()

print("\nU70 saved.")

# --------------------------------------------------
# 5. Streaming orthonormality validation
# --------------------------------------------------
print("\nChecking orthonormality...")

gram_u = np.zeros(
    (K_MAX, K_MAX),
    dtype=np.float64
)

for start in range(0, P, CHUNK_SIZE):
    end = min(start + CHUNK_SIZE, P)

    block = np.asarray(
        U[start:end, :],
        dtype=np.float64
    )

    if not np.isfinite(block).all():
        raise RuntimeError("Non-finite value in basis.")

    gram_u += block.T @ block

identity = np.eye(K_MAX)
error_matrix = gram_u - identity

rows = []

print("\nOrthonormality results:")

for k in K_VALUES:
    sub_error = error_matrix[:k, :k]

    max_error = np.max(np.abs(sub_error))
    fro_error = np.linalg.norm(sub_error, ord="fro")

    spectral_error = np.linalg.norm(
        sub_error,
        ord=2
    )

    print(
        f"U{k}: "
        f"max_abs_error={max_error:.3e}, "
        f"frobenius={fro_error:.3e}, "
        f"spectral={spectral_error:.3e}"
    )

    rows.append((
        k,
        max_error,
        fro_error,
        spectral_error
    ))

# --------------------------------------------------
# 6. Save report
# --------------------------------------------------
with open(REPORT_PATH, "w") as f:
    f.write(
        "k,max_abs_error,frobenius_error,spectral_error\n"
    )

    for row in rows:
        f.write(
            f"{row[0]},{row[1]:.12e},"
            f"{row[2]:.12e},{row[3]:.12e}\n"
        )

print("\n" + "=" * 65)
print("V2 BASIS CONSTRUCTION COMPLETE")
print("=" * 65)

print("Basis:", OUT_PATH)
print("Shape:", (P, K_MAX))
print("Dtype: float32")
print("Report:", REPORT_PATH)

print("\nNo model training or parameter updates were performed.")
