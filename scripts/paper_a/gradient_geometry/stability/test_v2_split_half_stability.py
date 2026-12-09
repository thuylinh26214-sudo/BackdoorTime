import numpy as np
import pandas as pd

BASE = "experiments/clean_gradient_subspace_v2"
GRAM_PATH = f"{BASE}/clean_gradient_gram.npy"
OUT_PATH = f"{BASE}/split_half_stability.csv"

N_SPLITS = 20
SEED = 2029
K_VALUES = [5, 10, 15, 20, 25, 30]
HALF = 40

K = np.asarray(np.load(GRAM_PATH), dtype=np.float64)

print("===== INPUT CHECKS =====")
print("Gram shape:", K.shape)
print("Gram dtype:", K.dtype)
print("Finite:", np.isfinite(K).all())

if K.shape != (80, 80):
    raise RuntimeError("Expected an 80 x 80 Gram matrix.")

sym_error = np.max(np.abs(K - K.T))
print("Symmetry max error:", sym_error)

if sym_error > 1e-8:
    raise RuntimeError("Gram matrix is not sufficiently symmetric.")

K = 0.5 * (K + K.T)

rng = np.random.default_rng(SEED)
records = []

def get_eigensystem(G):
    G = 0.5 * (G + G.T)
    values, vectors = np.linalg.eigh(G)

    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]

    return values, vectors

print("\n===== SPLIT-HALF EXPERIMENT =====")
print("Splits:", N_SPLITS)
print("Half size:", HALF)
print("k values:", K_VALUES)

for split_id in range(N_SPLITS):
    permutation = rng.permutation(80)

    A = np.sort(permutation[:HALF])
    B = np.sort(permutation[HALF:])

    K_AA = K[np.ix_(A, A)]
    K_BB = K[np.ix_(B, B)]
    K_AB = K[np.ix_(A, B)]

    eig_A, vec_A = get_eigensystem(K_AA)
    eig_B, vec_B = get_eigensystem(K_BB)

    if eig_A[0] <= 0 or eig_B[0] <= 0:
        raise RuntimeError("Invalid leading eigenvalue.")

    # Eigenvalues are sorted in descending order.
    # The selected top-k eigenspaces must be numerically valid.
    for k in K_VALUES:
        if eig_A[k-1] <= eig_A[0] * 1e-10:
            raise RuntimeError(
                f"Split {split_id}: A has unstable eigenvalue at k={k}"
            )

        if eig_B[k-1] <= eig_B[0] * 1e-10:
            raise RuntimeError(
                f"Split {split_id}: B has unstable eigenvalue at k={k}"
            )

        VA = vec_A[:, :k]
        VB = vec_B[:, :k]

        la = eig_A[:k]
        lb = eig_B[:k]

        # U_A.T @ U_B, computed entirely in sample space.
        overlap = (
            (VA.T @ K_AB @ VB)
            / np.sqrt(la[:, None] * lb[None, :])
        )

        singular_values = np.linalg.svd(
            overlap, compute_uv=False
        )

        singular_values = np.clip(singular_values, 0.0, 1.0)
        angles = np.degrees(np.arccos(singular_values))

        records.append({
            "split_id": split_id,
            "k": k,
            "mean_angle_deg": angles.mean(),
            "median_angle_deg": np.median(angles),
            "p90_angle_deg": np.percentile(angles, 90),
            "max_angle_deg": angles.max(),
            "mean_cosine": singular_values.mean(),
            "mean_squared_cosine": np.mean(singular_values**2),
            "min_eigenvalue_A": eig_A[k-1],
            "min_eigenvalue_B": eig_B[k-1],
        })

    print(f"Split {split_id + 1:02d}/{N_SPLITS}: PASS")

df = pd.DataFrame(records)
df.to_csv(OUT_PATH, index=False)

print("\n===== SUMMARY =====")
summary = df.groupby("k").agg(
    mean_angle=("mean_angle_deg", "mean"),
    std_angle=("mean_angle_deg", "std"),
    median_angle=("median_angle_deg", "median"),
    mean_p90_angle=("p90_angle_deg", "mean"),
    max_angle=("max_angle_deg", "max"),
    mean_cosine=("mean_cosine", "mean"),
    mean_squared_cosine=("mean_squared_cosine", "mean"),
)

print(summary.to_string(float_format=lambda x: f"{x:.4f}"))

print("\nSaved:", OUT_PATH)
print("Total records:", len(df))
print("All finite:", np.isfinite(df.select_dtypes("number")).all().all())
