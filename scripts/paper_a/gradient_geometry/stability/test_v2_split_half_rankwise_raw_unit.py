import os
import csv
import numpy as np

BASE = "experiments/clean_gradient_subspace_v2"
OUT_DIR = f"{BASE}/split_half_rankwise_raw_unit"

GRAM_PATH = f"{BASE}/clean_gradient_gram.npy"
UNIT_EIG_PATH = (
    f"{BASE}/independent_validation_unit/"
    "unit_gram_eigensystem.npz"
)

N_SPLITS = 20
SEED = 2029
HALF = 40
K_VALUES = [5, 10, 15, 20, 25, 30]

os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 72)
print("SPLIT-HALF RANK-WISE STABILITY: RAW vs UNIT")
print("=" * 72)

# --------------------------------------------------
# 1. LOAD RAW GRAM
# --------------------------------------------------
K_raw = np.load(GRAM_PATH).astype(np.float64)

assert K_raw.shape == (80, 80)
assert np.isfinite(K_raw).all()

# --------------------------------------------------
# 2. RECONSTRUCT UNIT GRAM
# --------------------------------------------------
unit_data = np.load(UNIT_EIG_PATH)

norms = unit_data["row_norms"].astype(np.float64)
saved_eigvals = unit_data["eigenvalues"].astype(np.float64)
saved_eigvecs = unit_data["eigenvectors"].astype(np.float64)

assert norms.shape == (80,)
assert np.all(norms > 0)

K_unit = K_raw / norms[:, None] / norms[None, :]
K_unit = 0.5 * (K_unit + K_unit.T)

# Verify reconstructed matrix against saved eigensystem.
K_unit_saved = (
    saved_eigvecs * saved_eigvals[None, :]
) @ saved_eigvecs.T

K_unit_saved = 0.5 * (K_unit_saved + K_unit_saved.T)

reconstruction_error = (
    np.linalg.norm(K_unit - K_unit_saved, ord="fro")
    / max(np.linalg.norm(K_unit_saved, ord="fro"), 1e-30)
)

print("\n===== UNIT GRAM VERIFICATION =====")
print("Relative Frobenius reconstruction error:", reconstruction_error)
print("Unit diagonal max error:", np.max(np.abs(np.diag(K_unit) - 1)))

assert reconstruction_error < 1e-5
assert np.isfinite(K_unit).all()

# --------------------------------------------------
# 3. PREPARE SAME SPLITS AS ORIGINAL EXPERIMENT
# --------------------------------------------------
rng = np.random.default_rng(SEED)

profile_rows = []
aggregate_rows = []

methods = {
    "Raw": K_raw,
    "Unit": K_unit,
}

# --------------------------------------------------
# 4. SPLIT-HALF EXPERIMENT
# --------------------------------------------------
for split_id in range(N_SPLITS):

    permutation = rng.permutation(80)

    A = np.sort(permutation[:HALF])
    B = np.sort(permutation[HALF:])

    assert len(A) == HALF
    assert len(B) == HALF
    assert len(np.intersect1d(A, B)) == 0

    for method_name, K in methods.items():

        K_AA = K[np.ix_(A, A)]
        K_BB = K[np.ix_(B, B)]
        K_AB = K[np.ix_(A, B)]

        eig_A, vec_A = np.linalg.eigh(K_AA)
        eig_B, vec_B = np.linalg.eigh(K_BB)

        # Descending eigenvalue order.
        order_A = np.argsort(eig_A)[::-1]
        order_B = np.argsort(eig_B)[::-1]

        eig_A = eig_A[order_A]
        eig_B = eig_B[order_B]

        vec_A = vec_A[:, order_A]
        vec_B = vec_B[:, order_B]

        for k in K_VALUES:

            if eig_A[k - 1] <= eig_A[0] * 1e-10:
                raise RuntimeError(
                    f"{method_name}: A eigenvalue too small "
                    f"at split={split_id}, k={k}"
                )

            if eig_B[k - 1] <= eig_B[0] * 1e-10:
                raise RuntimeError(
                    f"{method_name}: B eigenvalue too small "
                    f"at split={split_id}, k={k}"
                )

            VA = vec_A[:, :k]
            VB = vec_B[:, :k]

            la = eig_A[:k]
            lb = eig_B[:k]

            overlap = (
                VA.T @ K_AB @ VB
            ) / np.sqrt(la[:, None] * lb[None, :])

            singular_values = np.linalg.svd(
                overlap,
                compute_uv=False
            )

            singular_values = np.clip(
                singular_values, 0.0, 1.0
            )

            angles = np.degrees(
                np.arccos(singular_values)
            )

            # SVD returns singular values in descending order,
            # so principal angles are in ascending order.
            assert len(angles) == k
            assert np.all(np.diff(angles) >= -1e-8)

            for rank, angle in enumerate(angles, start=1):
                profile_rows.append({
                    "split_id": split_id,
                    "method": method_name,
                    "k": k,
                    "principal_rank": rank,
                    "angle_deg": float(angle),
                    "cosine": float(np.cos(np.radians(angle))),
                })

            aggregate_rows.append({
                "split_id": split_id,
                "method": method_name,
                "k": k,
                "mean_angle_deg": float(np.mean(angles)),
                "median_angle_deg": float(np.median(angles)),
                "p90_angle_deg": float(np.percentile(angles, 90)),
                "max_angle_deg": float(np.max(angles)),
                "mean_cosine": float(np.mean(singular_values)),
                "mean_squared_cosine": float(
                    np.mean(singular_values ** 2)
                ),
            })

    if (split_id + 1) % 5 == 0:
        print(f"Completed {split_id + 1}/{N_SPLITS} splits")

# --------------------------------------------------
# 5. SAVE RANK-WISE PROFILES
# --------------------------------------------------
profile_path = f"{OUT_DIR}/split_half_rankwise_profiles.csv"

with open(profile_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "split_id",
            "method",
            "k",
            "principal_rank",
            "angle_deg",
            "cosine",
        ],
    )
    writer.writeheader()
    writer.writerows(profile_rows)

# --------------------------------------------------
# 6. SAVE RANK-WISE SUMMARY
# --------------------------------------------------
summary_rows = []

for method_name in methods:
    for k in K_VALUES:
        for rank in range(1, k + 1):

            values = np.array([
                row["angle_deg"]
                for row in profile_rows
                if row["method"] == method_name
                and row["k"] == k
                and row["principal_rank"] == rank
            ])

            summary_rows.append({
                "method": method_name,
                "k": k,
                "principal_rank": rank,
                "mean_deg": float(np.mean(values)),
                "median_deg": float(np.median(values)),
                "p90_deg": float(np.percentile(values, 90)),
                "p95_deg": float(np.percentile(values, 95)),
                "max_deg": float(np.max(values)),
            })

summary_path = f"{OUT_DIR}/split_half_rankwise_summary.csv"

with open(summary_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "method",
            "k",
            "principal_rank",
            "mean_deg",
            "median_deg",
            "p90_deg",
            "p95_deg",
            "max_deg",
        ],
    )
    writer.writeheader()
    writer.writerows(summary_rows)

# --------------------------------------------------
# 7. SAVE AGGREGATE SUMMARY
# --------------------------------------------------
aggregate_path = f"{OUT_DIR}/split_half_aggregate.csv"

with open(aggregate_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(aggregate_rows[0].keys()),
    )
    writer.writeheader()
    writer.writerows(aggregate_rows)

# --------------------------------------------------
# 8. FINAL CHECKS
# --------------------------------------------------
expected_profiles = (
    N_SPLITS
    * len(methods)
    * sum(K_VALUES)
)

assert len(profile_rows) == expected_profiles
assert len(aggregate_rows) == (
    N_SPLITS * len(methods) * len(K_VALUES)
)

print("\n===== OUTPUT VALIDATION =====")
print("Profile rows:", len(profile_rows))
print("Expected profile rows:", expected_profiles)
print("Aggregate rows:", len(aggregate_rows))
print("All finite:", all(
    np.isfinite(row["angle_deg"])
    for row in profile_rows
))

print("\n===== OUTPUT FILES =====")
print(profile_path)
print(summary_path)
print(aggregate_path)

print("\nPASS: Raw and Unit split-half rank-wise analysis completed.")
