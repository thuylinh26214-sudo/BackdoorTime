import os
import csv
import numpy as np

BASE = "experiments/clean_gradient_subspace_v2"

RAW_GRAM_PATH = os.path.join(
    BASE, "clean_gradient_gram.npy"
)

RAW_EIG_PATH = os.path.join(
    BASE, "clean_gradient_eigensystem.npz"
)

UNIT_EIG_PATH = os.path.join(
    BASE,
    "independent_validation_test2",
    "unit",
    "unit_gram_eigensystem.npz"
)

OUT_DIR = os.path.join(
    BASE, "leave_one_gradient_out_raw_unit"
)

os.makedirs(OUT_DIR, exist_ok=True)

OUT_CSV = os.path.join(
    OUT_DIR, "leave_one_gradient_out_profiles.csv"
)

OUT_SUMMARY = os.path.join(
    OUT_DIR, "leave_one_gradient_out_summary.txt"
)

if os.path.exists(OUT_CSV) or os.path.exists(OUT_SUMMARY):
    raise FileExistsError("Refusing to overwrite existing outputs.")

N = 80
K_VALUES = [5, 10, 15, 20, 30, 50]

# ------------------------------------------------------------
# Load full Gram matrices and eigensystems
# ------------------------------------------------------------

K_raw = np.load(RAW_GRAM_PATH).astype(np.float64)

raw_z = np.load(RAW_EIG_PATH)
raw_vals = raw_z["eigenvalues"].astype(np.float64)
raw_vecs = raw_z["eigenvectors"].astype(np.float64)

unit_z = np.load(UNIT_EIG_PATH)
unit_vals = unit_z["eigenvalues"].astype(np.float64)
unit_vecs = unit_z["eigenvectors"].astype(np.float64)
row_norms = unit_z["row_norms"].astype(np.float64)

assert K_raw.shape == (N, N)
assert raw_vals.shape == (N,)
assert raw_vecs.shape == (N, N)
assert unit_vals.shape == (N,)
assert unit_vecs.shape == (N, N)
assert row_norms.shape == (N,)

# Raw Gram -> Unit Gram
K_unit = K_raw / (
    row_norms[:, None] * row_norms[None, :]
)

K_raw = 0.5 * (K_raw + K_raw.T)
K_unit = 0.5 * (K_unit + K_unit.T)

# Verify saved eigensystems.
raw_reconstruction = (
    raw_vecs @ np.diag(raw_vals) @ raw_vecs.T
)

unit_reconstruction = (
    unit_vecs @ np.diag(unit_vals) @ unit_vecs.T
)

raw_reconstruction_error = (
    np.linalg.norm(K_raw - raw_reconstruction, "fro")
    / np.linalg.norm(K_raw, "fro")
)

unit_reconstruction_error = (
    np.linalg.norm(K_unit - unit_reconstruction, "fro")
    / np.linalg.norm(K_unit, "fro")
)

print("Raw eigensystem reconstruction error:",
      raw_reconstruction_error)
print("Unit eigensystem reconstruction error:",
      unit_reconstruction_error)

if raw_reconstruction_error > 1e-5:
    raise RuntimeError("Raw eigensystem reconstruction failed.")

if unit_reconstruction_error > 1e-5:
    raise RuntimeError("Unit eigensystem reconstruction failed.")

# ------------------------------------------------------------
# Principal angles after removing one row
# ------------------------------------------------------------

def loo_angles(K, full_vals, full_vecs, removed, k):
    keep = np.array(
        [i for i in range(N) if i != removed],
        dtype=np.int64
    )

    K_sub = K[np.ix_(keep, keep)]

    vals_sub, vecs_sub = np.linalg.eigh(K_sub)

    order = np.argsort(vals_sub)[::-1]
    vals_sub = vals_sub[order]
    vecs_sub = vecs_sub[:, order]

    if np.any(full_vals[:k] <= 1e-10):
        raise RuntimeError("Invalid full eigenvalue.")

    if np.any(vals_sub[:k] <= 1e-10):
        raise RuntimeError("Invalid leave-one-out eigenvalue.")

    # Cross-product of parameter-space bases:
    #
    # U_full = G.T V_full Lambda_full^(-1/2)
    # U_sub  = G_sub.T V_sub Lambda_sub^(-1/2)
    #
    # U_full.T U_sub is computed entirely from Gram matrices.

    cross_gram = K[:, keep]

    left = (
        full_vecs[:, :k].T
        @ cross_gram
        @ vecs_sub[:, :k]
    )

    left /= np.sqrt(full_vals[:k])[:, None]
    left /= np.sqrt(vals_sub[:k])[None, :]

    singular_values = np.linalg.svd(
        left,
        compute_uv=False
    )

    singular_values = np.clip(
        singular_values, 0.0, 1.0
    )

    angles = np.degrees(
        np.arccos(singular_values)
    )

    return {
        "mean_angle": float(np.mean(angles)),
        "median_angle": float(np.median(angles)),
        "max_angle": float(np.max(angles)),
        "rankwise_angles": angles
    }


rows = []

for method, K, vals, vecs in [
    ("Raw", K_raw, raw_vals, raw_vecs),
    ("Unit", K_unit, unit_vals, unit_vecs)
]:
    print("\nMETHOD:", method)

    for removed in range(N):
        for k in K_VALUES:
            result = loo_angles(
                K, vals, vecs, removed, k
            )

            rows.append({
                "method": method,
                "removed_row": removed,
                "k": k,
                "mean_angle": result["mean_angle"],
                "median_angle": result["median_angle"],
                "max_angle": result["max_angle"],
            })

        if removed % 10 == 0:
            print("Processed removed row:", removed)

# ------------------------------------------------------------
# Save profiles
# ------------------------------------------------------------

with open(OUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)

# ------------------------------------------------------------
# Summaries and influential rows
# ------------------------------------------------------------

lines = []
lines.append("RAW vs UNIT LEAVE-ONE-GRADIENT-OUT")
lines.append("=" * 72)
lines.append(
    f"Raw reconstruction error: {raw_reconstruction_error:.6e}"
)
lines.append(
    f"Unit reconstruction error: {unit_reconstruction_error:.6e}"
)

for k in K_VALUES:
    lines.append("")
    lines.append(f"k={k}")

    for method in ["Raw", "Unit"]:
        selected = [
            r for r in rows
            if r["method"] == method and r["k"] == k
        ]

        means = np.array([
            r["mean_angle"] for r in selected
        ])

        maxes = np.array([
            r["max_angle"] for r in selected
        ])

        order = np.argsort(means)[::-1]

        lines.append(
            f"{method}: mean-of-means={means.mean():.6f}, "
            f"median-of-means={np.median(means):.6f}, "
            f"worst-mean={means.max():.6f}, "
            f"mean-of-max-angles={maxes.mean():.6f}"
        )

        lines.append(
            "  Most influential removed rows by mean angle: "
            + str([
                (
                    int(selected[j]["removed_row"]),
                    round(float(means[j]), 6)
                )
                for j in order[:10]
            ])
        )

        row64 = next(
            r for r in selected
            if r["removed_row"] == 64
        )

        lines.append(
            f"  Remove row 64: mean={row64['mean_angle']:.6f}, "
            f"max={row64['max_angle']:.6f}"
        )

report = "\n".join(lines)

with open(OUT_SUMMARY, "w") as f:
    f.write(report + "\n")

print("\n" + report)
print("\nSaved:", OUT_CSV)
print("Saved:", OUT_SUMMARY)
print("Total rows:", len(rows))
