import os
import csv
import numpy as np
from scipy.stats import spearmanr, pearsonr

BASE = "experiments/clean_gradient_subspace_v2"

G_PATH = os.path.join(
    BASE, "clean_gradients_float32.dat"
)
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
    BASE, "raw_unit_gradient_contributions"
)
os.makedirs(OUT_DIR, exist_ok=True)

OUT_CSV = os.path.join(
    OUT_DIR, "per_gradient_contributions.csv"
)
OUT_SUMMARY = os.path.join(
    OUT_DIR, "contribution_analysis_summary.txt"
)

if os.path.exists(OUT_CSV) or os.path.exists(OUT_SUMMARY):
    raise FileExistsError(
        "Output already exists. Refusing to overwrite."
    )

N = 80
P = 13906278
CHUNK = 262144
KS = [5, 10, 15, 20, 30, 50, 70]

# ------------------------------------------------------------
# 1. Load existing Raw Gram and eigensystems
# ------------------------------------------------------------

K_raw = np.load(RAW_GRAM_PATH).astype(np.float64)

raw_z = np.load(RAW_EIG_PATH)
unit_z = np.load(UNIT_EIG_PATH)

raw_eigvals = raw_z["eigenvalues"].astype(np.float64)
raw_eigvecs = raw_z["eigenvectors"].astype(np.float64)

unit_eigvals = unit_z["eigenvalues"].astype(np.float64)
unit_eigvecs = unit_z["eigenvectors"].astype(np.float64)
unit_norms_saved = unit_z["row_norms"].astype(np.float64)

assert K_raw.shape == (N, N)
assert raw_eigvals.shape == (N,)
assert raw_eigvecs.shape == (N, N)
assert unit_eigvals.shape == (N,)
assert unit_eigvecs.shape == (N, N)
assert unit_norms_saved.shape == (N,)

# ------------------------------------------------------------
# 2. Stream G to calculate row norms
# ------------------------------------------------------------

G = np.memmap(
    G_PATH,
    dtype=np.float32,
    mode="r",
    shape=(N, P)
)

norm_sq = np.zeros(N, dtype=np.float64)

for start in range(0, P, CHUNK):
    end = min(start + CHUNK, P)
    block = np.asarray(G[:, start:end], dtype=np.float64)
    norm_sq += np.sum(block * block, axis=1)

row_norms = np.sqrt(norm_sq)

norm_relative_error = np.max(
    np.abs(row_norms - unit_norms_saved)
    / np.maximum(unit_norms_saved, 1e-30)
)

# Check Raw Gram diagonal against squared row norms.
raw_diag = np.diag(K_raw)
raw_diag_relative_error = np.max(
    np.abs(raw_diag - norm_sq)
    / np.maximum(norm_sq, 1e-30)
)

# ------------------------------------------------------------
# 3. Construct Unit Gram matrix from Raw Gram
# ------------------------------------------------------------

K_unit = K_raw / (
    row_norms[:, None] * row_norms[None, :]
)

K_unit = 0.5 * (K_unit + K_unit.T)

unit_diag_error = np.max(
    np.abs(np.diag(K_unit) - 1.0)
)

# Compare with saved Unit eigensystem reconstruction.
K_unit_saved = (
    unit_eigvecs
    @ np.diag(unit_eigvals)
    @ unit_eigvecs.T
)

unit_gram_reconstruction_error = (
    np.linalg.norm(K_unit - K_unit_saved, ord="fro")
    / np.linalg.norm(K_unit, ord="fro")
)

# ------------------------------------------------------------
# 4. Per-row similarity / Gram contribution
# ------------------------------------------------------------

# Squared row-wise Gram energy:
# sum_j K[i,j]^2
raw_row_gram_energy = np.sum(K_raw ** 2, axis=1)
unit_row_gram_energy = np.sum(K_unit ** 2, axis=1)

# Exclude self-similarity to inspect only other rows.
raw_offdiag_energy = (
    raw_row_gram_energy - np.diag(K_raw) ** 2
)
unit_offdiag_energy = (
    unit_row_gram_energy - np.diag(K_unit) ** 2
)

raw_mean_abs_cosine = (
    np.sum(np.abs(K_unit), axis=1) - 1.0
) / (N - 1)

raw_mean_cosine_sq = (
    unit_offdiag_energy / (N - 1)
)

# ------------------------------------------------------------
# 5. Per-row contribution to leading spectral directions
# ------------------------------------------------------------

def spectral_contribution(eigvals, eigvecs, k):
    """
    Row i contribution to top-k spectral energy:
        sum_j<=k lambda_j * v_ij^2

    Normalized to sum to 1 across rows.
    """
    vals = eigvals[:k]
    vecs = eigvecs[:, :k]

    contribution = np.sum(
        (vecs ** 2) * vals[None, :],
        axis=1
    )

    total = np.sum(contribution)

    if total <= 0:
        raise RuntimeError("Invalid spectral contribution")

    return contribution / total


rows = []

for i in range(N):
    row = {
        "gradient_row": i,
        "gradient_norm": row_norms[i],
        "gradient_norm_squared": norm_sq[i],
        "raw_gram_diagonal": raw_diag[i],
        "raw_row_gram_energy": raw_row_gram_energy[i],
        "raw_offdiag_gram_energy": raw_offdiag_energy[i],
        "unit_row_gram_energy": unit_row_gram_energy[i],
        "unit_offdiag_gram_energy": unit_offdiag_energy[i],
        "unit_mean_abs_cosine_to_others": raw_mean_abs_cosine[i],
        "unit_mean_squared_cosine_to_others": raw_mean_cosine_sq[i],
    }

    for k in KS:
        raw_c = spectral_contribution(
            raw_eigvals, raw_eigvecs, k
        )
        unit_c = spectral_contribution(
            unit_eigvals, unit_eigvecs, k
        )

        row[f"raw_top{k}_spectral_share"] = raw_c[i]
        row[f"unit_top{k}_spectral_share"] = unit_c[i]

    rows.append(row)

with open(OUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)

# ------------------------------------------------------------
# 6. Correlations and concise report
# ------------------------------------------------------------

def corr_report(x, y):
    p = pearsonr(x, y)
    s = spearmanr(x, y)

    return (
        f"Pearson r={p.statistic:.6f}, p={p.pvalue:.6g}; "
        f"Spearman rho={s.statistic:.6f}, p={s.pvalue:.6g}"
    )

lines = []

lines.append("RAW vs UNIT PER-GRADIENT CONTRIBUTION ANALYSIS")
lines.append("=" * 72)
lines.append(f"N={N}, P={P}")
lines.append(
    f"Max relative row-norm difference vs saved Unit norms: "
    f"{norm_relative_error:.6e}"
)
lines.append(
    f"Max relative Raw Gram diagonal error: "
    f"{raw_diag_relative_error:.6e}"
)
lines.append(
    f"Unit Gram diagonal max error: {unit_diag_error:.6e}"
)
lines.append(
    f"Unit Gram reconstruction relative Frobenius error: "
    f"{unit_gram_reconstruction_error:.6e}"
)

lines.append("")
lines.append("Gradient norm summary:")
lines.append(
    f"min={row_norms.min():.6f}, "
    f"median={np.median(row_norms):.6f}, "
    f"mean={row_norms.mean():.6f}, "
    f"max={row_norms.max():.6f}"
)

lines.append("")
lines.append("Correlation with gradient norm:")
lines.append(
    "Raw row Gram energy: "
    + corr_report(row_norms, raw_row_gram_energy)
)
lines.append(
    "Unit off-diagonal Gram energy: "
    + corr_report(row_norms, unit_offdiag_energy)
)
lines.append(
    "Unit mean squared cosine: "
    + corr_report(row_norms, raw_mean_cosine_sq)
)

lines.append("")
lines.append("Top rows by gradient norm:")
for i in np.argsort(row_norms)[::-1][:10]:
    lines.append(
        f"row={i:02d}, norm={row_norms[i]:.6f}, "
        f"raw_gram_energy={raw_row_gram_energy[i]:.6e}, "
        f"unit_offdiag_energy={unit_offdiag_energy[i]:.6e}"
    )

lines.append("")
lines.append("Top rows by Raw Gram energy:")
for i in np.argsort(raw_row_gram_energy)[::-1][:10]:
    lines.append(
        f"row={i:02d}, norm={row_norms[i]:.6f}, "
        f"raw_gram_energy={raw_row_gram_energy[i]:.6e}"
    )

lines.append("")
lines.append("Top rows by Unit off-diagonal Gram energy:")
for i in np.argsort(unit_offdiag_energy)[::-1][:10]:
    lines.append(
        f"row={i:02d}, norm={row_norms[i]:.6f}, "
        f"unit_offdiag_energy={unit_offdiag_energy[i]:.6e}, "
        f"mean_sq_cos={raw_mean_cosine_sq[i]:.6e}"
    )

lines.append("")
lines.append("Top spectral contributors:")
for k in [5, 15, 30, 50]:
    raw_c = spectral_contribution(
        raw_eigvals, raw_eigvecs, k
    )
    unit_c = spectral_contribution(
        unit_eigvals, unit_eigvecs, k
    )

    lines.append(f"k={k}:")
    lines.append(
        "  Raw top rows: "
        + str(np.argsort(raw_c)[::-1][:10].tolist())
    )
    lines.append(
        "  Unit top rows: "
        + str(np.argsort(unit_c)[::-1][:10].tolist())
    )

report = "\n".join(lines)

with open(OUT_SUMMARY, "w") as f:
    f.write(report + "\n")

print(report)
print("\nSaved CSV:", OUT_CSV)
print("Saved report:", OUT_SUMMARY)
print("Rows:", len(rows))
