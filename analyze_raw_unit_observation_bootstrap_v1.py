import csv
import numpy as np
import pandas as pd
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

BASE = Path("experiments/clean_gradient_subspace_v2")

RAW_PATH = BASE / "clean_gradient_gram.npy"

UNIT_PATH = (
    BASE / "independent_validation_unit"
    / "unit_gram_eigensystem.npz"
)

OUT = BASE / "raw_unit_observation_bootstrap_v1"

N = 80
K_VALUES = [5, 10, 15, 20, 25, 30]
MAX_K = max(K_VALUES)

N_BOOT = 5000
SEED = 20261210

RANKWISE_TOL = 1e-7

if OUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite: {OUT}"
    )

# ============================================================
# 1. LOAD ORIGINAL RAW GRAM
# ============================================================

print("=" * 78)
print("RAW / UNIT OBSERVATION-LEVEL BOOTSTRAP")
print("=" * 78)

K_raw = np.load(RAW_PATH).astype(np.float64)

assert K_raw.shape == (N, N)
assert np.isfinite(K_raw).all()

raw_symmetry_error = np.max(
    np.abs(K_raw - K_raw.T)
)

K_raw = 0.5 * (K_raw + K_raw.T)

# ============================================================
# 2. RECONSTRUCT UNIT GRAM AND VERIFY PROVENANCE
# ============================================================

unit_data = np.load(UNIT_PATH)

norms = unit_data["row_norms"].astype(np.float64)
saved_eigvals = unit_data["eigenvalues"].astype(np.float64)
saved_eigvecs = unit_data["eigenvectors"].astype(np.float64)

assert norms.shape == (N,)
assert np.all(norms > 0)

assert saved_eigvals.shape == (N,)
assert saved_eigvecs.shape == (N, N)

row_norms_raw = np.sqrt(np.diag(K_raw))

row_norm_error = np.max(
    np.abs(row_norms_raw - norms)
    / np.maximum(norms, 1e-30)
)

K_unit = (
    K_raw
    / norms[:, None]
    / norms[None, :]
)

K_unit = 0.5 * (K_unit + K_unit.T)

K_unit_saved = (
    saved_eigvecs * saved_eigvals[None, :]
) @ saved_eigvecs.T

K_unit_saved = 0.5 * (
    K_unit_saved + K_unit_saved.T
)

unit_reconstruction_error = (
    np.linalg.norm(
        K_unit - K_unit_saved,
        ord="fro"
    )
    / max(
        np.linalg.norm(K_unit_saved, ord="fro"),
        1e-30
    )
)

print("\n===== PROVENANCE =====")
print("Raw symmetry error:", raw_symmetry_error)
print("Row norm relative error:", row_norm_error)
print("Unit reconstruction error:", unit_reconstruction_error)

assert row_norm_error < 1e-5
assert unit_reconstruction_error < 1e-5

assert np.isfinite(K_unit).all()

# ============================================================
# 3. EIGENSYSTEM
# ============================================================

def eigensystem(K, label):

    values, vectors = np.linalg.eigh(
        0.5 * (K + K.T)
    )

    order = np.argsort(values)[::-1]

    values = values[order]
    vectors = vectors[:, order]

    threshold = max(
        values[0] * 1e-10,
        1e-12
    )

    if values[MAX_K - 1] <= threshold:
        raise RuntimeError(
            f"{label}: insufficient numerical rank"
        )

    return values, vectors


def build_full_basis(K, label):

    values, vectors = eigensystem(K, label)

    W = (
        vectors[:, :MAX_K]
        / np.sqrt(values[:MAX_K])[None, :]
    )

    error = np.max(
        np.abs(
            W.T @ K @ W - np.eye(MAX_K)
        )
    )

    if error > RANKWISE_TOL:
        raise RuntimeError(
            f"{label}: full basis orthogonality failure: {error}"
        )

    return W


MATRICES = {
    "Raw": K_raw,
    "Unit": K_unit
}

FULL_BASES = {}

for name, K in MATRICES.items():

    FULL_BASES[name] = build_full_basis(
        K, name
    )

    print(
        f"{name} full basis: PASS"
    )

# ============================================================
# 4. BOOTSTRAP BASIS
# ============================================================

def build_bootstrap_basis(K, indices, label):

    Kb = K[np.ix_(indices, indices)]

    values, vectors = eigensystem(
        Kb, label
    )

    Wb = (
        vectors[:, :MAX_K]
        / np.sqrt(values[:MAX_K])[None, :]
    )

    # Map bootstrap-position coefficients back to
    # original observation coordinates.
    #
    # Repeated sampled observations must have their
    # coefficients accumulated, not overwritten.

    B = np.zeros(
        (N, MAX_K),
        dtype=np.float64
    )

    np.add.at(B, indices, Wb)

    orth_error = np.max(
        np.abs(
            B.T @ K @ B - np.eye(MAX_K)
        )
    )

    if orth_error > RANKWISE_TOL:
        raise RuntimeError(
            f"{label}: bootstrap orthogonality failure: "
            f"{orth_error}"
        )

    return B, orth_error


# ============================================================
# 5. PRINCIPAL ANGLES
# ============================================================

def compare_subspaces(
    K,
    full_basis,
    bootstrap_basis,
    k
):

    cross = (
        full_basis[:, :k].T
        @ K
        @ bootstrap_basis[:, :k]
    )

    singular = np.linalg.svd(
        cross,
        compute_uv=False
    )

    singular_excess = max(
        0.0,
        float(singular.max()) - 1.0
    )

    if singular_excess > 1e-6:
        raise RuntimeError(
            f"Invalid singular value: {singular.max()}"
        )

    singular = np.clip(
        singular, 0.0, 1.0
    )

    angles = np.degrees(
        np.arccos(singular)
    )

    if np.any(np.diff(angles) < -1e-8):
        raise RuntimeError(
            "Principal angle ordering failure"
        )

    chordal = np.sqrt(
        np.sum(1.0 - singular**2)
    )

    return {
        "mean_angle_deg": float(np.mean(angles)),
        "median_angle_deg": float(np.median(angles)),
        "p90_angle_deg": float(np.percentile(angles, 90)),
        "max_angle_deg": float(np.max(angles)),
        "chordal_distance": float(chordal),
        "projection_distance": float(np.sqrt(2) * chordal),
    }, angles


# ============================================================
# 6. PAIRED OBSERVATION-LEVEL BOOTSTRAP
# ============================================================

rng = np.random.default_rng(SEED)

bootstrap_indices = rng.integers(
    0,
    N,
    size=(N_BOOT, N),
    dtype=np.int32
)

metric_rows = []

rankwise_raw = {
    k: np.empty((N_BOOT, k), dtype=np.float32)
    for k in K_VALUES
}

rankwise_unit = {
    k: np.empty((N_BOOT, k), dtype=np.float32)
    for k in K_VALUES
}

rankwise_delta = {
    k: np.empty((N_BOOT, k), dtype=np.float32)
    for k in K_VALUES
}

orthogonality_max = {
    "Raw": 0.0,
    "Unit": 0.0
}

print("\n===== RUNNING BOOTSTRAP =====")
print("Replicates:", N_BOOT)
print("Observations per replicate:", N)
print("Paired methods: Raw / Unit")

for rep in range(N_BOOT):

    indices = bootstrap_indices[rep]

    bootstrap_bases = {}

    # Same resampled observations for both methods.
    for name, K in MATRICES.items():

        B, orth_error = build_bootstrap_basis(
            K,
            indices,
            name
        )

        bootstrap_bases[name] = B

        orthogonality_max[name] = max(
            orthogonality_max[name],
            orth_error
        )

    # Compare both methods against their respective
    # full-data reference bases.

    for k in K_VALUES:

        raw_result, raw_angles = compare_subspaces(
            K_raw,
            FULL_BASES["Raw"],
            bootstrap_bases["Raw"],
            k
        )

        unit_result, unit_angles = compare_subspaces(
            K_unit,
            FULL_BASES["Unit"],
            bootstrap_bases["Unit"],
            k
        )

        raw_angles = raw_angles.astype(np.float32)
        unit_angles = unit_angles.astype(np.float32)

        delta = unit_angles - raw_angles

        rankwise_raw[k][rep] = raw_angles
        rankwise_unit[k][rep] = unit_angles
        rankwise_delta[k][rep] = delta

        metric_rows.append({
            "replicate": rep + 1,
            "k": k,

            **{
                f"raw_{key}": value
                for key, value in raw_result.items()
            },

            **{
                f"unit_{key}": value
                for key, value in unit_result.items()
            }
        })

    if (rep + 1) % 250 == 0:
        print(
            f"Bootstrap {rep + 1}/{N_BOOT} complete"
        )

# ============================================================
# 7. AGGREGATE METRIC STATISTICS
# ============================================================

metric_df = pd.DataFrame(metric_rows)

assert len(metric_df) == N_BOOT * len(K_VALUES)

METRICS = [
    "mean_angle_deg",
    "median_angle_deg",
    "p90_angle_deg",
    "max_angle_deg",
    "chordal_distance",
    "projection_distance"
]

summary_rows = []

for k in K_VALUES:

    sub = metric_df[
        metric_df["k"] == k
    ]

    for metric in METRICS:

        raw = sub[f"raw_{metric}"].to_numpy()
        unit = sub[f"unit_{metric}"].to_numpy()

        delta = unit - raw

        low, high = np.percentile(
            delta,
            [2.5, 97.5]
        )

        summary_rows.append({
            "k": k,
            "metric": metric,

            "raw_mean": float(raw.mean()),
            "unit_mean": float(unit.mean()),

            "mean_delta_unit_minus_raw": float(
                delta.mean()
            ),

            "median_delta": float(
                np.median(delta)
            ),

            "bootstrap_q025": float(low),
            "bootstrap_q975": float(high),

            "unit_lower_fraction": float(
                np.mean(delta < 0)
            ),

            "raw_lower_fraction": float(
                np.mean(delta > 0)
            )
        })

metric_summary = pd.DataFrame(summary_rows)

# ============================================================
# 8. PRINCIPAL-RANK-WISE STATISTICS
# ============================================================

rank_rows = []

for k in K_VALUES:

    for rank in range(k):

        raw = rankwise_raw[k][:, rank].astype(np.float64)
        unit = rankwise_unit[k][:, rank].astype(np.float64)

        delta = rankwise_delta[k][:, rank].astype(np.float64)

        low, high = np.percentile(
            delta,
            [2.5, 97.5]
        )

        rank_rows.append({
            "k": k,
            "principal_rank": rank + 1,

            "raw_mean_deg": float(raw.mean()),
            "unit_mean_deg": float(unit.mean()),

            "mean_delta_unit_minus_raw": float(
                delta.mean()
            ),

            "median_delta": float(
                np.median(delta)
            ),

            "bootstrap_q025": float(low),
            "bootstrap_q975": float(high),

            "unit_lower_fraction": float(
                np.mean(delta < 0)
            ),

            "raw_lower_fraction": float(
                np.mean(delta > 0)
            )
        })

rank_summary = pd.DataFrame(rank_rows)

# ============================================================
# 9. VALIDATION
# ============================================================

assert np.isfinite(
    metric_df.select_dtypes("number")
).all().all()

assert np.isfinite(
    metric_summary.select_dtypes("number")
).all().all()

assert np.isfinite(
    rank_summary.select_dtypes("number")
).all().all()

assert len(rank_summary) == sum(K_VALUES)

# ============================================================
# 10. SAVE TO NEW DIRECTORY
# ============================================================

OUT.mkdir(parents=True, exist_ok=False)

metric_df.to_csv(
    OUT / "bootstrap_metric_replicates.csv",
    index=False
)

metric_summary.to_csv(
    OUT / "bootstrap_metric_summary.csv",
    index=False
)

rank_summary.to_csv(
    OUT / "bootstrap_principal_rank_summary.csv",
    index=False
)

np.save(
    OUT / "bootstrap_indices.npy",
    bootstrap_indices
)

np.savez_compressed(
    OUT / "bootstrap_rankwise_angles.npz",

    **{
        f"raw_k{k}": rankwise_raw[k]
        for k in K_VALUES
    },

    **{
        f"unit_k{k}": rankwise_unit[k]
        for k in K_VALUES
    },

    **{
        f"delta_k{k}": rankwise_delta[k]
        for k in K_VALUES
    }
)

with open(
    OUT / "metadata.txt",
    "w"
) as f:

    f.write(
        "RAW / UNIT OBSERVATION-LEVEL BOOTSTRAP V1\n"
    )

    f.write("=" * 65 + "\n")
    f.write(f"N: {N}\n")
    f.write(f"N_BOOT: {N_BOOT}\n")
    f.write(f"SEED: {SEED}\n")
    f.write(f"K_VALUES: {K_VALUES}\n")
    f.write("Sampling: IID observation bootstrap with replacement\n")
    f.write("Pairing: Identical bootstrap indices for Raw and Unit\n")
    f.write("Reference: Original full-data subspace\n")
    f.write("Original Gram: READ ONLY\n")
    f.write("Original Unit eigensystem: READ ONLY\n")
    f.write("No model training or gradient recomputation\n")
    f.write(
        "Intervals: Conditional bootstrap percentile "
        "distributions, not independent-sample p-values\n"
    )
    f.write(
        "Temporal dependence must be assessed separately\n"
    )

# ============================================================
# 11. REPORT
# ============================================================

print("\n" + "=" * 78)
print("BOOTSTRAP METRIC SUMMARY")
print("=" * 78)

selected = metric_summary[
    metric_summary["metric"] == "mean_angle_deg"
]

print(
    selected[[
        "k",
        "raw_mean",
        "unit_mean",
        "mean_delta_unit_minus_raw",
        "bootstrap_q025",
        "bootstrap_q975",
        "unit_lower_fraction"
    ]].to_string(index=False)
)

print("\n" + "=" * 78)
print("BOOTSTRAP PRINCIPAL-RANK SUMMARY")
print("=" * 78)

for k in K_VALUES:

    sub = rank_summary[
        rank_summary["k"] == k
    ]

    print(f"\n===== k={k} =====")

    print(
        sub[[
            "principal_rank",
            "mean_delta_unit_minus_raw",
            "bootstrap_q025",
            "bootstrap_q975",
            "unit_lower_fraction"
        ]].to_string(index=False)
    )

print("\n" + "=" * 78)
print("FINAL VALIDATION")
print("=" * 78)

print("Bootstrap replicates:", N_BOOT)
print("Metric records:", len(metric_df))
print("Principal-rank records:", len(rank_summary))

print(
    "Maximum Raw orthogonality error:",
    orthogonality_max["Raw"]
)

print(
    "Maximum Unit orthogonality error:",
    orthogonality_max["Unit"]
)

print("All outputs finite: PASS")
print("Original artifacts: READ ONLY")
print("Original experiment: NOT RERUN")
print("Output:", OUT)

print("\nOBSERVATION-LEVEL BOOTSTRAP COMPLETE")
