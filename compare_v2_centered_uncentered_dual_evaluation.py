#!/usr/bin/env python3
"""
Dual evaluation of centered and uncentered gradient subspaces.

Experiment A:
    Evaluate both bases against raw independent gradients T.

Experiment B:
    Evaluate both bases against independent gradients centered by the
    training-gradient mean, T - mean(G).

The script reads existing gradient memmaps and sample-index artifacts.
It does not recompute gradients, train a model, or overwrite prior outputs.
"""

import csv
import os
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE = Path("experiments/clean_gradient_subspace_v2")

TRAIN_PATH = BASE / "clean_gradients_float32.dat"

TEST_DIR = BASE / "independent_gradient_collection_v1"
TEST_PATH = TEST_DIR / "independent_gradients_float32.dat"
TEST_INDEX_PATH = TEST_DIR / "independent_sample_indices.npy"
STATUS_PATH = TEST_DIR / "run_status.txt"

SOURCE_INDEX_PATH = (
    BASE
    / "independent_validation_test2"
    / "independent_sample_indices_test2.npy"
)
TRAIN_INDEX_PATH = BASE / "sample_indices.npy"

SAVED_GRAM_PATH = BASE / "clean_gradient_gram.npy"

OUT = BASE / "dual_centered_uncentered_evaluation_v1"

N = 80
M = 20
P = 13_906_278

BATCH_SIZE = 4
RANKS = [5, 10, 20, 30]
CHUNK_SIZE = 131_072

N_BOOT = 50_000
BOOTSTRAP_SEED = 2026_1208
MIN_INDEX_DISTANCE = 24

# Numerical tolerances.
ORTHONORMALITY_TOL = 1e-6
PSD_RELATIVE_TOL = 1e-7
PROJECTION_TOL = 1e-5
IDENTITY_RELATIVE_TOL = 1e-8


# ============================================================
# 2. HELPERS
# ============================================================

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def max_abs(array):
    return float(np.max(np.abs(array)))


def relative_error(actual, reference):
    denominator = max(float(np.max(np.abs(reference))), 1.0)
    return max_abs(actual - reference) / denominator


def min_pairwise_distance(a, b):
    return int(np.min(np.abs(a[:, None] - b[None, :])))


def save_csv(path, rows):
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV: {path}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


def descriptive_stats(values):
    values = np.asarray(values, dtype=np.float64)

    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
    }


def holm_adjust(p_values):
    """Holm-Bonferroni adjusted p-values, preserving input order."""
    p_values = np.asarray(p_values, dtype=np.float64)
    m = len(p_values)

    order = np.argsort(p_values)
    adjusted_sorted = np.empty(m, dtype=np.float64)

    running_max = 0.0
    for position, original_index in enumerate(order):
        candidate = (m - position) * p_values[original_index]
        running_max = max(running_max, candidate)
        adjusted_sorted[position] = min(running_max, 1.0)

    adjusted = np.empty(m, dtype=np.float64)
    for position, original_index in enumerate(order):
        adjusted[original_index] = adjusted_sorted[position]

    return adjusted


def paired_inference(differences, rng):
    """
    Positive differences mean the centered basis has a higher
    projection-energy fraction than the uncentered basis.
    """
    differences = np.asarray(differences, dtype=np.float64)
    n = len(differences)

    bootstrap_indices = rng.integers(
        0, n, size=(N_BOOT, n)
    )
    bootstrap_means = differences[bootstrap_indices].mean(axis=1)

    ci_low, ci_high = np.percentile(
        bootstrap_means, [2.5, 97.5]
    )

    wins = int(np.sum(differences > 0))
    losses = int(np.sum(differences < 0))
    ties = int(np.sum(differences == 0))
    non_ties = wins + losses

    p_value = (
        float(
            binomtest(
                wins,
                n=non_ties,
                p=0.5,
                alternative="two-sided"
            ).pvalue
        )
        if non_ties > 0
        else 1.0
    )

    return {
        "mean_improvement": float(differences.mean()),
        "median_improvement": float(np.median(differences)),
        "bootstrap_ci95_low": float(ci_low),
        "bootstrap_ci95_high": float(ci_high),
        "centered_wins": wins,
        "uncentered_wins": losses,
        "ties": ties,
        "sign_test_p": p_value,
    }


# ============================================================
# 3. PREFLIGHT — NO OUTPUT DIRECTORY CREATED YET
# ============================================================

print("=" * 84)
print("DUAL CENTERED VS UNCENTERED EVALUATION")
print("=" * 84)

required_files = [
    TRAIN_PATH,
    TEST_PATH,
    TEST_INDEX_PATH,
    SOURCE_INDEX_PATH,
    TRAIN_INDEX_PATH,
    STATUS_PATH,
]

for path in required_files:
    require(path.is_file(), f"Missing required input: {path}")

require(
    not OUT.exists(),
    f"Refusing to overwrite existing output: {OUT}"
)

status = STATUS_PATH.read_text().strip()
require(status == "COMPLETE", f"Collection status is not COMPLETE: {status}")

expected_train_bytes = N * P * np.dtype(np.float32).itemsize
expected_test_bytes = M * P * np.dtype(np.float32).itemsize

actual_train_bytes = TRAIN_PATH.stat().st_size
actual_test_bytes = TEST_PATH.stat().st_size

require(
    actual_train_bytes == expected_train_bytes,
    f"Training file size mismatch: expected {expected_train_bytes}, "
    f"found {actual_train_bytes}"
)
require(
    actual_test_bytes == expected_test_bytes,
    f"Test file size mismatch: expected {expected_test_bytes}, "
    f"found {actual_test_bytes}"
)

train_indices = np.load(TRAIN_INDEX_PATH).astype(np.int64)
test_indices = np.load(TEST_INDEX_PATH).astype(np.int64)
source_indices = np.load(SOURCE_INDEX_PATH).astype(np.int64)

require(train_indices.shape == (N * BATCH_SIZE,), "Unexpected train index shape")
require(test_indices.shape == (M * BATCH_SIZE,), "Unexpected test index shape")
require(np.array_equal(test_indices, source_indices),
        "Independent collection indices do not match Test 2")
require(len(np.unique(train_indices)) == len(train_indices),
        "Duplicate training sample indices")
require(len(np.unique(test_indices)) == len(test_indices),
        "Duplicate independent sample indices")
require(len(np.intersect1d(train_indices, test_indices)) == 0,
        "Training/test sample-index overlap")

train_test_distance = min_pairwise_distance(
    train_indices, test_indices
)
# Compute internal test distance without relying on a diagonal infinity
# assignment to an integer array.
test_distance_matrix = np.abs(
    test_indices[:, None] - test_indices[None, :]
).astype(np.float64)
np.fill_diagonal(test_distance_matrix, np.inf)
test_internal_distance = int(test_distance_matrix.min())

require(
    train_test_distance >= MIN_INDEX_DISTANCE,
    f"Train/test temporal separation failed: {train_test_distance}"
)
require(
    test_internal_distance >= MIN_INDEX_DISTANCE,
    f"Test internal temporal separation failed: {test_internal_distance}"
)

print("Training gradients:", (N, P))
print("Independent gradients:", (M, P))
print("Train/test minimum index distance:", train_test_distance)
print("Test internal minimum index distance:", test_internal_distance)
print("Independent indices match Test 2: PASS")
print("Collection status: COMPLETE")
print("Output does not exist: PASS")


# ============================================================
# 4. LOAD EXISTING GRADIENT COLLECTIONS READ-ONLY
# ============================================================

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

print("\nTraining memmap: READ ONLY")
print("Independent memmap: READ ONLY")


# ============================================================
# 5. BUILD RAW GRAM, CROSS-GRAM, AND TEST ENERGIES
# ============================================================

K = np.zeros((N, N), dtype=np.float64)
Q = np.zeros((N, M), dtype=np.float64)
test_norm_sq = np.zeros(M, dtype=np.float64)

num_chunks = (P + CHUNK_SIZE - 1) // CHUNK_SIZE

print("\nConstructing K, Q, and raw independent test energies...")

for chunk_id, start in enumerate(
    range(0, P, CHUNK_SIZE), start=1
):
    end = min(start + CHUNK_SIZE, P)

    gb = np.asarray(G[:, start:end], dtype=np.float64)
    tb = np.asarray(T[:, start:end], dtype=np.float64)

    require(np.isfinite(gb).all(),
            f"Non-finite training gradients in {start}:{end}")
    require(np.isfinite(tb).all(),
            f"Non-finite independent gradients in {start}:{end}")

    K += gb @ gb.T
    Q += gb @ tb.T
    test_norm_sq += np.sum(tb * tb, axis=1)

    print(f"Chunk {chunk_id}/{num_chunks}")

K = 0.5 * (K + K.T)

require(np.isfinite(K).all(), "Non-finite raw Gram")
require(np.isfinite(Q).all(), "Non-finite raw cross-Gram")
require(np.isfinite(test_norm_sq).all(), "Non-finite raw test energy")
require(np.all(test_norm_sq > 0), "Zero raw independent test energy")

saved_gram_audit = "NOT_AVAILABLE"
saved_gram_max_abs_error = None

if SAVED_GRAM_PATH.is_file():
    K_saved = np.load(SAVED_GRAM_PATH).astype(np.float64)
    require(K_saved.shape == (N, N), "Saved Gram has unexpected shape")

    saved_gram_max_abs_error = max_abs(K - K_saved)
    saved_gram_relative_error = relative_error(K, K_saved)

    saved_gram_audit = (
        "PASS"
        if np.allclose(K, K_saved, rtol=1e-5, atol=1e-6)
        else "WARNING_MISMATCH"
    )

    print("\nSaved raw Gram audit:", saved_gram_audit)
    print("Saved raw Gram max absolute error:", saved_gram_max_abs_error)
    print("Saved raw Gram relative error:", saved_gram_relative_error)


# ============================================================
# 6. DERIVE ALL CENTERED QUANTITIES
# ============================================================

# r_i = G_i dot mean(G) = row mean of K.
# q_j = mean(G) dot T_j = column mean of Q.
# grand_mean = ||mean(G)||^2.

row_mean = K.mean(axis=1)
column_mean = Q.mean(axis=0)
grand_mean = float(K.mean())

K_centered = (
    K
    - row_mean[:, None]
    - row_mean[None, :]
    + grand_mean
)
K_centered = 0.5 * (K_centered + K_centered.T)

# Experiment A:
# Centered training basis against raw test target T.
Q_centered_raw_test = Q - column_mean[None, :]

# Experiment B:
# Uncentered training basis against centered test target T - mean(G).
Q_raw_centered_test = Q - row_mean[:, None]

# Experiment B:
# Centered training basis against centered test target T - mean(G).
Q_centered_centered_test = (
    Q
    - row_mean[:, None]
    - column_mean[None, :]
    + grand_mean
)

test_centered_norm_sq = (
    test_norm_sq
    - 2.0 * column_mean
    + grand_mean
)

require(np.isfinite(K_centered).all(), "Non-finite centered Gram")
require(np.isfinite(Q_centered_raw_test).all(),
        "Non-finite centered-basis/raw-test cross-Gram")
require(np.isfinite(Q_raw_centered_test).all(),
        "Non-finite raw-basis/centered-test cross-Gram")
require(np.isfinite(Q_centered_centered_test).all(),
        "Non-finite centered-basis/centered-test cross-Gram")
require(np.isfinite(test_centered_norm_sq).all(),
        "Non-finite centered test energy")
require(np.all(test_centered_norm_sq > 0),
        "Non-positive centered independent test energy")

centered_symmetry_error = max_abs(K_centered - K_centered.T)
centered_row_mean_error = max_abs(K_centered.mean(axis=1))
centered_cross_column_mean_error = max_abs(
    Q_centered_raw_test.mean(axis=0)
)

require(centered_symmetry_error <= 1e-8,
        "Centered Gram symmetry check failed")
require(centered_row_mean_error <= 1e-7,
        "Centered Gram row-mean check failed")
require(centered_cross_column_mean_error <= 1e-7,
        "Centered cross-Gram column-mean check failed")

print("\nCentering identities:")
print("Centered Gram symmetry error:", centered_symmetry_error)
print("Centered Gram row-mean error:", centered_row_mean_error)
print("Centered cross-Gram column-mean error:",
      centered_cross_column_mean_error)
print("Centered test energy minimum:", float(test_centered_norm_sq.min()))


# ============================================================
# 7. EIGENVALUE DECOMPOSITION AND BASIS CONSTRUCTION
# ============================================================

def decompose(K_matrix, name):
    eigenvalues, eigenvectors = np.linalg.eigh(K_matrix)

    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    scale = max(float(eigenvalues[0]), 1.0)
    minimum_eigenvalue = float(eigenvalues.min())

    if minimum_eigenvalue < -PSD_RELATIVE_TOL * scale:
        raise RuntimeError(
            f"{name}: materially negative eigenvalue "
            f"{minimum_eigenvalue}"
        )

    eigenvalues = np.maximum(eigenvalues, 0.0)

    threshold = max(float(eigenvalues[0]) * 1e-10, 1e-12)
    numerical_rank = int(np.sum(eigenvalues > threshold))

    require(
        numerical_rank >= max(RANKS),
        f"{name}: numerical rank {numerical_rank} "
        f"is smaller than requested rank {max(RANKS)}"
    )

    total_energy = float(eigenvalues.sum())
    require(total_energy > 0, f"{name}: zero total spectral energy")

    explained = eigenvalues / total_energy
    cumulative = np.cumsum(explained)

    return {
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "explained": explained,
        "cumulative": cumulative,
        "numerical_rank": numerical_rank,
        "total_energy": total_energy,
        "minimum_eigenvalue_before_clipping": minimum_eigenvalue,
        "threshold": threshold,
    }


def make_basis(eigensystem, gram, name):
    values = eigensystem["eigenvalues"]
    vectors = eigensystem["eigenvectors"]

    selected_values = values[:max(RANKS)]
    selected_vectors = vectors[:, :max(RANKS)]

    require(np.all(selected_values > 0),
            f"{name}: selected eigenvalue is non-positive")

    W = selected_vectors / np.sqrt(selected_values)[None, :]

    basis_gram = W.T @ gram @ W
    identity = np.eye(max(RANKS))

    orth_error = max_abs(basis_gram - identity)

    require(
        orth_error <= ORTHONORMALITY_TOL,
        f"{name}: orthonormality error {orth_error}"
    )

    return W, orth_error


print("\nDecomposing raw Gram...")
raw_eigensystem = decompose(K, "UNCENTERED")

print("Decomposing centered Gram...")
centered_eigensystem = decompose(K_centered, "CENTERED")

W_raw, raw_orth_error = make_basis(
    raw_eigensystem, K, "UNCENTERED"
)
W_centered, centered_orth_error = make_basis(
    centered_eigensystem, K_centered, "CENTERED"
)

print("Uncentered numerical rank:", raw_eigensystem["numerical_rank"])
print("Centered numerical rank:", centered_eigensystem["numerical_rank"])
print("Uncentered orthonormality error:", raw_orth_error)
print("Centered orthonormality error:", centered_orth_error)


# ============================================================
# 8. PROJECT BOTH TEST TARGETS ON BOTH BASES
# ============================================================

# Coefficients are basis-coordinate inner products.
#
# A / raw target:
#   U_raw.T @ T.T = W_raw.T @ Q
#   U_centered.T @ T.T = W_centered.T @ (H @ Q)
#
# B / centered target:
#   U_raw.T @ (T - mean(G)).T
#       = W_raw.T @ (Q - r 1.T)
#   U_centered.T @ (T - mean(G)).T
#       = W_centered.T @ (Q - r 1.T - 1 q + grand_mean)

coefficients = {
    "A_raw_test": {
        "uncentered": W_raw.T @ Q,
        "centered": W_centered.T @ Q_centered_raw_test,
        "test_energy": test_norm_sq,
        "target_name": "raw_independent_gradient",
    },
    "B_centered_test": {
        "uncentered": W_raw.T @ Q_raw_centered_test,
        "centered": W_centered.T @ Q_centered_centered_test,
        "test_energy": test_centered_norm_sq,
        "target_name": "independent_gradient_minus_training_mean",
    },
}

experiments = {
    "A_raw_test": {
        "folder": "experiment_A_raw_test",
        "title": "Experiment A: raw independent test gradients",
    },
    "B_centered_test": {
        "folder": "experiment_B_centered_test",
        "title": "Experiment B: centered independent test gradients",
    },
}

batch_results = {}
summary_rows_by_experiment = {}
paired_rows_by_experiment = {}

for experiment_name, experiment_data in coefficients.items():
    test_energy = experiment_data["test_energy"]
    batch_results[experiment_name] = []
    summary_rows = []
    paired_rows = []

    per_basis_fraction = {}

    for basis_name in ("uncentered", "centered"):
        coeff = experiment_data[basis_name]
        per_basis_fraction[basis_name] = {}

        orth_error = (
            raw_orth_error
            if basis_name == "uncentered"
            else centered_orth_error
        )

        for rank in RANKS:
            projected_energy = np.sum(
                coeff[:rank, :] ** 2,
                axis=0
            )

            fraction = projected_energy / test_energy
            residual_energy = test_energy - projected_energy

            require(np.isfinite(fraction).all(),
                    f"{experiment_name}/{basis_name}: non-finite fraction")
            require(np.all(fraction >= -PROJECTION_TOL),
                    f"{experiment_name}/{basis_name}: negative projection fraction")
            require(np.all(fraction <= 1.0 + PROJECTION_TOL),
                    f"{experiment_name}/{basis_name}: projection exceeds total energy")
            require(np.all(residual_energy >= -PROJECTION_TOL * test_energy),
                    f"{experiment_name}/{basis_name}: negative residual energy")

            fraction = np.clip(fraction, 0.0, 1.0)
            residual_energy = np.maximum(residual_energy, 0.0)
            residual_fraction = residual_energy / test_energy

            per_basis_fraction[basis_name][rank] = fraction

            stats = descriptive_stats(fraction)
            residual_stats = descriptive_stats(residual_fraction)

            summary_rows.append({
                "experiment": experiment_name,
                "target": experiment_data["target_name"],
                "basis": basis_name,
                "rank": rank,
                "num_independent_batches": M,
                "projection_fraction_mean": stats["mean"],
                "projection_fraction_std": stats["std"],
                "projection_fraction_min": stats["min"],
                "projection_fraction_max": stats["max"],
                "residual_fraction_mean": residual_stats["mean"],
                "residual_fraction_std": residual_stats["std"],
                "residual_fraction_min": residual_stats["min"],
                "residual_fraction_max": residual_stats["max"],
                "orthonormality_error": orth_error,
            })

            for batch_id in range(M):
                sample_ids = test_indices[
                    batch_id * BATCH_SIZE:(batch_id + 1) * BATCH_SIZE
                ]

                batch_results[experiment_name].append({
                    "experiment": experiment_name,
                    "target": experiment_data["target_name"],
                    "test_batch_id": batch_id + 1,
                    "test_sample_indices": ";".join(
                        str(int(value)) for value in sample_ids
                    ),
                    "basis": basis_name,
                    "rank": rank,
                    "test_energy": float(test_energy[batch_id]),
                    "test_norm": float(np.sqrt(test_energy[batch_id])),
                    "projected_energy": float(projected_energy[batch_id]),
                    "projection_fraction": float(fraction[batch_id]),
                    "residual_energy": float(residual_energy[batch_id]),
                    "residual_fraction": float(residual_fraction[batch_id]),
                    "orthonormality_error": orth_error,
                })

    # Paired comparisons: same independent batch, same rank, same target.
    rng = np.random.default_rng(
        BOOTSTRAP_SEED + (0 if experiment_name == "A_raw_test" else 1)
    )

    for rank in RANKS:
        uncentered_fraction = per_basis_fraction["uncentered"][rank]
        centered_fraction = per_basis_fraction["centered"][rank]

        difference = centered_fraction - uncentered_fraction
        inference = paired_inference(difference, rng)

        paired_rows.append({
            "experiment": experiment_name,
            "target": experiment_data["target_name"],
            "rank": rank,
            "n_paired_batches": M,
            **inference,
        })

    summary_rows_by_experiment[experiment_name] = summary_rows
    paired_rows_by_experiment[experiment_name] = paired_rows


# ============================================================
# 9. MULTIPLE-TEST CORRECTION
# ============================================================

# Holm correction within each experiment (4 rank-wise tests).
for experiment_name, rows in paired_rows_by_experiment.items():
    adjusted = holm_adjust([row["sign_test_p"] for row in rows])

    for row, p_adjusted in zip(rows, adjusted):
        row["sign_test_p_holm_within_experiment"] = float(p_adjusted)
        row["holm_significant_within_experiment_005"] = bool(
            p_adjusted < 0.05
        )

# Additional global Holm correction across all 8 rank-wise tests.
all_p_values = []
all_rows = []

for experiment_name in ("A_raw_test", "B_centered_test"):
    for row in paired_rows_by_experiment[experiment_name]:
        all_rows.append(row)
        all_p_values.append(row["sign_test_p"])

global_adjusted = holm_adjust(all_p_values)

for row, p_adjusted in zip(all_rows, global_adjusted):
    row["sign_test_p_holm_global_8_tests"] = float(p_adjusted)
    row["holm_significant_global_005"] = bool(p_adjusted < 0.05)


# ============================================================
# 10. CROSS-EXPERIMENT DESCRIPTIVE COMPARISON
# ============================================================

cross_experiment_rows = []

for rank in RANKS:
    A_row = next(
        row for row in paired_rows_by_experiment["A_raw_test"]
        if row["rank"] == rank
    )
    B_row = next(
        row for row in paired_rows_by_experiment["B_centered_test"]
        if row["rank"] == rank
    )

    cross_experiment_rows.append({
        "rank": rank,
        "experiment_A_centered_minus_uncentered_mean":
            A_row["mean_improvement"],
        "experiment_B_centered_minus_uncentered_mean":
            B_row["mean_improvement"],
        "B_minus_A_effect_shift":
            B_row["mean_improvement"] - A_row["mean_improvement"],
        "experiment_A_global_holm_p":
            A_row["sign_test_p_holm_global_8_tests"],
        "experiment_B_global_holm_p":
            B_row["sign_test_p_holm_global_8_tests"],
    })


# ============================================================
# 11. EIGENVALUE DIAGNOSTICS
# ============================================================

eigenvalue_rows = []

for component in range(N):
    eigenvalue_rows.append({
        "component": component + 1,
        "uncentered_eigenvalue":
            float(raw_eigensystem["eigenvalues"][component]),
        "uncentered_explained_variance":
            float(raw_eigensystem["explained"][component]),
        "uncentered_cumulative":
            float(raw_eigensystem["cumulative"][component]),
        "centered_eigenvalue":
            float(centered_eigensystem["eigenvalues"][component]),
        "centered_explained_variance":
            float(centered_eigensystem["explained"][component]),
        "centered_cumulative":
            float(centered_eigensystem["cumulative"][component]),
    })


# ============================================================
# 12. NUMERICAL VALIDATION REPORT
# ============================================================

validation_lines = [
    "DUAL CENTERED VS UNCENTERED EVALUATION",
    "=" * 76,
    f"Training gradient file: {TRAIN_PATH}",
    f"Independent gradient file: {TEST_PATH}",
    f"Training shape: ({N}, {P})",
    f"Independent shape: ({M}, {P})",
    f"Ranks: {RANKS}",
    f"Bootstrap repetitions: {N_BOOT}",
    "",
    "INPUT / INDEX VALIDATION",
    f"Collection status: {status}",
    f"Independent indices equal Test 2: {np.array_equal(test_indices, source_indices)}",
    f"Training/test overlap: {len(np.intersect1d(train_indices, test_indices))}",
    f"Minimum train/test index distance: {train_test_distance}",
    f"Minimum internal test index distance: {test_internal_distance}",
    "",
    "GRAM / CENTERING VALIDATION",
    f"Raw Gram finite: {np.isfinite(K).all()}",
    f"Raw cross-Gram finite: {np.isfinite(Q).all()}",
    f"Centered Gram symmetry error: {centered_symmetry_error:.12e}",
    f"Centered Gram row-mean error: {centered_row_mean_error:.12e}",
    f"Centered cross-Gram column-mean error: {centered_cross_column_mean_error:.12e}",
    f"Minimum raw test energy: {test_norm_sq.min():.12e}",
    f"Minimum centered test energy: {test_centered_norm_sq.min():.12e}",
    f"Saved raw Gram audit: {saved_gram_audit}",
    f"Saved raw Gram max absolute error: {saved_gram_max_abs_error}",
    "",
    "BASIS VALIDATION",
    f"Uncentered numerical rank: {raw_eigensystem['numerical_rank']}",
    f"Centered numerical rank: {centered_eigensystem['numerical_rank']}",
    f"Uncentered minimum eigenvalue before clipping: {raw_eigensystem['minimum_eigenvalue_before_clipping']:.12e}",
    f"Centered minimum eigenvalue before clipping: {centered_eigensystem['minimum_eigenvalue_before_clipping']:.12e}",
    f"Uncentered orthonormality error: {raw_orth_error:.12e}",
    f"Centered orthonormality error: {centered_orth_error:.12e}",
    "",
    "PROJECTION VALIDATION",
    "All projection fractions finite and within [0, 1] tolerance: PASS",
    "All residual energies non-negative within tolerance: PASS",
    "All requested ranks evaluated: PASS",
    "",
    "STATISTICAL VALIDATION",
    f"Paired batches per rank and experiment: {M}",
    "Paired bootstrap confidence intervals: computed",
    "Exact two-sided sign tests: computed",
    "Holm correction within each experiment: computed",
    "Global Holm correction across 8 tests: computed",
]

require(
    all(
        row["n_paired_batches"] == M
        for rows in paired_rows_by_experiment.values()
        for row in rows
    ),
    "Paired sample count validation failed"
)


# ============================================================
# 13. SAVE TO A NEW OUTPUT DIRECTORY — NEVER OVERWRITE
# ============================================================

# Recheck immediately before creating output.
require(not OUT.exists(), f"Output appeared during run; refusing: {OUT}")

OUT.mkdir(parents=True, exist_ok=False)

for experiment_name, experiment_config in experiments.items():
    experiment_dir = OUT / experiment_config["folder"]
    experiment_dir.mkdir(parents=True, exist_ok=False)

    save_csv(
        experiment_dir / "batch_results.csv",
        batch_results[experiment_name]
    )
    save_csv(
        experiment_dir / "summary.csv",
        summary_rows_by_experiment[experiment_name]
    )
    save_csv(
        experiment_dir / "paired_statistics.csv",
        paired_rows_by_experiment[experiment_name]
    )

save_csv(
    OUT / "cross_experiment_comparison.csv",
    cross_experiment_rows
)
save_csv(
    OUT / "eigenvalue_diagnostics.csv",
    eigenvalue_rows
)

(OUT / "numerical_validation.txt").write_text(
    "\n".join(validation_lines) + "\n"
)

summary_lines = [
    "DUAL CENTERED VS UNCENTERED EVALUATION",
    "=" * 84,
    "",
    "Interpretation convention:",
    "  centered_minus_uncentered > 0 means the centered basis has",
    "  a higher projection-energy fraction for the specified target.",
    "",
    "Experiment A: raw independent test gradients",
    "  Both bases are evaluated against the original independent gradients.",
    "",
    "Experiment B: centered independent test gradients",
    "  Both bases are evaluated against T - mean(training gradients).",
    "",
    "Statistical tests:",
    "  Paired bootstrap percentile CI (95%), exact two-sided sign test,",
    "  Holm correction within each experiment, and global Holm correction",
    "  across all eight rank-wise tests.",
    "",
]

for experiment_name in ("A_raw_test", "B_centered_test"):
    summary_lines.append("=" * 84)
    summary_lines.append(experiments[experiment_name]["title"])
    summary_lines.append("-" * 84)

    for row in paired_rows_by_experiment[experiment_name]:
        summary_lines.append(
            f"Rank {row['rank']:2d}: "
            f"mean_delta={row['mean_improvement']:+.8f}, "
            f"95% CI=[{row['bootstrap_ci95_low']:+.8f}, "
            f"{row['bootstrap_ci95_high']:+.8f}], "
            f"wins={row['centered_wins']}, "
            f"losses={row['uncentered_wins']}, "
            f"p={row['sign_test_p']:.8g}, "
            f"Holm-within={row['sign_test_p_holm_within_experiment']:.8g}, "
            f"Holm-global={row['sign_test_p_holm_global_8_tests']:.8g}"
        )

    summary_lines.append("")

summary_lines.extend([
    "=" * 84,
    "IMPORTANT LIMITATION",
    "The two experiments use different target vectors and denominators.",
    "Their effect sizes answer different scientific questions and must not",
    "be pooled as if they were measurements of the same outcome.",
    "",
    "No gradient was recomputed and no model was trained.",
    "Input gradient files were opened read-only.",
    f"Output directory: {OUT}",
])

(OUT / "experiment_summary.txt").write_text(
    "\n".join(summary_lines) + "\n"
)

print("\n" + "=" * 84)
print("DUAL EVALUATION COMPLETED")
print("=" * 84)
print("Output directory:", OUT)
print("Original gradient files: READ ONLY")
print("Existing experiment outputs: PRESERVED")
print("Numerical validation: PASS")
print("Statistical analysis: COMPLETE")
