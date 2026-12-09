
import csv
import hashlib
import time
import numpy as np
from pathlib import Path

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE = Path("experiments/clean_gradient_subspace_v2")

RAW_PATH = BASE / "clean_gradient_gram.npy"

UNIT_PATH = (
    BASE / "independent_validation_unit"
    / "unit_gram_eigensystem.npz"
)

INDEX_PATH = (
    BASE / "independent_validation_test2"
    / "independent_sample_indices_test2.npy"
)

OUT = BASE / "raw_unit_observation_loo_v1"

N = 80
HALF = 40

K_VALUES = [5, 10, 15, 20, 25, 30]

N_SPLITS = 2000
SEED = 20261208
EIG_TOL = 1e-10

if OUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite: {OUT}"
    )


# ============================================================
# 2. UTILITIES
# ============================================================

def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def eigensystem(M, indices):

    indices = np.asarray(indices, dtype=int)

    sub = M[np.ix_(indices, indices)]
    sub = 0.5 * (sub + sub.T)

    values, vectors = np.linalg.eigh(sub)

    order = np.argsort(values)[::-1]

    values = values[order]
    vectors = vectors[:, order]

    if not np.isfinite(values).all():
        raise RuntimeError("Non-finite eigenvalues")

    if values[0] <= 0:
        raise RuntimeError("Invalid leading eigenvalue")

    if values[len(K_VALUES)-1] <= (
        values[0] * EIG_TOL
    ):
        raise RuntimeError(
            "Insufficient numerical rank"
        )

    return values, vectors


# ============================================================
# 3. COMPUTE PRINCIPAL ANGLES
# ============================================================

def mean_angles(M, A, B, eig_A, eig_B):

    la, VA = eig_A
    lb, VB = eig_B

    K_AB = M[np.ix_(A, B)]

    results = {}

    for k in K_VALUES:

        overlap = (
            VA[:, :k].T
            @ K_AB
            @ VB[:, :k]
        ) / np.sqrt(
            la[:k, None] * lb[None, :k]
        )

        singular = np.linalg.svd(
            overlap,
            compute_uv=False
        )

        singular = np.clip(
            singular, 0.0, 1.0
        )

        angles = np.degrees(
            np.arccos(singular)
        )

        if not np.isfinite(angles).all():
            raise RuntimeError(
                "Non-finite principal angles"
            )

        results[k] = float(angles.mean())

    return results


# ============================================================
# 4. LOAD AND VERIFY INPUTS
# ============================================================

print("=" * 78)
print("RAW / UNIT OBSERVATION-LEVEL LOO V1")
print("=" * 78)

K_raw = np.load(RAW_PATH).astype(np.float64)

unit_data = np.load(UNIT_PATH)

norms = unit_data["row_norms"].astype(np.float64)

indices = np.load(INDEX_PATH).astype(int)

assert K_raw.shape == (N, N)
assert norms.shape == (N,)
assert indices.shape == (N,)
assert len(np.unique(indices)) == N

assert np.isfinite(K_raw).all()
assert np.all(norms > 0)

K_raw = 0.5 * (K_raw + K_raw.T)

diagonal_norms = np.sqrt(np.diag(K_raw))

norm_error = np.max(
    np.abs(norms - diagonal_norms)
    / diagonal_norms
)

if norm_error > 1e-5:
    raise RuntimeError(
        "Raw/Unit provenance mismatch"
    )

K_unit = (
    K_raw
    / norms[:, None]
    / norms[None, :]
)

K_unit = 0.5 * (K_unit + K_unit.T)

saved_values = unit_data["eigenvalues"]
saved_vectors = unit_data["eigenvectors"]

K_unit_saved = (
    saved_vectors * saved_values[None, :]
) @ saved_vectors.T

reconstruction_error = (
    np.linalg.norm(
        K_unit - K_unit_saved,
        ord="fro"
    )
    / np.linalg.norm(
        K_unit_saved,
        ord="fro"
    )
)

if reconstruction_error > 1e-5:
    raise RuntimeError(
        "Unit Gram reconstruction failed"
    )

if not np.allclose(
    np.diag(K_unit), 1.0, atol=1e-5
):
    raise RuntimeError("Invalid Unit diagonal")

print("\nINPUT VERIFICATION")
print("Raw shape:", K_raw.shape)
print("Unit shape:", K_unit.shape)
print("Observations:", N)
print("Unique original indices:", len(np.unique(indices)))
print("Norm relative error:", norm_error)
print("Unit reconstruction error:", reconstruction_error)
print("Raw SHA256:", sha256(RAW_PATH))
print("Unit SHA256:", sha256(UNIT_PATH))
print("Index SHA256:", sha256(INDEX_PATH))


# ============================================================
# 5. PREPARE OUTPUT
# ============================================================

OUT.mkdir(parents=True)

(OUT / "run_status.txt").write_text(
    "RUNNING\n"
)

# Arrays indexed by:
# [partition, observation_position, rank_position]

shape = (N_SPLITS, N, len(K_VALUES))

loo_raw_all = np.empty(shape, dtype=np.float64)
loo_unit_all = np.empty(shape, dtype=np.float64)

loo_delta_all = np.empty(shape, dtype=np.float64)
influence_all = np.empty(shape, dtype=np.float64)

baseline_raw_all = np.empty(
    (N_SPLITS, len(K_VALUES)),
    dtype=np.float64
)

baseline_unit_all = np.empty(
    (N_SPLITS, len(K_VALUES)),
    dtype=np.float64
)

baseline_delta_all = np.empty(
    (N_SPLITS, len(K_VALUES)),
    dtype=np.float64
)


# ============================================================
# 6. REPRODUCE ORIGINAL MONTE CARLO PARTITIONS
# ============================================================

rng = np.random.default_rng(SEED)

DETAIL_PATH = (
    OUT / "loo_partition_level_results.csv"
)

DETAIL_FIELDS = [
    "split_id",
    "held_out_position",
    "original_sample_index",
    "k",
    "baseline_raw_angle",
    "baseline_unit_angle",
    "baseline_delta",
    "loo_raw_angle",
    "loo_unit_angle",
    "loo_delta",
    "influence_delta",
]

start_time = time.perf_counter()

with open(
    DETAIL_PATH, "w", newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=DETAIL_FIELDS
    )

    writer.writeheader()

    for split_id in range(N_SPLITS):

        permutation = rng.permutation(N)

        A = permutation[:HALF]
        B = permutation[HALF:]

        assert len(np.intersect1d(A, B)) == 0

        # ----------------------------------------------------
        # Baseline eigensystems
        # ----------------------------------------------------

        raw_A = eigensystem(K_raw, A)
        raw_B = eigensystem(K_raw, B)

        unit_A = eigensystem(K_unit, A)
        unit_B = eigensystem(K_unit, B)

        # ----------------------------------------------------
        # Baseline comparison
        # ----------------------------------------------------

        baseline_raw = mean_angles(
            K_raw, A, B, raw_A, raw_B
        )

        baseline_unit = mean_angles(
            K_unit, A, B, unit_A, unit_B
        )

        baseline_delta = np.array([
            baseline_unit[k] - baseline_raw[k]
            for k in K_VALUES
        ])

        baseline_raw_vector = np.array([
            baseline_raw[k] for k in K_VALUES
        ])

        baseline_unit_vector = np.array([
            baseline_unit[k] for k in K_VALUES
        ])

        baseline_raw_all[split_id] = (
            baseline_raw_vector
        )

        baseline_unit_all[split_id] = (
            baseline_unit_vector
        )

        baseline_delta_all[split_id] = (
            baseline_delta
        )

        # ----------------------------------------------------
        # Leave one observation out
        # ----------------------------------------------------

        for held in permutation:

            if held in A:

                A_loo = A[A != held]
                B_loo = B

                raw_loo_A = eigensystem(
                    K_raw, A_loo
                )

                unit_loo_A = eigensystem(
                    K_unit, A_loo
                )

                # Reuse unchanged B eigensystems.
                raw_loo = mean_angles(
                    K_raw,
                    A_loo,
                    B_loo,
                    raw_loo_A,
                    raw_B
                )

                unit_loo = mean_angles(
                    K_unit,
                    A_loo,
                    B_loo,
                    unit_loo_A,
                    unit_B
                )

            else:

                A_loo = A
                B_loo = B[B != held]

                raw_loo_B = eigensystem(
                    K_raw, B_loo
                )

                unit_loo_B = eigensystem(
                    K_unit, B_loo
                )

                # Reuse unchanged A eigensystems.
                raw_loo = mean_angles(
                    K_raw,
                    A_loo,
                    B_loo,
                    raw_A,
                    raw_loo_B
                )

                unit_loo = mean_angles(
                    K_unit,
                    A_loo,
                    B_loo,
                    unit_A,
                    unit_loo_B
                )

            raw_vector = np.array([
                raw_loo[k] for k in K_VALUES
            ])

            unit_vector = np.array([
                unit_loo[k] for k in K_VALUES
            ])

            delta_vector = unit_vector - raw_vector

            influence_vector = (
                delta_vector - baseline_delta
            )

            loo_raw_all[split_id, held] = raw_vector
            loo_unit_all[split_id, held] = unit_vector
            loo_delta_all[split_id, held] = delta_vector
            influence_all[split_id, held] = influence_vector

            for j, k in enumerate(K_VALUES):

                writer.writerow({
                    "split_id": split_id + 1,
                    "held_out_position": int(held),
                    "original_sample_index": int(indices[held]),
                    "k": k,
                    "baseline_raw_angle":
                        baseline_raw_vector[j],
                    "baseline_unit_angle":
                        baseline_unit_vector[j],
                    "baseline_delta":
                        baseline_delta[j],
                    "loo_raw_angle":
                        raw_vector[j],
                    "loo_unit_angle":
                        unit_vector[j],
                    "loo_delta":
                        delta_vector[j],
                    "influence_delta":
                        influence_vector[j],
                })

        if (split_id + 1) % 100 == 0:

            elapsed = time.perf_counter() - start_time

            print(
                f"Partitions: {split_id+1}/{N_SPLITS}"
                f" | elapsed={elapsed:.1f}s"
            )


# ============================================================
# 7. OBSERVATION-LEVEL SUMMARY
# ============================================================

summary_rows = []

for obs in range(N):

    for j, k in enumerate(K_VALUES):

        loo_delta = loo_delta_all[:, obs, j]

        influence = influence_all[:, obs, j]

        wins = int(np.sum(loo_delta < 0))
        losses = int(np.sum(loo_delta > 0))
        ties = int(np.sum(loo_delta == 0))

        mean_influence = float(influence.mean())

        influence_sd = float(
            influence.std(ddof=1)
        )

        influence_se = (
            influence_sd / np.sqrt(N_SPLITS)
        )

        loo_mean = float(loo_delta.mean())

        loo_sd = float(
            loo_delta.std(ddof=1)
        )

        loo_se = loo_sd / np.sqrt(N_SPLITS)

        summary_rows.append({

            "observation_position": obs,
            "original_sample_index": int(indices[obs]),
            "k": k,

            "baseline_mean_delta":
                float(baseline_delta_all[:, j].mean()),

            "loo_mean_delta":
                loo_mean,

            "loo_mc_ci95_low":
                loo_mean - 1.96 * loo_se,

            "loo_mc_ci95_high":
                loo_mean + 1.96 * loo_se,

            "mean_influence_delta":
                mean_influence,

            "influence_mc_ci95_low":
                mean_influence - 1.96 * influence_se,

            "influence_mc_ci95_high":
                mean_influence + 1.96 * influence_se,

            "influence_partition_q025":
                float(np.percentile(influence, 2.5)),

            "influence_partition_q975":
                float(np.percentile(influence, 97.5)),

            "mean_raw_angle":
                float(loo_raw_all[:, obs, j].mean()),

            "mean_unit_angle":
                float(loo_unit_all[:, obs, j].mean()),

            "unit_wins":
                wins,

            "raw_wins":
                losses,

            "ties":
                ties,

            "unit_win_rate":
                wins / N_SPLITS,

            "mean_absolute_influence":
                float(np.mean(np.abs(influence))),

            "maximum_absolute_influence":
                float(np.max(np.abs(influence))),
        })


SUMMARY_PATH = OUT / "loo_observation_summary.csv"

with open(
    SUMMARY_PATH, "w", newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(summary_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary_rows)


# ============================================================
# 8. RANK OBSERVATION INFLUENCE
# ============================================================

ranked_rows = []

for k in K_VALUES:

    selected = [
        r for r in summary_rows
        if r["k"] == k
    ]

    selected.sort(
        key=lambda r: abs(r["mean_influence_delta"]),
        reverse=True
    )

    for rank, row in enumerate(selected, start=1):

        ranked_rows.append({
            **row,
            "influence_rank": rank
        })


RANKED_PATH = (
    OUT / "loo_influential_observations.csv"
)

with open(
    RANKED_PATH, "w", newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(ranked_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(ranked_rows)


# ============================================================
# 9. VALIDATION
# ============================================================

assert np.isfinite(loo_raw_all).all()
assert np.isfinite(loo_unit_all).all()
assert np.isfinite(loo_delta_all).all()
assert np.isfinite(influence_all).all()

assert loo_delta_all.shape == shape

expected_rows = (
    N_SPLITS * N * len(K_VALUES)
)

assert expected_rows == 960000

assert len(summary_rows) == N * len(K_VALUES)

# Paired identity verification.
identity_error = np.max(
    np.abs(
        loo_delta_all
        - (loo_unit_all - loo_raw_all)
    )
)

if identity_error > 1e-10:
    raise RuntimeError(
        "Paired delta identity failure"
    )

elapsed = time.perf_counter() - start_time

# ============================================================
# 10. METADATA
# ============================================================

with open(
    OUT / "run_metadata.txt", "w"
) as f:

    f.write("RAW / UNIT OBSERVATION-LEVEL LOO V1\n")
    f.write("=" * 65 + "\n")
    f.write(f"Observations: {N}\n")
    f.write(f"Partitions: {N_SPLITS}\n")
    f.write(f"Seed: {SEED}\n")
    f.write(f"Ranks: {K_VALUES}\n")
    f.write("Partition design: original 40/40 split\n")
    f.write("LOO design: 39/40 or 40/39\n")
    f.write("Comparison: paired Raw versus Unit\n")
    f.write(f"Raw SHA256: {sha256(RAW_PATH)}\n")
    f.write(f"Unit SHA256: {sha256(UNIT_PATH)}\n")
    f.write(f"Index SHA256: {sha256(INDEX_PATH)}\n")
    f.write(f"Rows: {expected_rows}\n")
    f.write(f"Identity error: {identity_error}\n")
    f.write(f"Runtime seconds: {elapsed:.4f}\n")
    f.write("Original artifacts: READ ONLY\n")
    f.write("Model training: NONE\n")


(OUT / "run_status.txt").write_text(
    "COMPLETED\n"
)


# ============================================================
# 11. REPORT
# ============================================================

print("\n" + "=" * 78)
print("OBSERVATION-LEVEL LOO RESULTS")
print("=" * 78)

for k in K_VALUES:

    selected = [
        r for r in summary_rows
        if r["k"] == k
    ]

    most_influential = max(
        selected,
        key=lambda r: abs(r["mean_influence_delta"])
    )

    print(
        f"k={k:2d}"
        f" | baseline={most_influential['baseline_mean_delta']:.6f}"
        f" | largest |influence|="
        f"{abs(most_influential['mean_influence_delta']):.6f}"
        f" | sample_index="
        f"{most_influential['original_sample_index']}"
    )

print("\nOUTPUT VALIDATION")
print("Partition-level rows:", expected_rows)
print("Observation summaries:", len(summary_rows))
print("Paired identity error:", identity_error)
print("All finite: PASS")
print("Runtime seconds:", elapsed)

print("\nOUTPUT DIRECTORY:", OUT)
print("LOO OBSERVATION-LEVEL ANALYSIS COMPLETE")
