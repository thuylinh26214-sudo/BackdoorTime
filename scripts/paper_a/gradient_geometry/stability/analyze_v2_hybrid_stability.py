import os
import csv
import numpy as np

BASE = "experiments/clean_gradient_subspace_v2"

GRADIENT_PATH = os.path.join(
    BASE, "clean_gradients_float32.dat"
)

OUT = os.path.join(
    BASE, "hybrid_stability_v1"
)

N = 80
P = 13906278
CHUNK = 100000

RANKS = [5, 10, 20, 30]
SPLITS = 10
SEED = 20261207

print("=" * 70)
print("HYBRID BASIS STABILITY ANALYSIS")
print("=" * 70)

if os.path.exists(OUT):
    raise FileExistsError(
        "Refusing to overwrite: " + OUT
    )

expected_bytes = N * P * 4

if os.path.getsize(GRADIENT_PATH) != expected_bytes:
    raise RuntimeError("Gradient file size mismatch")

G = np.memmap(
    GRADIENT_PATH,
    dtype=np.float32,
    mode="r",
    shape=(N, P)
)

# ==================================================
# 1. COMPUTE FULL GRAM MATRIX
# ==================================================

print("\nComputing full Gram matrix...")

K = np.zeros((N, N), dtype=np.float64)

for chunk_id, start in enumerate(
    range(0, P, CHUNK), start=1
):
    end = min(start + CHUNK, P)

    block = np.asarray(
        G[:, start:end],
        dtype=np.float64
    )

    if not np.isfinite(block).all():
        raise RuntimeError("Non-finite gradient")

    K += block @ block.T

    print(f"Chunk {chunk_id} complete")

K = 0.5 * (K + K.T)

if not np.isfinite(K).all():
    raise RuntimeError("Invalid Gram matrix")

print("Gram symmetry:", np.max(np.abs(K-K.T)))

# ==================================================
# 2. BUILD BASIS IN GRAM SPACE
# ==================================================

def build_basis(indices, rank, method):

    idx = np.asarray(indices, dtype=int)

    m = len(idx)

    Ks = K[np.ix_(idx, idx)]

    if method == "uncentered":

        values, vectors = np.linalg.eigh(Ks)

        order = np.argsort(values)[::-1]

        values = values[order]
        vectors = vectors[:, order]

        threshold = max(
            values[0] * 1e-12, 1e-12
        )

        if np.sum(values > threshold) < rank:
            raise RuntimeError("Insufficient raw rank")

        W = (
            vectors[:, :rank]
            / np.sqrt(values[:rank])[None, :]
        )

        Bsmall = W

    elif method == "hybrid":

        one = np.ones(m, dtype=np.float64)

        C = (
            np.eye(m)
            - np.ones((m, m), dtype=np.float64) / m
        )

        Kc = C @ Ks @ C
        Kc = 0.5 * (Kc + Kc.T)

        values, vectors = np.linalg.eigh(Kc)

        order = np.argsort(values)[::-1]

        values = values[order]
        vectors = vectors[:, order]

        threshold = max(
            values[0] * 1e-12, 1e-12
        )

        if np.sum(values > threshold) < rank - 1:
            raise RuntimeError("Insufficient centered rank")

        mean_norm_sq = (
            one @ Ks @ one
        ) / (m * m)

        if mean_norm_sq <= 1e-15:
            raise RuntimeError("Invalid mean gradient")

        mean_norm = np.sqrt(mean_norm_sq)

        W = (
            vectors[:, :rank-1]
            / np.sqrt(values[:rank-1])[None, :]
        )

        # Unit mean-gradient coefficient representation.
        mean_coeff = one / (m * mean_norm)

        # Centered gradient inner products with mean direction.
        q = (
            Ks @ one / (m * mean_norm)
            - mean_norm * one
        )

        a = W.T @ q

        # Orthogonalized mean direction.
        residual = mean_coeff - W @ a

        residual_norm_sq = (
            residual @ Ks @ residual
        )

        if residual_norm_sq <= 1e-12:
            raise RuntimeError("Invalid mean residual")

        residual /= np.sqrt(residual_norm_sq)

        Bsmall = np.column_stack([
            W,
            residual
        ])

    else:
        raise ValueError(method)

    # Verify orthonormality in parameter space.
    basis_gram = Bsmall.T @ Ks @ Bsmall

    orth_error = np.max(
        np.abs(
            basis_gram - np.eye(rank)
        )
    )

    if orth_error > 1e-7:
        raise RuntimeError(
            f"Orthonormality failure: {orth_error}"
        )

    # Embed coefficients into full 80-row coordinates.
    B = np.zeros((N, rank), dtype=np.float64)

    B[idx, :] = Bsmall

    return B, orth_error


# ==================================================
# 3. PRINCIPAL ANGLES
# ==================================================

def compare_bases(B1, B2):

    cross = B1.T @ K @ B2

    singular = np.linalg.svd(
        cross,
        compute_uv=False
    )

    singular = np.clip(singular, 0.0, 1.0)

    angles = np.degrees(
        np.arccos(singular)
    )

    chordal = np.sqrt(
        np.sum(1.0 - singular**2)
    )

    return {
        "max_angle": angles.max(),
        "mean_angle": angles.mean(),
        "chordal": chordal,
        "projection_distance": np.sqrt(2) * chordal
    }


# ==================================================
# 4. FULL REFERENCE BASES
# ==================================================

print("\nBuilding full reference bases...")

ALL = np.arange(N)

full_bases = {}

for method in ["uncentered", "hybrid"]:

    for rank in RANKS:

        B, error = build_basis(
            ALL, rank, method
        )

        full_bases[(method, rank)] = B

        print(
            f"{method} rank={rank} "
            f"orth_error={error:.3e}"
        )


# ==================================================
# 5. REPEATED SPLIT-HALF
# ==================================================

print("\nRunning repeated split-half...")

rng = np.random.default_rng(SEED)

split_rows = []
full_rows = []

for split_id in range(SPLITS):

    permutation = rng.permutation(N)

    A = permutation[:N//2]
    B = permutation[N//2:]

    for method in ["uncentered", "hybrid"]:

        for rank in RANKS:

            BA, errA = build_basis(
                A, rank, method
            )

            BB, errB = build_basis(
                B, rank, method
            )

            reference = full_bases[
                (method, rank)
            ]

            # Half A versus Half B.
            ab = compare_bases(BA, BB)

            split_rows.append({
                "split": split_id + 1,
                "method": method,
                "rank": rank,
                "max_angle": ab["max_angle"],
                "mean_angle": ab["mean_angle"],
                "chordal_distance": ab["chordal"],
                "orth_error_A": errA,
                "orth_error_B": errB
            })

            # Each half versus full reference.
            for half_name, basis in [
                ("A", BA),
                ("B", BB)
            ]:

                result = compare_bases(
                    basis, reference
                )

                full_rows.append({
                    "split": split_id + 1,
                    "half": half_name,
                    "method": method,
                    "rank": rank,
                    "max_angle": result["max_angle"],
                    "mean_angle": result["mean_angle"],
                    "chordal_distance": result["chordal"]
                })

    print(
        f"Split {split_id+1}/{SPLITS} complete"
    )


# ==================================================
# 6. LEAVE-ONE-BATCH-OUT
# ==================================================

print("\nRunning leave-one-batch-out...")

loo_rows = []

for held in range(N):

    indices = np.delete(ALL, held)

    for method in ["uncentered", "hybrid"]:

        for rank in RANKS:

            B, orth_error = build_basis(
                indices, rank, method
            )

            reference = full_bases[
                (method, rank)
            ]

            result = compare_bases(
                B, reference
            )

            loo_rows.append({
                "held_out_batch": held + 1,
                "method": method,
                "rank": rank,
                "max_angle": result["max_angle"],
                "mean_angle": result["mean_angle"],
                "chordal_distance": result["chordal"],
                "orthonormality_error": orth_error
            })

    if (held + 1) % 10 == 0:
        print(f"LOO {held+1}/{N} complete")


# ==================================================
# 7. SAVE RESULTS
# ==================================================

os.makedirs(OUT)

def save_csv(filename, rows):

    path = os.path.join(OUT, filename)

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    return path


split_path = save_csv(
    "split_half_pairwise.csv",
    split_rows
)

full_path = save_csv(
    "split_half_vs_full.csv",
    full_rows
)

loo_path = save_csv(
    "leave_one_batch_out.csv",
    loo_rows
)


# ==================================================
# 8. SUMMARY
# ==================================================

summary_rows = []

for method in ["uncentered", "hybrid"]:

    for rank in RANKS:

        selected_split = [
            r for r in split_rows
            if r["method"] == method
            and r["rank"] == rank
        ]

        selected_loo = [
            r for r in loo_rows
            if r["method"] == method
            and r["rank"] == rank
        ]

        summary_rows.append({

            "method": method,
            "rank": rank,

            "split_half_max_angle_mean":
                np.mean([
                    r["max_angle"]
                    for r in selected_split
                ]),

            "split_half_chordal_mean":
                np.mean([
                    r["chordal_distance"]
                    for r in selected_split
                ]),

            "loo_max_angle_mean":
                np.mean([
                    r["max_angle"]
                    for r in selected_loo
                ]),

            "loo_max_angle_max":
                np.max([
                    r["max_angle"]
                    for r in selected_loo
                ]),

            "loo_chordal_mean":
                np.mean([
                    r["chordal_distance"]
                    for r in selected_loo
                ]),

            "loo_chordal_max":
                np.max([
                    r["chordal_distance"]
                    for r in selected_loo
                ])
        })


summary_path = save_csv(
    "stability_summary.csv",
    summary_rows
)


# ==================================================
# 9. FINAL REPORT
# ==================================================

print("\n" + "=" * 70)
print("HYBRID STABILITY SUMMARY")
print("=" * 70)

for row in summary_rows:

    print(
        f"{row['method']:12s} "
        f"rank={row['rank']:2d} | "
        f"split chordal="
        f"{row['split_half_chordal_mean']:.6f} | "
        f"LOO chordal="
        f"{row['loo_chordal_mean']:.6f} | "
        f"LOO max angle="
        f"{row['loo_max_angle_max']:.3f}"
    )

print("\nOutput directory:", OUT)
print("Split-half:", split_path)
print("Split vs full:", full_path)
print("Leave-one-batch-out:", loo_path)
print("Summary:", summary_path)

print("\nOriginal gradients: READ ONLY")
print("Original V2 basis: NOT MODIFIED")
print("All basis orthonormality checks: PASS")

print("\nHYBRID STABILITY ANALYSIS COMPLETE")
