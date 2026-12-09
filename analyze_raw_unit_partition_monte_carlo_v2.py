import os
import csv
import hashlib
import math
import numpy as np
from pathlib import Path

BASE = Path("experiments/clean_gradient_subspace_v2")

RAW_PATH = BASE / "clean_gradient_gram.npy"
UNIT_PATH = (
    BASE / "independent_validation_unit"
    / "unit_gram_eigensystem.npz"
)

OUT = BASE / "raw_unit_partition_mc_v2"

N = 80
HALF = 40
K_VALUES = [5, 10, 15, 20, 25, 30]
N_SPLITS = 2000
SEED = 20261208
EIG_TOL = 1e-10

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite: {OUT}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def exact_sign_p(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0

    m = min(wins, losses)

    log_prob = (
        math.lgamma(n + 1)
        - math.lgamma(m + 1)
        - math.lgamma(n - m + 1)
        - n * math.log(2)
    )

    prob = math.exp(log_prob)
    tail = prob

    for x in range(m, 0, -1):
        prob *= x / (n - x + 1)
        tail += prob

    return min(1.0, 2.0 * tail)


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.ones(len(p_values))
    running = 0.0
    m = len(p_values)

    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p_values[idx])
        running = max(running, value)
        adjusted[idx] = running

    return adjusted


def eigensystem(M):
    values, vectors = np.linalg.eigh(
        0.5 * (M + M.T)
    )
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]


def split_mean_angles(M, A, B):
    KAA = M[np.ix_(A, A)]
    KBB = M[np.ix_(B, B)]
    KAB = M[np.ix_(A, B)]

    la, VA = eigensystem(KAA)
    lb, VB = eigensystem(KBB)

    results = {}

    for k in K_VALUES:
        if (
            la[k-1] <= la[0] * EIG_TOL
            or lb[k-1] <= lb[0] * EIG_TOL
        ):
            raise RuntimeError(
                f"Insufficient numerical rank at k={k}"
            )

        overlap = (
            VA[:, :k].T @ KAB @ VB[:, :k]
        ) / np.sqrt(
            la[:k, None] * lb[None, :k]
        )

        singular = np.linalg.svd(
            overlap,
            compute_uv=False
        )

        singular = np.clip(singular, 0.0, 1.0)

        angles = np.degrees(np.arccos(singular))

        if not np.isfinite(angles).all():
            raise RuntimeError("Non-finite principal angles")

        results[k] = float(np.mean(angles))

    return results


print("=" * 78)
print("RAW / UNIT PARTITION MONTE CARLO V2")
print("=" * 78)

# --------------------------------------------------
# 1. LOAD AND VERIFY INPUTS
# --------------------------------------------------

K_raw = np.load(RAW_PATH).astype(np.float64)
unit_data = np.load(UNIT_PATH)

norms = unit_data["row_norms"].astype(np.float64)
eigvals = unit_data["eigenvalues"].astype(np.float64)
eigvecs = unit_data["eigenvectors"].astype(np.float64)

assert K_raw.shape == (N, N)
assert norms.shape == (N,)
assert len(eigvals) == N
assert eigvecs.shape == (N, N)

assert np.isfinite(K_raw).all()
assert np.all(norms > 0)

K_raw = 0.5 * (K_raw + K_raw.T)

diagonal_norms = np.sqrt(np.diag(K_raw))

norm_error = np.max(
    np.abs(norms - diagonal_norms)
    / diagonal_norms
)

if norm_error > 1e-5:
    raise RuntimeError("Unit row norm provenance mismatch")

K_unit = (
    K_raw / norms[:, None] / norms[None, :]
)

K_unit = 0.5 * (K_unit + K_unit.T)

K_unit_saved = (
    eigvecs * eigvals[None, :]
) @ eigvecs.T

reconstruction_error = (
    np.linalg.norm(K_unit - K_unit_saved, ord="fro")
    / np.linalg.norm(K_unit_saved, ord="fro")
)

if reconstruction_error > 1e-5:
    raise RuntimeError("Unit Gram reconstruction mismatch")

assert np.allclose(
    np.diag(K_unit), 1.0, atol=1e-5
)

print("\nINPUT VERIFICATION")
print("Raw shape:", K_raw.shape)
print("Unit shape:", K_unit.shape)
print("Row norm relative error:", norm_error)
print("Unit reconstruction error:", reconstruction_error)
print("Raw SHA256:", sha256(RAW_PATH))
print("Unit SHA256:", sha256(UNIT_PATH))

# --------------------------------------------------
# 2. INDEPENDENT RANDOM PARTITION DRAWS
# --------------------------------------------------

rng = np.random.default_rng(SEED)

rows = []

for split_id in range(N_SPLITS):

    permutation = rng.permutation(N)

    A = permutation[:HALF]
    B = permutation[HALF:]

    assert len(np.intersect1d(A, B)) == 0

    raw = split_mean_angles(K_raw, A, B)
    unit = split_mean_angles(K_unit, A, B)

    for k in K_VALUES:

        delta = unit[k] - raw[k]

        rows.append({
            "split_id": split_id + 1,
            "k": k,
            "raw_mean_angle_deg": raw[k],
            "unit_mean_angle_deg": unit[k],
            "delta_unit_minus_raw_deg": delta
        })

    if (split_id + 1) % 100 == 0:
        print(f"Partitions: {split_id+1}/{N_SPLITS}")

# --------------------------------------------------
# 3. PAIRED CONDITIONAL RANDOMIZATION STATISTICS
# --------------------------------------------------

summary = []
p_values = []

for k in K_VALUES:

    selected = [
        r for r in rows if r["k"] == k
    ]

    delta = np.asarray([
        r["delta_unit_minus_raw_deg"]
        for r in selected
    ])

    wins = int(np.sum(delta < 0))
    losses = int(np.sum(delta > 0))
    ties = int(np.sum(delta == 0))

    mean = float(delta.mean())
    sd = float(delta.std(ddof=1))

    # Monte Carlo CI for expected partition effect.
    se = sd / np.sqrt(len(delta))

    ci_low = mean - 1.96 * se
    ci_high = mean + 1.96 * se

    # Empirical distribution of partition effects.
    q025, q975 = np.percentile(delta, [2.5, 97.5])

    p = exact_sign_p(wins, losses)
    p_values.append(p)

    summary.append({
        "k": k,
        "n_partitions": len(delta),
        "mean_delta_unit_minus_raw": mean,
        "sd_delta": sd,
        "monte_carlo_ci95_low": ci_low,
        "monte_carlo_ci95_high": ci_high,
        "partition_effect_q025": float(q025),
        "partition_effect_q975": float(q975),
        "unit_lower_angle": wins,
        "raw_lower_angle": losses,
        "ties": ties,
        "unit_win_probability": wins / len(delta),
        "exact_sign_test_p": p
    })

adjusted = holm_adjust(p_values)

for row, p_adj in zip(summary, adjusted):
    row["holm_adjusted_p"] = float(p_adj)

# --------------------------------------------------
# 4. SAVE NEW OUTPUTS
# --------------------------------------------------

OUT.mkdir(parents=True, exist_ok=False)

def save_csv(path, data):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(data[0].keys())
        )
        writer.writeheader()
        writer.writerows(data)


save_csv(
    OUT / "partition_level_results.csv",
    rows
)

save_csv(
    OUT / "partition_monte_carlo_summary.csv",
    summary
)

with open(OUT / "metadata.txt", "w") as f:
    f.write("RAW / UNIT PARTITION MONTE CARLO V2\n")
    f.write(f"N={N}\n")
    f.write(f"HALF={HALF}\n")
    f.write(f"N_SPLITS={N_SPLITS}\n")
    f.write(f"SEED={SEED}\n")
    f.write(f"K_VALUES={K_VALUES}\n")
    f.write(f"RAW_SHA256={sha256(RAW_PATH)}\n")
    f.write(f"UNIT_SHA256={sha256(UNIT_PATH)}\n")
    f.write(
        "Interpretation: conditional on the fixed 80 observations.\n"
    )
    f.write(
        "Not a population-level confidence interval.\n"
    )

# --------------------------------------------------
# 5. REPORT
# --------------------------------------------------

print("\n" + "=" * 78)
print("CONDITIONAL PARTITION MONTE CARLO RESULTS")
print("=" * 78)

for r in summary:
    print(
        f"k={r['k']:2d} | "
        f"Delta={r['mean_delta_unit_minus_raw']:+.6f} | "
        f"MC95CI=[{r['monte_carlo_ci95_low']:+.6f}, "
        f"{r['monte_carlo_ci95_high']:+.6f}] | "
        f"Unit wins={r['unit_lower_angle']}/{N_SPLITS} | "
        f"p={r['exact_sign_test_p']:.3e} | "
        f"Holm={r['holm_adjusted_p']:.3e}"
    )

print("\nOUTPUT VALIDATION")
print("Partition rows:", len(rows))
print("Expected rows:", N_SPLITS * len(K_VALUES))
print("All finite:", all(
    np.isfinite(r["delta_unit_minus_raw_deg"])
    for r in rows
))

print("\nOutput:", OUT)
print("Original Gram: READ ONLY")
print("Original eigensystem: READ ONLY")
print("No gradient recomputation")
print("No model training")
print("PARTITION MONTE CARLO V2 COMPLETE")
