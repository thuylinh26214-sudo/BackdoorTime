import os
import csv
import numpy as np

BASE = "experiments/clean_gradient_subspace_v2"

OUT = os.path.join(
    BASE, "statistical_convergence_v1"
)

N = 80
SIZES = [20, 40, 60, 80]
REPEATS = 30
SEED = 20261207

if os.path.exists(OUT):
    raise FileExistsError(
        "Refusing to overwrite: " + OUT
    )

K = np.load(
    os.path.join(BASE, "clean_gradient_gram.npy")
).astype(np.float64)

assert K.shape == (N, N)
assert np.isfinite(K).all()

K = (K + K.T) / 2

rng = np.random.default_rng(SEED)

def statistics(A):
    m = len(A)

    e = np.linalg.eigvalsh(A)[::-1]

    if np.any(e <= 0):
        raise RuntimeError(
            "Non-positive eigenvalue"
        )

    total = e.sum()
    p = e / total

    er = np.exp(-np.sum(p * np.log(p)))
    pr = total**2 / np.sum(e**2)
    sr = total / e[0]

    norms = np.sqrt(np.diag(A))

    return {
        "effective_rank": float(er),
        "normalized_effective_rank": float(er / m),
        "participation_ratio": float(pr),
        "normalized_participation_ratio": float(pr / m),
        "stable_rank": float(sr),
        "mean_gradient_norm": float(norms.mean()),
        "std_gradient_norm": float(norms.std()),
        "mean_gradient_energy": float(total / m),
    }

rows = []

for rep in range(REPEATS):

    permutation = rng.permutation(N)

    for size in SIZES:

        # Full dataset evaluated once.
        if size == N and rep != 0:
            continue

        idx = permutation[:size]

        A = K[np.ix_(idx, idx)]

        result = statistics(A)

        rows.append({
            "repeat": rep + 1,
            "num_observations": size,
            **result
        })

metrics = [
    key for key in rows[0]
    if key not in [
        "repeat", "num_observations"
    ]
]

summary = []

print("=" * 76)
print("CLEAN GRADIENT STATISTICAL CONVERGENCE")
print("=" * 76)

for size in SIZES:

    selected = [
        row for row in rows
        if row["num_observations"] == size
    ]

    print("\n" + "-" * 76)
    print("Observations:", size)
    print("Repetitions:", len(selected))
    print("-" * 76)

    for metric in metrics:

        values = np.asarray([
            row[metric] for row in selected
        ])

        mean = float(values.mean())

        std = (
            float(values.std(ddof=1))
            if len(values) > 1 else None
        )

        cv = (
            std / abs(mean)
            if std is not None and abs(mean) > 1e-15
            else None
        )

        summary.append({
            "num_observations": size,
            "num_repetitions": len(values),
            "metric": metric,
            "mean": mean,
            "std": std,
            "cv": cv,
            "min": float(values.min()),
            "max": float(values.max())
        })

        std_text = (
            f"{std:.8f}"
            if std is not None else "N/A"
        )

        cv_text = (
            f"{100*cv:.4f}%"
            if cv is not None else "N/A"
        )

        print(
            f"{metric:32s} | "
            f"Mean={mean:.8f} | "
            f"Std={std_text} | "
            f"CV={cv_text}"
        )

os.makedirs(OUT, exist_ok=False)

def save_csv(filename, data):

    path = os.path.join(OUT, filename)

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(data[0].keys())
        )

        writer.writeheader()
        writer.writerows(data)

    print("Saved:", path)

save_csv(
    "subset_statistics.csv", rows
)

save_csv(
    "convergence_summary.csv", summary
)

print("\n" + "=" * 76)
print("Total subset evaluations:", len(rows))
print("Original data: READ ONLY")
print("STATISTICAL CONVERGENCE COMPLETE")
print("=" * 76)
