import numpy as np
import pandas as pd

BASE = "experiments/clean_gradient_subspace_v2"
GRAM_PATH = f"{BASE}/clean_gradient_gram.npy"
OUT_PATH = f"{BASE}/full_vs_half_stability.csv"

N_SPLITS = 20
SEED = 2029
HALF = 40
K_VALUES = [5, 10, 15, 20, 25, 30]

K = np.asarray(np.load(GRAM_PATH), dtype=np.float64)
K = 0.5 * (K + K.T)

if K.shape != (80, 80) or not np.isfinite(K).all():
    raise RuntimeError("Invalid Gram matrix.")

def eigensystem(G):
    values, vectors = np.linalg.eigh(0.5 * (G + G.T))
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]

# Full 80-batch reference subspace
eig_full, vec_full = eigensystem(K)

rng = np.random.default_rng(SEED)
records = []

print("===== FULL VS HALF VALIDATION =====")

for split_id in range(N_SPLITS):
    permutation = rng.permutation(80)
    halves = [
        np.sort(permutation[:HALF]),
        np.sort(permutation[HALF:])
    ]

    for half_id, idx in enumerate(halves):
        K_hh = K[np.ix_(idx, idx)]
        K_fh = K[:, idx]

        eig_half, vec_half = eigensystem(K_hh)

        for k in K_VALUES:
            lf = eig_full[:k]
            lh = eig_half[:k]

            if lf[-1] <= 0 or lh[-1] <= eig_half[0] * 1e-10:
                raise RuntimeError(
                    f"Unstable eigenvalue: split={split_id}, "
                    f"half={half_id}, k={k}"
                )

            Vf = vec_full[:, :k]
            Vh = vec_half[:, :k]

            # U_full.T @ U_half
            overlap = (
                Vf.T @ K_fh @ Vh
            ) / np.sqrt(lf[:, None] * lh[None, :])

            s = np.linalg.svd(overlap, compute_uv=False)
            s = np.clip(s, 0.0, 1.0)
            angles = np.degrees(np.arccos(s))

            records.append({
                "split_id": split_id,
                "half_id": half_id,
                "k": k,
                "mean_angle_deg": angles.mean(),
                "median_angle_deg": np.median(angles),
                "p90_angle_deg": np.percentile(angles, 90),
                "max_angle_deg": angles.max(),
                "mean_cosine": s.mean(),
                "mean_squared_cosine": np.mean(s ** 2),
            })

    print(f"Split {split_id + 1:02d}/{N_SPLITS}: PASS")

df = pd.DataFrame(records)
df.to_csv(OUT_PATH, index=False)

print("\n===== SUMMARY: FULL VS HALF =====")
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

print("\nRecords:", len(df))
print("All finite:", np.isfinite(
    df.select_dtypes("number")
).all().all())
print("Saved:", OUT_PATH)
