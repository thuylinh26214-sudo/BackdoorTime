import numpy as np
import pandas as pd

BASE = "experiments/clean_gradient_subspace_v2"
GRAM_PATH = f"{BASE}/clean_gradient_gram.npy"
REPORT_PATH = f"{BASE}/gradient_collection_report.csv"
OUT_PATH = f"{BASE}/leave_one_batch_out.csv"

K_VALUES = [2, 3, 4, 5, 10, 15]

G = np.asarray(np.load(GRAM_PATH), dtype=np.float64)
G = 0.5 * (G + G.T)

report = pd.read_csv(REPORT_PATH)

if G.shape != (80, 80):
    raise RuntimeError("Expected Gram matrix shape (80, 80).")

if not np.isfinite(G).all():
    raise RuntimeError("Non-finite Gram matrix.")

def eigensystem(A):
    w, V = np.linalg.eigh(0.5 * (A + A.T))
    order = np.argsort(w)[::-1]
    return w[order], V[:, order]

w_full, V_full = eigensystem(G)

records = []

print("===== LEAVE-ONE-BATCH-OUT =====")

for removed in range(80):
    keep = np.array([i for i in range(80) if i != removed])

    G_sub = G[np.ix_(keep, keep)]
    G_cross = G[:, keep]

    w_sub, V_sub = eigensystem(G_sub)

    for k in K_VALUES:
        wf = w_full[:k]
        ws = w_sub[:k]

        if wf[-1] <= 0 or ws[-1] <= w_sub[0] * 1e-10:
            raise RuntimeError(
                f"Unstable eigenvalue: removed={removed}, k={k}"
            )

        overlap = (
            V_full[:, :k].T @ G_cross @ V_sub[:, :k]
        ) / np.sqrt(wf[:, None] * ws[None, :])

        s = np.linalg.svd(overlap, compute_uv=False)
        s = np.clip(s, 0.0, 1.0)

        angles = np.degrees(np.arccos(s))

        records.append({
            "removed_batch": removed,
            "removed_gradient_norm": report.loc[
                report["batch_id"] == removed,
                "gradient_norm"
            ].iloc[0],
            "k": k,
            "mean_angle_deg": angles.mean(),
            "max_angle_deg": angles.max(),
            "min_cosine": s.min(),
            "mean_squared_cosine": np.mean(s ** 2),
        })

    if (removed + 1) % 10 == 0:
        print(f"Removed {removed + 1}/80 batches")

df = pd.DataFrame(records)
df.to_csv(OUT_PATH, index=False)

print("\n===== MOST INFLUENTIAL BATCHES AT k=5 =====")
sub = df[df["k"] == 5].sort_values(
    "mean_angle_deg", ascending=False
)

print(sub.head(10).to_string(index=False))

print("\n===== MOST INFLUENTIAL BATCHES AT k=15 =====")
sub = df[df["k"] == 15].sort_values(
    "mean_angle_deg", ascending=False
)

print(sub.head(10).to_string(index=False))

print("\n===== SUMMARY BY k =====")
summary = df.groupby("k").agg(
    mean_angle=("mean_angle_deg", "mean"),
    std_angle=("mean_angle_deg", "std"),
    p90_angle=("mean_angle_deg",
               lambda x: np.percentile(x, 90)),
    max_angle=("mean_angle_deg", "max"),
)

print(summary.to_string(float_format=lambda x: f"{x:.4f}"))

print("\nRecords:", len(df))
print("All finite:", np.isfinite(
    df.select_dtypes("number")
).all().all())
print("Saved:", OUT_PATH)
