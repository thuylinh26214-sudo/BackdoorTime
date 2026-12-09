import numpy as np
import pandas as pd

BASE = "experiments/clean_gradient_subspace_v2"
G = np.asarray(
    np.load(f"{BASE}/clean_gradient_gram.npy"),
    dtype=np.float64
)
G = 0.5 * (G + G.T)

K_VALUES = [5, 10, 15]
SPECIAL_BATCHES = [64, 68, 45]

def eigensystem(A):
    w, V = np.linalg.eigh(0.5 * (A + A.T))
    order = np.argsort(w)[::-1]
    return w[order], V[:, order]

w_full, V_full = eigensystem(G)
records = []

for removed in range(80):
    keep = np.array([i for i in range(80) if i != removed])

    G_sub = G[np.ix_(keep, keep)]
    G_cross = G[:, keep]
    w_sub, V_sub = eigensystem(G_sub)

    for k in K_VALUES:
        overlap = (
            V_full[:, :k].T @ G_cross @ V_sub[:, :k]
        ) / np.sqrt(
            w_full[:k, None] * w_sub[None, :k]
        )

        singular_values = np.linalg.svd(
            overlap, compute_uv=False
        )
        angles = np.degrees(
            np.arccos(np.clip(singular_values, 0, 1))
        )

        for rank, angle in enumerate(angles, start=1):
            records.append({
                "removed_batch": removed,
                "k": k,
                "principal_rank": rank,
                "angle_deg": angle,
            })

df = pd.DataFrame(records)
out = f"{BASE}/leave_one_batch_out_rank_details.csv"
df.to_csv(out, index=False)

print("===== SPECIAL BATCHES: RANK-WISE ANGLES =====")

for removed in SPECIAL_BATCHES:
    for k in K_VALUES:
        sub = df[
            (df.removed_batch == removed) &
            (df.k == k)
        ]

        print(f"\nRemoved batch {removed}, k={k}")
        print(sub[["principal_rank", "angle_deg"]].to_string(
            index=False,
            formatters={"angle_deg": lambda x: f"{x:.2f}"}
        ))

print("\n===== RANK-WISE SENSITIVITY OVER ALL 80 REMOVALS =====")

for k in K_VALUES:
    sub = df[df.k == k]
    stats = sub.groupby("principal_rank").angle_deg.agg(
        mean="mean",
        median="median",
        p90=lambda x: np.percentile(x, 90),
        maximum="max"
    )

    print(f"\n--- k={k} ---")
    print(stats.to_string(
        float_format=lambda x: f"{x:.2f}"
    ))

print("\nAll finite:", np.isfinite(df.angle_deg).all())
print("Records:", len(df))
print("Saved:", out)
