import numpy as np
import pandas as pd

BASE = "experiments/clean_gradient_subspace_v2"
K = np.asarray(
    np.load(f"{BASE}/clean_gradient_gram.npy"),
    dtype=np.float64
)
K = 0.5 * (K + K.T)

N_SPLITS = 20
HALF = 40
SEED = 2029
K_VALUES = [5, 10, 15, 20, 25, 30]

def eigensystem(G):
    w, V = np.linalg.eigh(0.5 * (G + G.T))
    order = np.argsort(w)[::-1]
    return w[order], V[:, order]

w_full, V_full = eigensystem(K)

rng = np.random.default_rng(SEED)
records = []

for split_id in range(N_SPLITS):
    perm = rng.permutation(80)

    for half_id, idx in enumerate([
        np.sort(perm[:HALF]),
        np.sort(perm[HALF:])
    ]):
        Kh = K[np.ix_(idx, idx)]
        Kfh = K[:, idx]

        wh, Vh = eigensystem(Kh)

        for k in K_VALUES:
            wf = w_full[:k]
            whk = wh[:k]

            overlap = (
                V_full[:, :k].T @ Kfh @ Vh[:, :k]
            ) / np.sqrt(wf[:, None] * whk[None, :])

            s = np.linalg.svd(overlap, compute_uv=False)
            angles = np.degrees(
                np.arccos(np.clip(s, 0.0, 1.0))
            )

            for rank, angle in enumerate(angles, start=1):
                records.append({
                    "split_id": split_id,
                    "half_id": half_id,
                    "k": k,
                    "principal_rank": rank,
                    "angle_deg": angle,
                })

df = pd.DataFrame(records)
out = f"{BASE}/principal_angle_rank_details.csv"
df.to_csv(out, index=False)

print("===== PRINCIPAL ANGLE BY RANK =====")
for k in K_VALUES:
    sub = df[df["k"] == k]
    stats = sub.groupby("principal_rank")["angle_deg"].agg(
        ["mean", "median", "std"]
    )

    print(f"\n--- k={k} ---")
    print(stats.to_string(float_format=lambda x: f"{x:.2f}"))

print("\nSaved:", out)
print("Records:", len(df))
print("All finite:", np.isfinite(df["angle_deg"]).all())
