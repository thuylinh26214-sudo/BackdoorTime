import os
import numpy as np

BASE = "experiments/clean_gradient_subspace_v2"
OUT = os.path.join(BASE, "counterfactual_sample_sensitivity")

K0 = np.load(os.path.join(BASE, "clean_gradient_gram.npy"))
E0 = np.load(os.path.join(BASE, "clean_gradient_eigensystem.npz"))

lam0 = E0["eigenvalues"].astype(np.float64)
V0 = E0["eigenvectors"].astype(np.float64)

for batch_id in [45, 64, 68]:

    print("\n" + "=" * 65)
    print("VERIFY BATCH", batch_id)
    print("=" * 65)

    K1 = np.load(
        os.path.join(
            OUT,
            f"batch_{batch_id}_counterfactual_gram.npy"
        )
    )

    E1 = np.load(
        os.path.join(
            OUT,
            f"batch_{batch_id}_counterfactual_eigensystem.npz"
        )
    )

    lam1 = E1["eigenvalues"].astype(np.float64)
    V1 = E1["eigenvectors"].astype(np.float64)

    r = batch_id

    # Cross Gram: original G @ counterfactual G.T.
    C = K0.copy()
    C[:, r] = K1[:, r]

    for k in [5, 10, 15, 20]:

        middle = (
            V0[:, :k].T
            @ C
            @ V1[:, :k]
        )

        cross = (
            middle
            / np.sqrt(lam0[:k])[:, None]
            / np.sqrt(lam1[:k])[None, :]
        )

        s = np.linalg.svd(
            cross,
            compute_uv=False
        )

        angles = np.degrees(
            np.arccos(np.clip(s, 0.0, 1.0))
        )

        print(
            f"k={k:2d} | "
            f"mean={angles.mean():.8f} | "
            f"max={angles.max():.8f} | "
            f"last angle={angles[-1]:.8f}"
        )

    # Check interlacing for nested subspaces.
    def get_angles(k):
        middle = (
            V0[:, :k].T
            @ C
            @ V1[:, :k]
        )

        cross = (
            middle
            / np.sqrt(lam0[:k])[:, None]
            / np.sqrt(lam1[:k])[None, :]
        )

        s = np.linalg.svd(cross, compute_uv=False)

        return np.degrees(
            np.arccos(np.clip(s, 0.0, 1.0))
        )

    a15 = get_angles(15)
    a20 = get_angles(20)

    print("\nInterlacing check:")
    print("theta_15(k=15):", a15[-1])
    print("theta_16(k=20):", a20[15])
    print("Expected: theta_15(k=15) <= theta_16(k=20)")
    print("PASS:", a15[-1] <= a20[15] + 1e-5)
