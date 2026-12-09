import numpy as np

BASE = "experiments/clean_gradient_subspace_v2"

N = 80
M = 20
P = 13906278
CHUNK = 131072
RANK = 30

G = np.memmap(
    f"{BASE}/clean_gradients_float32.dat",
    dtype=np.float32,
    mode="r",
    shape=(N, P)
)

T = np.memmap(
    f"{BASE}/independent_gradient_collection_v1/"
    "independent_gradients_float32.dat",
    dtype=np.float32,
    mode="r",
    shape=(M, P)
)

# --------------------------------------------------
# 1. Reconstruct Gram and cross-Gram
# --------------------------------------------------

K = np.zeros((N, N), dtype=np.float64)
Q = np.zeros((N, M), dtype=np.float64)
raw_energy = np.zeros(M, dtype=np.float64)

for start in range(0, P, CHUNK):
    end = min(start + CHUNK, P)

    gb = np.asarray(G[:, start:end], dtype=np.float64)
    tb = np.asarray(T[:, start:end], dtype=np.float64)

    K += gb @ gb.T
    Q += gb @ tb.T
    raw_energy += np.sum(tb**2, axis=1)

K = 0.5 * (K + K.T)

row_mean = K.mean(axis=1)
column_mean = Q.mean(axis=0)
grand_mean = float(K.mean())

Kc = (
    K
    - row_mean[:, None]
    - row_mean[None, :]
    + grand_mean
)

Kc = 0.5 * (Kc + Kc.T)

# --------------------------------------------------
# 2. Construct both bases
# --------------------------------------------------

def make_basis(K):
    values, vectors = np.linalg.eigh(K)

    order = np.argsort(values)[::-1]

    values = np.maximum(values[order], 0)
    vectors = vectors[:, order]

    assert np.all(values[:RANK] > 0)

    return vectors[:, :RANK] / np.sqrt(
        values[:RANK]
    )[None, :]

W_raw = make_basis(K)
W_centered = make_basis(Kc)

# --------------------------------------------------
# 3. Gram-space coefficients
# --------------------------------------------------

gram_coeff = {
    "A_raw_uncentered":
        W_raw.T @ Q,

    "A_raw_centered":
        W_centered.T @ (
            Q - column_mean[None, :]
        ),

    "B_centered_uncentered":
        W_raw.T @ (
            Q - row_mean[:, None]
        ),

    "B_centered_centered":
        W_centered.T @ (
            Q
            - row_mean[:, None]
            - column_mean[None, :]
            + grand_mean
        ),
}

# --------------------------------------------------
# 4. Direct parameter-space verification
# --------------------------------------------------

direct = {
    key: np.zeros((RANK, M), dtype=np.float64)
    for key in gram_coeff
}

raw_basis_gram = np.zeros((RANK, RANK))
centered_basis_gram = np.zeros((RANK, RANK))

direct_raw_energy = np.zeros(M)
direct_centered_energy = np.zeros(M)

for start in range(0, P, CHUNK):
    end = min(start + CHUNK, P)

    gb = np.asarray(G[:, start:end], dtype=np.float64)
    tb = np.asarray(T[:, start:end], dtype=np.float64)

    mu = gb.mean(axis=0)

    gc = gb - mu[None, :]
    tc = tb - mu[None, :]

    # Explicit feature-space bases.
    U_raw = gb.T @ W_raw
    U_centered = gc.T @ W_centered

    # Independent direct projections.
    direct["A_raw_uncentered"] += U_raw.T @ tb.T

    direct["A_raw_centered"] += U_centered.T @ tb.T

    direct["B_centered_uncentered"] += U_raw.T @ tc.T

    direct["B_centered_centered"] += U_centered.T @ tc.T

    raw_basis_gram += U_raw.T @ U_raw
    centered_basis_gram += U_centered.T @ U_centered

    direct_raw_energy += np.sum(tb**2, axis=1)
    direct_centered_energy += np.sum(tc**2, axis=1)

# --------------------------------------------------
# 5. Compare independent calculations
# --------------------------------------------------

print("=" * 76)
print("INDEPENDENT DIRECT PROJECTION AUDIT")
print("=" * 76)

all_pass = True

for key in gram_coeff:

    error = np.max(
        np.abs(direct[key] - gram_coeff[key])
    )

    scale = max(
        np.max(np.abs(direct[key])),
        1.0
    )

    relative_error = error / scale

    passed = np.allclose(
        direct[key],
        gram_coeff[key],
        rtol=1e-7,
        atol=1e-7
    )

    all_pass &= passed

    print(f"\n{key}")
    print("Maximum absolute error:", error)
    print("Relative error:", relative_error)
    print("PASS:", passed)

identity = np.eye(RANK)

raw_orth_error = np.max(
    np.abs(raw_basis_gram - identity)
)

centered_orth_error = np.max(
    np.abs(centered_basis_gram - identity)
)

print("\n===== BASIS ORTHONORMALITY =====")
print("Raw:", raw_orth_error)
print("Centered:", centered_orth_error)

raw_energy_error = np.max(
    np.abs(direct_raw_energy - raw_energy)
)

centered_energy_formula = (
    raw_energy
    - 2 * column_mean
    + grand_mean
)

centered_energy_error = np.max(
    np.abs(
        direct_centered_energy
        - centered_energy_formula
    )
)

print("\n===== ENERGY VERIFICATION =====")
print("Raw energy error:", raw_energy_error)
print("Centered energy error:", centered_energy_error)

assert raw_orth_error < 1e-6
assert centered_orth_error < 1e-6

assert raw_energy_error < 1e-7
assert centered_energy_error < 1e-7

assert all_pass

print("\n" + "=" * 76)
print("INDEPENDENT NUMERICAL VERIFICATION: PASS")
print("=" * 76)
