import numpy as np
import pandas as pd
from pathlib import Path
from math import comb

BASE = Path(
    "experiments/clean_gradient_subspace_v2/"
    "split_half_rankwise_raw_unit"
)

OUT = Path(
    "experiments/clean_gradient_subspace_v2/"
    "raw_unit_principal_rank_statistics_v1"
)

INPUT = BASE / "split_half_rankwise_profiles.csv"

K_VALUES = [5, 10, 15, 20, 25, 30]
N_SPLITS = 20
N_BOOT = 20000
SEED = 20261209

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite: {OUT}")

df = pd.read_csv(INPUT)

required = {
    "split_id", "method", "k",
    "principal_rank", "angle_deg"
}
assert required.issubset(df.columns)

assert len(df) == 4200
assert np.isfinite(df["angle_deg"]).all()

# Pair Raw and Unit using exactly the same split,
# retained dimension and principal rank.
paired = df.pivot(
    index=["split_id", "k", "principal_rank"],
    columns="method",
    values="angle_deg"
)

assert set(paired.columns) == {"Raw", "Unit"}
assert not paired.isna().any().any()

paired["delta"] = paired["Unit"] - paired["Raw"]

rng = np.random.default_rng(SEED)


def exact_sign_test(delta):
    delta = np.asarray(delta)

    wins = int(np.sum(delta < 0))
    losses = int(np.sum(delta > 0))

    n = wins + losses

    if n == 0:
        return 1.0

    m = min(wins, losses)

    p = (
        2 * sum(comb(n, i) for i in range(m + 1))
        / (2 ** n)
    )

    return min(p, 1.0)


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)

    order = np.argsort(p_values)
    adjusted = np.empty(m)

    running = 0.0

    for j, idx in enumerate(order):
        running = max(
            running,
            (m - j) * p_values[idx]
        )
        adjusted[idx] = min(running, 1.0)

    return adjusted


records = []

print("=" * 78)
print("PRINCIPAL-RANK-WISE PAIRED ANALYSIS")
print("=" * 78)

for k in K_VALUES:

    for rank in range(1, k + 1):

        sub = paired.xs(
            (k, rank),
            level=("k", "principal_rank")
        )

        delta = sub["delta"].to_numpy()

        assert len(delta) == N_SPLITS

        boot_idx = rng.integers(
            0,
            N_SPLITS,
            size=(N_BOOT, N_SPLITS)
        )

        boot_means = delta[boot_idx].mean(axis=1)

        ci_low, ci_high = np.percentile(
            boot_means,
            [2.5, 97.5]
        )

        records.append({
            "k": k,
            "principal_rank": rank,
            "n_splits": N_SPLITS,
            "mean_delta": delta.mean(),
            "median_delta": np.median(delta),
            "std_delta": delta.std(ddof=1),
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "unit_wins": int(np.sum(delta < 0)),
            "raw_wins": int(np.sum(delta > 0)),
            "ties": int(np.sum(delta == 0)),
            "sign_test_p": exact_sign_test(delta)
        })

results = pd.DataFrame(records)

# Family-wise correction over all 105
# (k, principal_rank) comparisons.
results["holm_adjusted_p"] = holm_adjust(
    results["sign_test_p"].to_numpy()
)

OUT.mkdir(parents=True)

results.to_csv(
    OUT / "principal_rank_paired_statistics.csv",
    index=False
)

# Compact summary by retained dimension.
summary = (
    results.groupby("k")
    .agg(
        mean_improvement=("mean_delta", "mean"),
        median_improvement=("mean_delta", "median"),
        unit_wins=("unit_wins", "sum"),
        raw_wins=("raw_wins", "sum"),
        significant_ranks=(
            "holm_adjusted_p",
            lambda x: int(np.sum(x < 0.05))
        )
    )
    .reset_index()
)

summary.to_csv(
    OUT / "principal_rank_summary.csv",
    index=False
)

print("\nRANK-WISE SUMMARY")

for k in K_VALUES:
    sub = results[results["k"] == k]

    print(f"\n===== k={k} =====")

    print(
        sub[[
            "principal_rank",
            "mean_delta",
            "ci95_low",
            "ci95_high",
            "unit_wins",
            "raw_wins",
            "holm_adjusted_p"
        ]].to_string(index=False)
    )

print("\n" + "=" * 78)
print("FINAL VALIDATION")
print("=" * 78)

print("Rank-wise comparisons:", len(results))
print("Expected:", sum(K_VALUES))
print("All finite:", np.isfinite(
    results.select_dtypes("number")
).all().all())

print("Original profiles: READ ONLY")
print("No experiment rerun")
print("Saved:", OUT)
print("PRINCIPAL-RANK ANALYSIS COMPLETE")
