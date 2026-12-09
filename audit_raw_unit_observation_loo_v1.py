import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("experiments/clean_gradient_subspace_v2")

INPUT = BASE / "raw_unit_observation_loo_v1"

OUT = BASE / "raw_unit_observation_loo_audit_v1"

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite: {OUT}")

SUMMARY = pd.read_csv(
    INPUT / "loo_observation_summary.csv"
)

INFLUENCE = pd.read_csv(
    INPUT / "loo_influential_observations.csv"
)

K_VALUES = [5, 10, 15, 20, 25, 30]
N = 80
N_PARTITIONS = 2000

print("=" * 78)
print("SIGNED OBSERVATION-LEVEL LOO ROBUSTNESS AUDIT V1")
print("=" * 78)

# =====================================================
# 1. STRUCTURAL VALIDATION
# =====================================================

assert len(SUMMARY) == N * len(K_VALUES)
assert len(INFLUENCE) == N * len(K_VALUES)

assert not SUMMARY.duplicated(
    ["observation_position", "k"]
).any()

assert not INFLUENCE.duplicated(
    ["observation_position", "k"]
).any()

assert set(SUMMARY["k"]) == set(K_VALUES)

assert np.isfinite(
    SUMMARY.select_dtypes(include="number")
).all().all()

assert np.isfinite(
    INFLUENCE.select_dtypes(include="number")
).all().all()

assert SUMMARY["observation_position"].nunique() == N

# Verify paired influence identity.
identity_error = np.max(np.abs(
    SUMMARY["loo_mean_delta"]
    - SUMMARY["baseline_mean_delta"]
    - SUMMARY["mean_influence_delta"]
))

assert identity_error < 1e-8

# Verify Monte Carlo counts.
count_error = np.max(np.abs(
    SUMMARY["unit_wins"]
    + SUMMARY["raw_wins"]
    + SUMMARY["ties"]
    - N_PARTITIONS
))

assert count_error == 0

rate_error = np.max(np.abs(
    SUMMARY["unit_win_rate"]
    - SUMMARY["unit_wins"] / N_PARTITIONS
))

assert rate_error < 1e-10

print("\nA. STRUCTURAL VALIDATION: PASS")
print("Observations:", N)
print("Ranks:", K_VALUES)
print("Rows:", len(SUMMARY))
print("Influence identity error:", identity_error)

# =====================================================
# 2. SIGNED INFLUENCE AND LOO ROBUSTNESS
# =====================================================

rank_rows = []

for k in K_VALUES:

    g = SUMMARY[SUMMARY["k"] == k].copy()

    assert len(g) == N

    baseline_values = g["baseline_mean_delta"].values

    assert np.ptp(baseline_values) < 1e-8

    delta = g["loo_mean_delta"]
    influence = g["mean_influence_delta"]

    ci_low = g["loo_mc_ci95_low"]
    ci_high = g["loo_mc_ci95_high"]

    assert np.all(ci_low <= ci_high)

    # LOO effect remains favorable to Unit.
    negative = int((delta < 0).sum())

    # Monte Carlo uncertainty interval entirely below zero.
    ci_negative = int((ci_high < 0).sum())

    ci_positive = int((ci_low > 0).sum())

    ci_cross = int(
        ((ci_low <= 0) & (ci_high >= 0)).sum()
    )

    # Signed influence.
    positive_influence = int((influence > 0).sum())
    negative_influence = int((influence < 0).sum())
    zero_influence = int((influence == 0).sum())

    # Partition-level directional stability.
    q25_positive = int(
        (g["influence_partition_q025"] > 0).sum()
    )

    q975_negative = int(
        (g["influence_partition_q975"] < 0).sum()
    )

    q_cross = N - q25_positive - q975_negative

    # Identify least favorable observation for Unit.
    worst = g.loc[delta.idxmax()]

    # Identify strongest favorable observation for Unit.
    best = g.loc[delta.idxmin()]

    # Largest positive and negative signed influences.
    support = g.loc[influence.idxmax()]
    suppress = g.loc[influence.idxmin()]

    row = {
        "k": k,
        "baseline_delta": float(baseline_values[0]),

        "loo_negative_count": negative,
        "loo_nonnegative_count": N - negative,

        "loo_ci_entirely_negative": ci_negative,
        "loo_ci_entirely_positive": ci_positive,
        "loo_ci_cross_zero": ci_cross,

        "minimum_loo_delta": float(delta.min()),
        "maximum_loo_delta": float(delta.max()),

        "least_favorable_sample":
            int(worst["original_sample_index"]),

        "least_favorable_loo_delta":
            float(worst["loo_mean_delta"]),

        "strongest_favorable_sample":
            int(best["original_sample_index"]),

        "strongest_favorable_loo_delta":
            float(best["loo_mean_delta"]),

        "minimum_unit_win_rate":
            float(g["unit_win_rate"].min()),

        "mean_unit_win_rate":
            float(g["unit_win_rate"].mean()),

        "positive_influence_count": positive_influence,
        "negative_influence_count": negative_influence,
        "zero_influence_count": zero_influence,

        "largest_positive_influence":
            float(support["mean_influence_delta"]),

        "largest_positive_influence_sample":
            int(support["original_sample_index"]),

        "largest_negative_influence":
            float(suppress["mean_influence_delta"]),

        "largest_negative_influence_sample":
            int(suppress["original_sample_index"]),

        "partition_influence_positive": q25_positive,
        "partition_influence_negative": q975_negative,
        "partition_influence_cross_zero": q_cross,

        "loo_direction_robust":
            bool(negative == N),

        "loo_mc_interval_robust":
            bool(ci_negative == N),
    }

    rank_rows.append(row)

    print(
        f"k={k:2d} | "
        f"LOO negative={negative}/{N} | "
        f"MC CI negative={ci_negative}/{N} | "
        f"Unit win rate min={g['unit_win_rate'].min():.4f}"
    )

RANK = pd.DataFrame(rank_rows)

# =====================================================
# 3. MERGE INFLUENCE RANKINGS
# =====================================================

DETAIL = SUMMARY.merge(
    INFLUENCE[
        [
            "observation_position",
            "k",
            "influence_rank",
            "maximum_absolute_influence",
        ]
    ],
    on=["observation_position", "k"],
    how="left",
    validate="one_to_one",
)

assert len(DETAIL) == len(SUMMARY)

# =====================================================
# 4. SAVE NEW AUDIT ARTIFACTS
# =====================================================

OUT.mkdir(parents=True, exist_ok=False)

RANK.to_csv(
    OUT / "rankwise_loo_robustness.csv",
    index=False
)

DETAIL.to_csv(
    OUT / "observation_signed_influence.csv",
    index=False
)

top_rows = []

for k in K_VALUES:

    g = DETAIL[DETAIL["k"] == k]

    for direction, selected in [
        ("supports_unit", g.nlargest(5, "mean_influence_delta")),
        ("suppresses_unit", g.nsmallest(5, "mean_influence_delta")),
    ]:

        for _, r in selected.iterrows():

            top_rows.append({
                "k": k,
                "direction": direction,
                "sample_index": int(r["original_sample_index"]),
                "mean_influence_delta":
                    float(r["mean_influence_delta"]),
                "loo_mean_delta":
                    float(r["loo_mean_delta"]),
                "influence_ci_low":
                    float(r["influence_mc_ci95_low"]),
                "influence_ci_high":
                    float(r["influence_mc_ci95_high"]),
                "unit_win_rate":
                    float(r["unit_win_rate"]),
            })

TOP = pd.DataFrame(top_rows)

TOP.to_csv(
    OUT / "top_signed_influential_observations.csv",
    index=False
)

# =====================================================
# 5. FINAL INTERPRETATION
# =====================================================

print("\n" + "=" * 78)
print("RANK-WISE ROBUSTNESS SUMMARY")
print("=" * 78)

print(RANK.to_string(index=False))

print("\n" + "=" * 78)
print("FINAL VALIDATION")
print("=" * 78)

print(
    "All ranks LOO direction robust:",
    bool(RANK["loo_direction_robust"].all())
)

print(
    "All ranks MC interval robust:",
    bool(RANK["loo_mc_interval_robust"].all())
)

print("\nOUTPUT:", OUT)
print("Original LOO artifacts: READ ONLY")
print("No eigendecomposition rerun")
print("No gradient recomputation")
print("No model training")

print("\nSIGNED LOO ROBUSTNESS AUDIT COMPLETE")
