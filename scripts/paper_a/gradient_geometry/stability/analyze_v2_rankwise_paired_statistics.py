import os
import numpy as np
import pandas as pd
from scipy.stats import binomtest

BASE = "experiments/clean_gradient_subspace_v2"
INPUT = (
    f"{BASE}/split_half_rankwise_raw_unit/"
    "split_half_rankwise_profiles.csv"
)

OUT_DIR = f"{BASE}/rankwise_paired_statistics"
os.makedirs(OUT_DIR, exist_ok=True)

N_BOOT = 50000
SEED = 20261206
K = 15

rng = np.random.default_rng(SEED)

print("=" * 85)
print("RANK-WISE PAIRED STATISTICAL ANALYSIS")
print("=" * 85)

# --------------------------------------------------
# 1. LOAD AND VALIDATE
# --------------------------------------------------
df = pd.read_csv(INPUT)

part = df[df["k"] == K].copy()

raw = (
    part[part["method"] == "Raw"]
    .pivot(
        index="split_id",
        columns="principal_rank",
        values="angle_deg"
    )
    .sort_index()
)

unit = (
    part[part["method"] == "Unit"]
    .pivot(
        index="split_id",
        columns="principal_rank",
        values="angle_deg"
    )
    .sort_index()
)

assert raw.shape == (20, 15)
assert unit.shape == (20, 15)
assert np.array_equal(raw.index, unit.index)
assert np.array_equal(raw.columns, unit.columns)

# Positive delta means Unit has smaller angle.
delta = raw - unit

assert np.isfinite(delta.to_numpy()).all()

# --------------------------------------------------
# 2. PAIRED BOOTSTRAP AND EXACT SIGN TEST
# --------------------------------------------------
rows = []

for rank in delta.columns:

    values = delta[rank].to_numpy()
    n = len(values)

    observed_mean = values.mean()
    observed_median = np.median(values)

    # Paired bootstrap: resample split-level paired differences.
    bootstrap_means = np.empty(N_BOOT)

    for b in range(N_BOOT):
        sampled = rng.choice(values, size=n, replace=True)
        bootstrap_means[b] = sampled.mean()

    ci_low, ci_high = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    wins = int(np.sum(values > 0))
    losses = int(np.sum(values < 0))
    ties = int(np.sum(values == 0))

    # Exclude ties from the exact sign test.
    non_ties = wins + losses

    if non_ties > 0:
        p_value = binomtest(
            wins,
            n=non_ties,
            p=0.5,
            alternative="two-sided"
        ).pvalue
    else:
        p_value = 1.0

    rows.append({
        "rank": int(rank),
        "n_splits": n,
        "mean_improvement_deg": observed_mean,
        "median_improvement_deg": observed_median,
        "bootstrap_ci95_low": ci_low,
        "bootstrap_ci95_high": ci_high,
        "unit_wins": wins,
        "raw_wins": losses,
        "ties": ties,
        "sign_test_p": p_value,
    })

result = pd.DataFrame(rows)

# --------------------------------------------------
# 3. HOLM MULTIPLE-TEST CORRECTION
# --------------------------------------------------
p = result["sign_test_p"].to_numpy()
m = len(p)

order = np.argsort(p)
adjusted_sorted = np.empty(m)

running_max = 0.0

for i, idx in enumerate(order):
    adjusted = (m - i) * p[idx]
    running_max = max(running_max, adjusted)
    adjusted_sorted[i] = min(running_max, 1.0)

p_holm = np.empty(m)

for i, idx in enumerate(order):
    p_holm[idx] = adjusted_sorted[i]

result["sign_test_p_holm"] = p_holm
result["bootstrap_ci_excludes_zero"] = (
    (result["bootstrap_ci95_low"] > 0) |
    (result["bootstrap_ci95_high"] < 0)
)
result["holm_significant_005"] = (
    result["sign_test_p_holm"] < 0.05
)

# --------------------------------------------------
# 4. SAVE
# --------------------------------------------------
output_path = f"{OUT_DIR}/rankwise_paired_statistics.csv"
result.to_csv(output_path, index=False)

print("\n===== RESULTS =====")
print(
    result.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n===== SUMMARY =====")
print(
    "Ranks with positive mean improvement:",
    int((result["mean_improvement_deg"] > 0).sum()),
    "/15"
)
print(
    "Ranks whose bootstrap CI is entirely positive:",
    int((result["bootstrap_ci95_low"] > 0).sum()),
    "/15"
)
print(
    "Ranks significant by Holm-adjusted sign test:",
    int(result["holm_significant_005"].sum()),
    "/15"
)

print("\nSaved:", output_path)
print("PASS")
