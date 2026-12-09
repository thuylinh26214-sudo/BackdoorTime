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
    "raw_unit_paired_statistics_v1"
)

INPUT = BASE / "split_half_aggregate.csv"

K_VALUES = [5, 10, 15, 20, 25, 30]
N_SPLITS = 20
BOOTSTRAP = 20000
SEED = 20261208

if OUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite: {OUT}"
    )

df = pd.read_csv(INPUT)

required = {
    "split_id",
    "method",
    "k",
    "mean_angle_deg"
}

assert required.issubset(df.columns)
assert np.isfinite(
    df["mean_angle_deg"].to_numpy()
).all()

pivot = df.pivot(
    index="split_id",
    columns=["method", "k"],
    values="mean_angle_deg"
)

assert len(pivot) == N_SPLITS
assert not pivot.isna().any().any()

rng = np.random.default_rng(SEED)


def exact_sign_test(unit_wins, raw_wins):
    """
    Exact two-sided sign test.
    Unit win means Unit angle < Raw angle.
    """

    n = unit_wins + raw_wins
    m = min(unit_wins, raw_wins)

    p = (
        2.0 * sum(comb(n, i) for i in range(m + 1))
        / (2 ** n)
    )

    return min(p, 1.0)


def holm_adjust(p_values):
    p_values = np.asarray(p_values)
    m = len(p_values)

    order = np.argsort(p_values)
    adjusted = np.empty(m)

    running = 0.0

    for j, idx in enumerate(order):
        value = (m - j) * p_values[idx]
        running = max(running, value)
        adjusted[idx] = min(running, 1.0)

    return adjusted


rows = []

print("=" * 78)
print("RAW / UNIT PAIRED RANK-WISE STATISTICS")
print("=" * 78)

for k in K_VALUES:

    raw = pivot[("Raw", k)].to_numpy()
    unit = pivot[("Unit", k)].to_numpy()

    delta = unit - raw

    assert len(delta) == N_SPLITS

    # Paired bootstrap over split IDs.
    bootstrap_indices = rng.integers(
        0,
        N_SPLITS,
        size=(BOOTSTRAP, N_SPLITS)
    )

    bootstrap_means = delta[
        bootstrap_indices
    ].mean(axis=1)

    ci_low, ci_high = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    unit_wins = int(np.sum(delta < 0))
    raw_wins = int(np.sum(delta > 0))
    ties = int(np.sum(delta == 0))

    p_sign = exact_sign_test(
        unit_wins,
        raw_wins
    )

    rows.append({
        "k": k,
        "n_splits": N_SPLITS,
        "mean_delta_unit_minus_raw": delta.mean(),
        "median_delta": np.median(delta),
        "std_delta": delta.std(ddof=1),
        "bootstrap_ci95_low": ci_low,
        "bootstrap_ci95_high": ci_high,
        "min_delta": delta.min(),
        "max_delta": delta.max(),
        "unit_lower_angle": unit_wins,
        "raw_lower_angle": raw_wins,
        "ties": ties,
        "exact_sign_test_p": p_sign
    })

    print(
        f"k={k:2d} | "
        f"mean_delta={delta.mean():+.6f} | "
        f"CI95=[{ci_low:+.6f}, {ci_high:+.6f}] | "
        f"Unit wins={unit_wins:02d}/20 | "
        f"p={p_sign:.6f}"
    )

# Correct for six rank-wise tests.
p_values = [
    row["exact_sign_test_p"]
    for row in rows
]

adjusted = holm_adjust(p_values)

for row, p_adj in zip(rows, adjusted):
    row["holm_adjusted_p"] = float(p_adj)

results = pd.DataFrame(rows)

OUT.mkdir(parents=True)

results.to_csv(
    OUT / "paired_rank_statistics.csv",
    index=False
)

# Descriptive split-level composite.
# This is not treated as 120 independent observations.
split_delta = np.column_stack([
    pivot[("Unit", k)].to_numpy()
    - pivot[("Raw", k)].to_numpy()
    for k in K_VALUES
]).mean(axis=1)

boot_indices = rng.integers(
    0,
    N_SPLITS,
    size=(BOOTSTRAP, N_SPLITS)
)

boot_overall = split_delta[
    boot_indices
].mean(axis=1)

overall_ci = np.percentile(
    boot_overall,
    [2.5, 97.5]
)

print("\n" + "=" * 78)
print("HOLM-ADJUSTED RANK-WISE RESULTS")
print("=" * 78)

print(
    results[[
        "k",
        "mean_delta_unit_minus_raw",
        "bootstrap_ci95_low",
        "bootstrap_ci95_high",
        "unit_lower_angle",
        "raw_lower_angle",
        "exact_sign_test_p",
        "holm_adjusted_p"
    ]].to_string(index=False)
)

print("\nSPLIT-LEVEL DESCRIPTIVE COMPOSITE")
print("Mean:", split_delta.mean())
print("Std:", split_delta.std(ddof=1))
print("95% bootstrap CI:", overall_ci)
print("Splits with Unit lower average angle:",
      int(np.sum(split_delta < 0)))

print("\nSaved:", OUT)
print("Original experiment outputs: READ ONLY")
print("No experiment rerun")
print("PAIRED STATISTICS COMPLETE")
