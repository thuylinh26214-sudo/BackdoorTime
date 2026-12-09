import numpy as np
import pandas as pd
import math
from pathlib import Path

BASE = Path(
    "experiments/clean_gradient_subspace_v2/"
    "raw_unit_partition_mc_v2"
)

df = pd.read_csv(
    BASE / "partition_level_results.csv"
)

def log10_sign_p(wins, losses):
    n = wins + losses
    if n == 0:
        return 0.0

    m = min(wins, losses)

    logs = [
        math.lgamma(n + 1)
        - math.lgamma(j + 1)
        - math.lgamma(n - j + 1)
        for j in range(m + 1)
    ]

    mx = max(logs)

    log_sum = mx + math.log(
        sum(math.exp(x - mx) for x in logs)
    )

    log_p = (
        math.log(2)
        + log_sum
        - n * math.log(2)
    )

    return min(0.0, log_p / math.log(10))


results = []

for k, group in df.groupby("k"):
    d = group["delta_unit_minus_raw_deg"].to_numpy()

    wins = int(np.sum(d < 0))
    losses = int(np.sum(d > 0))
    ties = int(np.sum(d == 0))

    mean = d.mean()
    sd = d.std(ddof=1)
    se = sd / np.sqrt(len(d))

    results.append({
        "k": k,
        "mean_delta": mean,
        "sd": sd,
        "mc_ci_low": mean - 1.96 * se,
        "mc_ci_high": mean + 1.96 * se,
        "partition_q025": np.percentile(d, 2.5),
        "partition_median": np.median(d),
        "partition_q975": np.percentile(d, 97.5),
        "unit_wins": wins,
        "raw_wins": losses,
        "ties": ties,
        "win_rate": wins / len(d),
        "log10_p": log10_sign_p(wins, losses)
    })

# Holm correction in log10 space
order = np.argsort([
    r["log10_p"] for r in results
])

adjusted = np.zeros(len(results))
running = -np.inf
m = len(results)

for i, idx in enumerate(order):
    candidate = min(
        0.0,
        results[idx]["log10_p"]
        + math.log10(m - i)
    )
    running = max(running, candidate)
    adjusted[idx] = running

for i, r in enumerate(results):
    r["holm_log10_p"] = adjusted[i]

out = pd.DataFrame(results)

print("=" * 100)
print("PARTITION MONTE CARLO STATISTICAL AUDIT")
print("=" * 100)

print(out.to_string(
    index=False,
    float_format=lambda x: f"{x:.8f}"
))

assert len(df) == 12000
assert np.isfinite(
    df["delta_unit_minus_raw_deg"]
).all()

assert np.all(
    out["mc_ci_high"] < 0
)

print("\nALL SIX MC INTERVALS BELOW ZERO: PASS")
print("Original Monte Carlo results: READ ONLY")
print("No eigen decomposition rerun")
print("AUDIT COMPLETE")
