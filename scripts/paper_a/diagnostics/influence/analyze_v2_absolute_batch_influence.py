import csv
import os
import numpy as np
from collections import Counter

BASE = (
    "experiments/clean_gradient_subspace_v2/"
    "hybrid_stability_v1"
)

PATH = os.path.join(
    BASE,
    "leave_one_batch_out.csv"
)

with open(PATH, newline="") as f:
    rows = list(csv.DictReader(f))

print("=" * 75)
print("ABSOLUTE BATCH INFLUENCE ANALYSIS")
print("=" * 75)

required = {
    "method",
    "rank",
    "held_out_batch",
    "chordal_distance",
}

if not rows or not required.issubset(rows[0]):
    raise RuntimeError(
        f"Unexpected CSV columns: {list(rows[0]) if rows else []}"
    )

methods = ["uncentered", "hybrid"]
ranks = [5, 10, 20, 30]

# --------------------------------------------------
# 1. TOP ABSOLUTE INFLUENTIAL BATCHES
# --------------------------------------------------

top_batches = {
    method: Counter()
    for method in methods
}

for rank in ranks:
    print("\n" + "=" * 75)
    print("RANK:", rank)

    for method in methods:

        selected = [
            r for r in rows
            if r["method"] == method
            and int(r["rank"]) == rank
        ]

        selected.sort(
            key=lambda r: float(r["chordal_distance"]),
            reverse=True
        )

        if len(selected) != 80:
            raise RuntimeError(
                f"{method}, rank {rank}: "
                f"expected 80 rows, got {len(selected)}"
            )

        print("\n", method.upper())
        print("Top 10 most influential batches:")

        for r in selected[:10]:
            batch = int(r["held_out_batch"])
            distance = float(r["chordal_distance"])

            top_batches[method][batch] += 1

            print(
                f"Batch {batch:02d} | "
                f"Chordal={distance:.6f}"
            )

# --------------------------------------------------
# 2. RECURRING INFLUENTIAL BATCHES
# --------------------------------------------------

print("\n" + "=" * 75)
print("RECURRING INFLUENTIAL BATCHES")
print("=" * 75)

for method in methods:

    print("\n", method.upper())

    for batch, count in top_batches[method].most_common(20):
        print(
            f"Batch {batch:02d} | "
            f"Appeared in top 10: {count}/4 ranks"
        )

# --------------------------------------------------
# 3. COMMON INFLUENTIAL BATCHES
# --------------------------------------------------

u = set(top_batches["uncentered"])
h = set(top_batches["hybrid"])

print("\n" + "=" * 75)
print("CROSS-METHOD COMPARISON")
print("=" * 75)

print("Common influential batches:", sorted(u & h))
print("Uncentered-specific:", sorted(u - h))
print("Hybrid-specific:", sorted(h - u))

# --------------------------------------------------
# 4. SAVE REPORT — NEW FILE ONLY
# --------------------------------------------------

OUT = os.path.join(
    BASE,
    "absolute_batch_influence_v1"
)

os.makedirs(OUT, exist_ok=False)

output = os.path.join(
    OUT,
    "absolute_batch_influence_summary.csv"
)

with open(output, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "method",
        "rank",
        "held_out_batch",
        "chordal_distance",
        "max_angle",
    ])

    for r in rows:
        writer.writerow([
            r["method"],
            r["rank"],
            r["held_out_batch"],
            r["chordal_distance"],
            r.get("max_angle", ""),
        ])

print("\nReport saved:", output)
print("\nABSOLUTE BATCH INFLUENCE ANALYSIS COMPLETE")
