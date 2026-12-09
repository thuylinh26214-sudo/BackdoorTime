import os
import numpy as np
import pandas as pd

BASE = "experiments/clean_gradient_subspace_v2"

FILES = {
    ("Test1", "Raw"): (
        f"{BASE}/independent_validation/"
        "independent_projection_v2_summary.csv"
    ),
    ("Test1", "Unit"): (
        f"{BASE}/independent_validation_unit/"
        "independent_projection_v2_unit_summary.csv"
    ),
    ("Test2", "Raw"): (
        f"{BASE}/independent_validation_test2/raw/"
        "independent_projection_v2_summary.csv"
    ),
    ("Test2", "Unit"): (
        f"{BASE}/independent_validation_test2/unit/"
        "independent_projection_v2_unit_summary.csv"
    ),
}

BATCH_FILES = {
    ("Test1", "Raw"): (
        f"{BASE}/independent_validation/"
        "independent_projection_v2_batches.csv"
    ),
    ("Test1", "Unit"): (
        f"{BASE}/independent_validation_unit/"
        "independent_projection_v2_unit_batches.csv"
    ),
    ("Test2", "Raw"): (
        f"{BASE}/independent_validation_test2/raw/"
        "independent_projection_v2_batches.csv"
    ),
    ("Test2", "Unit"): (
        f"{BASE}/independent_validation_test2/unit/"
        "independent_projection_v2_unit_batches.csv"
    ),
}

OUT = f"{BASE}/raw_unit_independent_comparison"
os.makedirs(OUT, exist_ok=True)

print("=" * 90)
print("INDEPENDENT VALIDATION: RAW vs UNIT")
print("=" * 90)

# --------------------------------------------------
# 1. LOAD SUMMARY FILES
# --------------------------------------------------
frames = []

for (test, method), path in FILES.items():
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    df["test"] = test
    df["method"] = method
    frames.append(df)

summary = pd.concat(frames, ignore_index=True)

assert len(summary) == 32
assert summary.groupby(["test", "method"]).size().eq(8).all()

# --------------------------------------------------
# 2. CHECK MATCHED BATCHES
# --------------------------------------------------
batch_frames = {}

for key, path in BATCH_FILES.items():
    df = pd.read_csv(path)
    df["test"] = key[0]
    df["method"] = key[1]
    batch_frames[key] = df

for test in ["Test1", "Test2"]:
    raw = batch_frames[(test, "Raw")]
    unit = batch_frames[(test, "Unit")]

    keys = ["batch_id", "beta", "k"]

    raw_ids = raw[keys + ["test_indices"]].sort_values(keys).reset_index(drop=True)
    unit_ids = unit[keys + ["test_indices"]].sort_values(keys).reset_index(drop=True)

    if not raw_ids.equals(unit_ids):
        raise RuntimeError(
            f"{test}: Raw and Unit do not use identical batch indices!"
        )

    print(f"{test}: paired batch/index verification PASS")

# --------------------------------------------------
# 3. SUMMARY COMPARISON
# --------------------------------------------------
records = []

for test in ["Test1", "Test2"]:
    for beta in [0.010, 0.025]:
        for k in [15, 30, 50, 70]:

            subset = summary[
                (summary["test"] == test) &
                (np.isclose(summary["beta"], beta)) &
                (summary["k"] == k)
            ]

            raw = subset[subset["method"] == "Raw"]
            unit = subset[subset["method"] == "Unit"]

            if len(raw) != 1 or len(unit) != 1:
                raise RuntimeError(
                    f"Missing/duplicate summary: {test}, {beta}, {k}"
                )

            r = raw.iloc[0]
            u = unit.iloc[0]

            records.append({
                "test": test,
                "beta": beta,
                "k": k,

                "raw_clean_orth": r["clean_orthogonal_mean"],
                "unit_clean_orth": u["clean_orthogonal_mean"],
                "delta_clean_raw_minus_unit": (
                    r["clean_orthogonal_mean"] -
                    u["clean_orthogonal_mean"]
                ),

                "raw_target_orth": r["target_orthogonal_mean"],
                "unit_target_orth": u["target_orthogonal_mean"],
                "delta_target_raw_minus_unit": (
                    r["target_orthogonal_mean"] -
                    u["target_orthogonal_mean"]
                ),

                "raw_cosine": r["gradient_cosine_mean"],
                "unit_cosine": u["gradient_cosine_mean"],

                "raw_target_orth_std": r["target_orthogonal_std"],
                "unit_target_orth_std": u["target_orthogonal_std"],
            })

comparison = pd.DataFrame(records)

# --------------------------------------------------
# 4. PAIRED BATCH-LEVEL COMPARISON
# --------------------------------------------------
batch_records = []

for test in ["Test1", "Test2"]:
    raw = batch_frames[(test, "Raw")]
    unit = batch_frames[(test, "Unit")]

    merged = raw.merge(
        unit,
        on=["batch_id", "beta", "k", "test_indices"],
        suffixes=("_raw", "_unit"),
        validate="one_to_one"
    )

    assert len(merged) == 160

    for _, row in merged.iterrows():
        batch_records.append({
            "test": test,
            "batch_id": row["batch_id"],
            "beta": row["beta"],
            "k": row["k"],
            "clean_orth_delta": (
                row["clean_orthogonal_fraction_raw"] -
                row["clean_orthogonal_fraction_unit"]
            ),
            "target_orth_delta": (
                row["target_orthogonal_fraction_raw"] -
                row["target_orthogonal_fraction_unit"]
            ),
        })

batch_comparison = pd.DataFrame(batch_records)

batch_summary = (
    batch_comparison
    .groupby(["test", "beta", "k"])
    .agg(
        clean_delta_mean=("clean_orth_delta", "mean"),
        clean_delta_median=("clean_orth_delta", "median"),
        clean_unit_wins=("clean_orth_delta", lambda x: int((x > 0).sum())),
        target_delta_mean=("target_orth_delta", "mean"),
        target_delta_median=("target_orth_delta", "median"),
        target_unit_wins=("target_orth_delta", lambda x: int((x > 0).sum())),
        n_batches=("clean_orth_delta", "size"),
    )
    .reset_index()
)

# --------------------------------------------------
# 5. SAVE
# --------------------------------------------------
comparison.to_csv(
    f"{OUT}/summary_raw_vs_unit.csv",
    index=False
)

batch_comparison.to_csv(
    f"{OUT}/paired_batch_differences.csv",
    index=False
)

batch_summary.to_csv(
    f"{OUT}/paired_batch_summary.csv",
    index=False
)

print("\n===== SUMMARY: CLEAN ORTHOGONAL FRACTION =====")
print(
    comparison[
        [
            "test", "beta", "k",
            "raw_clean_orth", "unit_clean_orth",
            "delta_clean_raw_minus_unit"
        ]
    ].to_string(index=False, float_format=lambda x: f"{x:.6f}")
)

print("\n===== SUMMARY: TARGET ORTHOGONAL FRACTION =====")
print(
    comparison[
        [
            "test", "beta", "k",
            "raw_target_orth", "unit_target_orth",
            "delta_target_raw_minus_unit"
        ]
    ].to_string(index=False, float_format=lambda x: f"{x:.6f}")
)

print("\n===== PAIRED BATCH SUMMARY =====")
print(
    batch_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n===== OUTPUT FILES =====")
print(f"{OUT}/summary_raw_vs_unit.csv")
print(f"{OUT}/paired_batch_differences.csv")
print(f"{OUT}/paired_batch_summary.csv")

print("\nPASS")
