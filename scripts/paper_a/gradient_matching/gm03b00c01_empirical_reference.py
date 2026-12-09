import os
import sys
import csv
import json
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from run import parser_args


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 2026
TRAIN_RATIO = 0.60

PERCENTILES = [
    0, 1, 5, 25, 50, 75, 90, 95, 99, 100
]

OUTPUT = Path(
    "experiments/"
    "paper_a_gm03b00c01_empirical_reference_v1"
)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def quantile_dict(values):
    q = np.percentile(
        np.asarray(values).ravel(),
        PERCENTILES
    )

    return {
        f"P{p:02d}": float(v)
        for p, v in zip(PERCENTILES, q)
    }


def make_distribution_rows(
    name,
    raw_values,
    mean,
    std,
    center=False
):
    result = []

    q = np.percentile(
        np.asarray(raw_values).ravel(),
        PERCENTILES
    )

    for p, value in zip(PERCENTILES, q):

        if center:
            normalized = (value - mean) / std
        else:
            normalized = value / std

        result.append({
            "statistic": name,
            "percentile": p,
            "raw_reference": float(value),
            "normalized_reference": float(normalized),
            "normalization_std": float(std)
        })

    return result


# ============================================================
# 2. LOAD CONFIGURATION AND DATA
# ============================================================

print("=" * 72)
print("PAPER A — GM-03B-00C-01")
print("EMPIRICAL PERTURBATION REFERENCE AUDIT")
print("=" * 72)

config = parser_args()

assert config.Dataset.dataset_name == "PEMS03"

data_path = Path(config.Dataset.data_filename)

if not data_path.is_file():
    raise FileNotFoundError(data_path)

with np.load(data_path) as archive:

    if "data" not in archive:
        raise KeyError("Dataset archive has no 'data' key")

    raw = archive["data"].copy()

if raw.ndim != 3 or raw.shape[-1] != 1:
    raise ValueError(
        f"Unexpected PEMS03 shape: {raw.shape}"
    )

train_end = int(TRAIN_RATIO * len(raw))

values = raw[
    :train_end, :, 0
].astype(np.float64)

if not np.isfinite(values).all():
    raise ValueError("Non-finite raw dataset values")

T, N = values.shape

# Match the normalization convention used by
# the existing PEMS03 experiments.
train_mean = float(np.mean(values))
train_std = float(np.std(values))

if not np.isfinite(train_std) or train_std <= 0:
    raise ValueError("Invalid training standard deviation")

print("\nDATA")
print("Dataset:", config.Dataset.dataset_name)
print("Raw shape:", raw.shape)
print("Training shape:", values.shape)
print("Training timestamps:", T)
print("Sensors:", N)
print("Mean:", train_mean)
print("Std:", train_std)

print("\nDATA HASH")
print(sha256_file(data_path))


# ============================================================
# 3. RAW VALUE DISTRIBUTION
# ============================================================

raw_value_quantiles = quantile_dict(values)


# ============================================================
# 4. TEMPORAL DIFFERENCE DISTRIBUTION
# ============================================================

differences = np.diff(values, axis=0)

absolute_differences = np.abs(differences)

absolute_difference_quantiles = quantile_dict(
    absolute_differences
)


# ============================================================
# 5. SENSOR-WISE TEMPORAL STATISTICS
# ============================================================

sensor_temporal_std = np.std(
    values,
    axis=0,
    ddof=0
)

sensor_diff_median = np.median(
    differences,
    axis=0
)

sensor_diff_mad = np.median(
    np.abs(
        differences - sensor_diff_median[None, :]
    ),
    axis=0
)

sensor_abs_diff_median = np.median(
    absolute_differences,
    axis=0
)

sensor_abs_diff_p90 = np.percentile(
    absolute_differences,
    90,
    axis=0
)

sensor_abs_diff_p95 = np.percentile(
    absolute_differences,
    95,
    axis=0
)

sensor_std_quantiles = quantile_dict(
    sensor_temporal_std
)

sensor_mad_quantiles = quantile_dict(
    sensor_diff_mad
)


# ============================================================
# 6. RAW-TO-NORMALIZED REFERENCE CONVERSION
# ============================================================

distribution_rows = []

distribution_rows += make_distribution_rows(
    "raw_values",
    values,
    train_mean,
    train_std,
    center=True
)

distribution_rows += make_distribution_rows(
    "absolute_temporal_differences",
    absolute_differences,
    train_mean,
    train_std
)

distribution_rows += make_distribution_rows(
    "sensor_temporal_std",
    sensor_temporal_std,
    train_mean,
    train_std
)

distribution_rows += make_distribution_rows(
    "sensor_temporal_difference_mad",
    sensor_diff_mad,
    train_mean,
    train_std
)


# ============================================================
# 7. SENSOR-WISE REFERENCE TABLE
# ============================================================

sensor_rows = []

for i in range(N):

    sensor_rows.append({

        "sensor_index": i,

        "temporal_std_raw":
            float(sensor_temporal_std[i]),

        "temporal_std_normalized":
            float(sensor_temporal_std[i] / train_std),

        "median_absolute_difference_raw":
            float(sensor_abs_diff_median[i]),

        "p90_absolute_difference_raw":
            float(sensor_abs_diff_p90[i]),

        "p95_absolute_difference_raw":
            float(sensor_abs_diff_p95[i]),

        "temporal_difference_mad_raw":
            float(sensor_diff_mad[i]),

        "temporal_difference_mad_normalized":
            float(sensor_diff_mad[i] / train_std)
    })


# ============================================================
# 8. SUMMARY
# ============================================================

summary = {

    "experiment": "GM03B00C01",

    "status": "PASS",

    "dataset": "PEMS03",

    "training_ratio": TRAIN_RATIO,

    "training_timestamps": int(T),

    "num_sensors": int(N),

    "raw_shape": list(raw.shape),

    "training_shape": list(values.shape),

    "normalization": {

        "mean": train_mean,

        "std": train_std,

        "raw_to_normalized_delta":
            "delta_norm = delta_raw / train_std",

        "normalized_budget":
            "budget_norm = budget_raw / train_std"
    },

    "raw_value_quantiles":
        raw_value_quantiles,

    "absolute_temporal_difference_quantiles":
        absolute_difference_quantiles,

    "sensor_temporal_std_quantiles":
        sensor_std_quantiles,

    "sensor_temporal_difference_mad_quantiles":
        sensor_mad_quantiles,

    "definitions": {

        "temporal_difference":
            "x[t,i] - x[t-1,i]",

        "absolute_temporal_difference":
            "abs(x[t,i] - x[t-1,i])",

        "sensor_temporal_std":
            "std over training timestamps for each sensor",

        "sensor_temporal_difference_mad":
            "median(abs(diff - median(diff))) per sensor",

        "mad_scaling":
            "Unscaled MAD; no Gaussian consistency factor"
    },

    "source_data_sha256":
        sha256_file(data_path),

    "budget_selected": False,

    "delta_budget_raw": None,

    "delta_budget_normalized": None,

    "optimizer_executed": False,

    "victim_training": False,

    "checkpoint_modified": False,

    "source_data_modified": False
}


# ============================================================
# 9. WRITE NEW OUTPUTS
# ============================================================

if OUTPUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite: {OUTPUT}"
    )

OUTPUT.mkdir(parents=True)

with open(
    OUTPUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False
    )

with open(
    OUTPUT / "distribution_reference.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "statistic",
            "percentile",
            "raw_reference",
            "normalized_reference",
            "normalization_std"
        ]
    )

    writer.writeheader()
    writer.writerows(distribution_rows)

with open(
    OUTPUT / "sensor_reference.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(sensor_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(sensor_rows)


# ============================================================
# 10. FINAL REPORT
# ============================================================

print("\n" + "=" * 72)
print("EMPIRICAL REFERENCE SUMMARY")
print("=" * 72)

for name, table in [
    ("RAW VALUES", raw_value_quantiles),
    ("ABSOLUTE TEMPORAL DIFFERENCES",
     absolute_difference_quantiles),
    ("SENSOR TEMPORAL STD",
     sensor_std_quantiles),
    ("SENSOR TEMPORAL DIFFERENCE MAD",
     sensor_mad_quantiles)
]:

    print("\n" + name)

    for percentile, value in table.items():
        print(f"{percentile}: {value:.8f}")

print("\nNORMALIZATION")
print("Mean:", train_mean)
print("Std:", train_std)

print("\nCALIBRATION STATUS")
print("Reference statistics: COMPLETE")
print("Normalized references: COMPLETE")
print("Sensor-wise audit: COMPLETE")
print("Delta budget selected: NO")
print("Optimizer executed: NO")
print("Victim training: NO")

print("\nOUTPUT:", OUTPUT.resolve())

print("\nGM-03B-00C-01: PASS")
