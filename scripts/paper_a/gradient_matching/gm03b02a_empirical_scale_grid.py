import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "experiments/paper_a_gm03b00c01_empirical_reference_v1"
OUTPUT = ROOT / "experiments/paper_a_gm03b02a_empirical_scale_grid_v1"

def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing overwrite: {OUTPUT}")

    with open(INPUT / "summary.json") as f:
        summary = json.load(f)

    dist = pd.read_csv(INPUT / "distribution_reference.csv")
    sensor = pd.read_csv(INPUT / "sensor_reference.csv")

    assert summary["status"] == "PASS"
    assert summary["dataset"] == "PEMS03"
    assert summary["num_sensors"] == 358
    assert len(sensor) == 358
    assert sensor["sensor_index"].nunique() == 358

    mean = summary["normalization"]["mean"]
    std = summary["normalization"]["std"]

    assert np.isfinite(std) and std > 0

    mad = sensor["temporal_difference_mad_raw"].to_numpy()
    median_diff = sensor["median_absolute_difference_raw"].to_numpy()
    p90_diff = sensor["p90_absolute_difference_raw"].to_numpy()
    p95_diff = sensor["p95_absolute_difference_raw"].to_numpy()
    temporal_std = sensor["temporal_std_raw"].to_numpy()

    assert np.isfinite(sensor.select_dtypes(include=[np.number])).all().all()
    assert np.all(mad > 0)
    assert np.all(temporal_std > 0)

    # Verify sensor-wise normalization.
    np.testing.assert_allclose(
        sensor["temporal_difference_mad_normalized"],
        mad / std,
        rtol=1e-6,
        atol=1e-8
    )

    # Verify empirical quantiles against all 358 sensors.
    mad_rows = dist[
        dist["statistic"] == "sensor_temporal_difference_mad"
    ].sort_values("percentile")

    assert len(mad_rows) == 10

    for _, row in mad_rows.iterrows():
        expected = np.percentile(mad, row["percentile"])
        np.testing.assert_allclose(
            row["raw_reference"],
            expected,
            rtol=1e-6,
            atol=1e-8
        )

        np.testing.assert_allclose(
            row["normalized_reference"],
            row["raw_reference"] / std,
            rtol=1e-6,
            atol=1e-8
        )

    # Empirical reference grid.
    grid = []

    for _, row in mad_rows.iterrows():
        reference = float(row["raw_reference"])
        normalized = reference / std

        ratio_mad = reference / mad
        ratio_std = reference / temporal_std

        grid.append({
            "percentile": int(row["percentile"]),
            "reference_raw": reference,
            "reference_normalized": normalized,

            "sensor_mad_coverage_pct":
                float(np.mean(mad >= reference) * 100),

            "sensor_median_diff_coverage_pct":
                float(np.mean(median_diff >= reference) * 100),

            "sensor_p90_diff_coverage_pct":
                float(np.mean(p90_diff >= reference) * 100),

            "sensor_p95_diff_coverage_pct":
                float(np.mean(p95_diff >= reference) * 100),

            "sensor_std_coverage_pct":
                float(np.mean(temporal_std >= reference) * 100),

            "median_reference_over_sensor_mad":
                float(np.median(ratio_mad)),

            "p90_reference_over_sensor_mad":
                float(np.percentile(ratio_mad, 90)),

            "median_reference_over_sensor_std":
                float(np.median(ratio_std)),

            "p90_reference_over_sensor_std":
                float(np.percentile(ratio_std, 90)),
        })

    grid_df = pd.DataFrame(grid)

    # Separate pooled temporal-difference references.
    diff_rows = dist[
        dist["statistic"] == "absolute_temporal_differences"
    ].sort_values("percentile")

    pooled = []

    for _, row in diff_rows.iterrows():
        pooled.append({
            "percentile": int(row["percentile"]),
            "raw_reference": float(row["raw_reference"]),
            "normalized_reference": float(row["raw_reference"] / std),
        })

    report = {
        "experiment": "GM03B02A",
        "status": "PASS",
        "dataset": "PEMS03",
        "num_sensors": 358,
        "training_timestamps": 15724,
        "training_mean_raw": mean,
        "training_std_raw": std,

        "source_data_sha256": summary["source_data_sha256"],

        "reference_method":
            "Empirical quantiles of sensor-wise unscaled temporal MAD",

        "reference_levels": grid,

        "pooled_temporal_difference_references": pooled,

        "budget_selected": False,
        "delta_budget_raw": None,
        "delta_budget_normalized": None,

        "optimizer_created": False,
        "optimizer_executed": False,
        "victim_training": False,
        "checkpoint_modified": False,
        "source_data_modified": False,

        "scope":
            "Read-only empirical scale comparison. "
            "Reference scales are descriptive statistics, "
            "not selected perturbation budgets."
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)

    grid_df.to_csv(
        OUTPUT / "empirical_scale_grid.csv",
        index=False
    )

    pd.DataFrame(pooled).to_csv(
        OUTPUT / "pooled_difference_references.csv",
        index=False
    )

    with open(OUTPUT / "report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("=" * 72)
    print("GM-03B-02A EMPIRICAL SCALE GRID")
    print("=" * 72)

    print(grid_df.to_string(index=False))

    print("\nBudget selected: NO")
    print("Optimization: NO")
    print("Victim training: NO")
    print("\nOUTPUT:", OUTPUT)
    print("GM-03B-02A: PASS")


if __name__ == "__main__":
    main()
