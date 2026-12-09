import os
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import pandas as pd

from run import parser_args

REF_DIR = Path(
    "experiments/paper_a_gm03b00c01_empirical_reference_v1"
)

PREVIOUS_DIR = Path(
    "experiments/paper_a_gm03b02a_empirical_scale_grid_v1"
)

OUTPUT = Path(
    "experiments/paper_a_gm03b02b_budget_calibration_evidence_v1"
)


def ratio_statistics(reference, values):
    ratio = np.divide(
        reference,
        values,
        out=np.full_like(values, np.inf, dtype=np.float64),
        where=values > 0
    )

    return {
        "median": float(np.median(ratio)),
        "p90": float(np.percentile(ratio, 90)),
        "p95": float(np.percentile(ratio, 95)),
        "zero_denominator_count": int(np.sum(values == 0)),
    }


def main():

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing overwrite: {OUTPUT}"
        )

    with open(REF_DIR / "summary.json") as f:
        reference_summary = json.load(f)

    if reference_summary["status"] != "PASS":
        raise RuntimeError("Empirical reference audit failed.")

    sensor_ref = pd.read_csv(
        REF_DIR / "sensor_reference.csv"
    )

    distribution_ref = pd.read_csv(
        REF_DIR / "distribution_reference.csv"
    )

    previous_grid = pd.read_csv(
        PREVIOUS_DIR / "empirical_scale_grid.csv"
    )

    config = parser_args()

    raw = np.load(
        config.Dataset.data_filename
    )["data"]

    train = raw[
        :int(0.6 * len(raw)), :, 0
    ].astype(np.float64)

    assert train.shape == (15724, 358)
    assert len(sensor_ref) == 358

    mean = float(np.mean(train))
    std = float(np.std(train))

    assert np.isfinite(std) and std > 0

    # --------------------------------------------------
    # 1. Independent sensor statistics
    # --------------------------------------------------

    diff = np.diff(train, axis=0)
    abs_diff = np.abs(diff)

    sensor_mad = np.median(
        np.abs(
            diff - np.median(diff, axis=0)
        ),
        axis=0
    )

    sensor_std = np.std(train, axis=0)
    median_diff = np.median(abs_diff, axis=0)

    p90_diff = np.percentile(
        abs_diff, 90, axis=0
    )

    p95_diff = np.percentile(
        abs_diff, 95, axis=0
    )

    checks = {
        "mean_matches_reference": bool(
            np.isclose(
                mean,
                reference_summary["normalization"]["mean"],
                rtol=1e-8
            )
        ),
        "std_matches_reference": bool(
            np.isclose(
                std,
                reference_summary["normalization"]["std"],
                rtol=1e-8
            )
        ),
        "mad_matches_reference": bool(
            np.allclose(
                sensor_mad,
                sensor_ref["temporal_difference_mad_raw"],
                rtol=1e-6,
                atol=1e-8
            )
        ),
        "std_matches_sensor_reference": bool(
            np.allclose(
                sensor_std,
                sensor_ref["temporal_std_raw"],
                rtol=1e-6,
                atol=1e-8
            )
        ),
        "median_difference_matches": bool(
            np.allclose(
                median_diff,
                sensor_ref["median_absolute_difference_raw"],
                rtol=1e-6,
                atol=1e-8
            )
        ),
        "p90_difference_matches": bool(
            np.allclose(
                p90_diff,
                sensor_ref["p90_absolute_difference_raw"],
                rtol=1e-6,
                atol=1e-8
            )
        ),
    }

    if not all(checks.values()):
        raise RuntimeError(
            f"Independent reference mismatch: {checks}"
        )

    # --------------------------------------------------
    # 2. Empirical reference scale families
    # --------------------------------------------------

    families = [
        "sensor_temporal_difference_mad",
        "absolute_temporal_differences",
        "sensor_temporal_std",
    ]

    candidates = distribution_ref[
        distribution_ref["statistic"].isin(families)
    ].copy()

    if len(candidates) != 30:
        raise RuntimeError(
            f"Expected 30 reference scales, got {len(candidates)}"
        )

    summary_rows = []
    sensor_rows = []

    for index, row in candidates.iterrows():

        family = row["statistic"]
        percentile = int(row["percentile"])
        reference = float(row["raw_reference"])

        if not np.isfinite(reference) or reference < 0:
            raise RuntimeError("Invalid empirical reference.")

        normalized_reference = reference / std

        # Sensor-wise comparison.
        mad_coverage = sensor_mad >= reference
        median_coverage = median_diff >= reference
        p90_coverage = p90_diff >= reference
        p95_coverage = p95_diff >= reference
        std_coverage = sensor_std >= reference

        # Worst-case negative perturbation envelope.
        negative_coordinates = train - reference < 0

        negative_sensors = np.any(
            negative_coordinates,
            axis=0
        )

        mad_ratio = ratio_statistics(
            reference, sensor_mad
        )

        std_ratio = ratio_statistics(
            reference, sensor_std
        )

        summary_rows.append({
            "reference_family": family,
            "percentile": percentile,
            "reference_raw": reference,
            "reference_normalized": normalized_reference,

            "mad_coverage_pct":
                float(np.mean(mad_coverage) * 100),

            "median_difference_coverage_pct":
                float(np.mean(median_coverage) * 100),

            "p90_difference_coverage_pct":
                float(np.mean(p90_coverage) * 100),

            "p95_difference_coverage_pct":
                float(np.mean(p95_coverage) * 100),

            "sensor_std_coverage_pct":
                float(np.mean(std_coverage) * 100),

            "median_reference_over_mad":
                mad_ratio["median"],

            "p90_reference_over_mad":
                mad_ratio["p90"],

            "median_reference_over_std":
                std_ratio["median"],

            "p90_reference_over_std":
                std_ratio["p90"],

            "negative_envelope_coordinate_pct":
                float(np.mean(negative_coordinates) * 100),

            "negative_envelope_sensor_pct":
                float(np.mean(negative_sensors) * 100),
        })

        for i in range(358):
            sensor_rows.append({
                "reference_family": family,
                "percentile": percentile,
                "sensor_index": i,
                "reference_raw": reference,

                "sensor_mad_raw": float(sensor_mad[i]),
                "reference_over_mad": (
                    float(reference / sensor_mad[i])
                    if sensor_mad[i] > 0 else None
                ),

                "sensor_std_raw": float(sensor_std[i]),
                "reference_over_std": (
                    float(reference / sensor_std[i])
                    if sensor_std[i] > 0 else None
                ),

                "median_abs_difference_raw":
                    float(median_diff[i]),

                "p90_abs_difference_raw":
                    float(p90_diff[i]),

                "p95_abs_difference_raw":
                    float(p95_diff[i]),

                "negative_envelope_coordinate_pct":
                    float(np.mean(negative_coordinates[:, i]) * 100),
            })

    # --------------------------------------------------
    # 3. Cross-check GM-03B-02A
    # --------------------------------------------------

    mad_grid = previous_grid.sort_values("percentile")

    expected_mad = candidates[
        candidates["statistic"] ==
        "sensor_temporal_difference_mad"
    ].sort_values("percentile")

    grid_consistent = np.allclose(
        mad_grid["reference_raw"].to_numpy(),
        expected_mad["raw_reference"].to_numpy(),
        rtol=1e-6,
        atol=1e-8
    )

    if not grid_consistent:
        raise RuntimeError(
            "GM-03B-02A grid does not match source references."
        )

    # --------------------------------------------------
    # 4. Report
    # --------------------------------------------------

    report = {
        "experiment": "GM03B02B",
        "status": "PASS",

        "dataset": "PEMS03",
        "model_scope": "FEDformer",
        "training_timestamps": 15724,
        "num_sensors": 358,

        "training_mean_raw": mean,
        "training_std_raw": std,

        "independent_checks": checks,
        "gm03b02a_consistency": bool(grid_consistent),

        "reference_families": families,
        "reference_scale_count": len(summary_rows),

        "normalization":
            "reference_normalized = reference_raw / training_std",

        "lower_bound_audit":
            "Worst-case symmetric raw-space envelope x - reference",

        "budget_selected": False,
        "delta_budget_raw": None,
        "delta_budget_normalized": None,

        "seed_set_selected": False,
        "alpha_S_selected": False,
        "alpha_T_selected": False,

        "optimizer_created": False,
        "optimizer_executed": False,
        "victim_training": False,

        "checkpoint_modified": False,
        "source_data_modified": False,

        "scope":
            "Read-only budget calibration evidence. "
            "Empirical scales are descriptive references, "
            "not selected perturbation budgets. "
            "No epsilon or Delta_delta is inferred."
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)

    pd.DataFrame(summary_rows).to_csv(
        OUTPUT / "budget_scale_evidence.csv",
        index=False
    )

    pd.DataFrame(sensor_rows).to_csv(
        OUTPUT / "sensor_candidate_evidence.csv",
        index=False
    )

    with open(OUTPUT / "report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("=" * 72)
    print("GM-03B-02B BUDGET CALIBRATION EVIDENCE")
    print("=" * 72)

    print("\nINDEPENDENT CHECKS")
    print(json.dumps(checks, indent=2))

    print("\nEMPIRICAL SCALE EVIDENCE")
    print(pd.DataFrame(summary_rows).to_string(index=False))

    print("\nBudget selected: NO")
    print("Delta optimization: NO")
    print("Victim training: NO")

    print("\nOUTPUT:", OUTPUT)
    print("GM-03B-02B: PASS")


if __name__ == "__main__":
    main()
