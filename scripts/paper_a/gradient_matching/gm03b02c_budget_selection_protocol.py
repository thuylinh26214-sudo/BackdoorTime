import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

REF_DIR = ROOT / (
    "experiments/paper_a_gm03b00c01_empirical_reference_v1"
)

GRID_DIR = ROOT / (
    "experiments/paper_a_gm03b02a_empirical_scale_grid_v1"
)

EVIDENCE_DIR = ROOT / (
    "experiments/paper_a_gm03b02b_budget_calibration_evidence_v1"
)

OUTPUT = ROOT / (
    "experiments/paper_a_gm03b02c_budget_selection_protocol_v1"
)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():

    print("=" * 72)
    print("PAPER A — GM-03B-02C")
    print("FORMAL BUDGET SELECTION PROTOCOL")
    print("=" * 72)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing overwrite: {OUTPUT}"
        )

    # --------------------------------------------------
    # 1. Load previous validated evidence
    # --------------------------------------------------

    ref = load_json(REF_DIR / "summary.json")

    evidence = load_json(
        EVIDENCE_DIR / "report.json"
    )

    require(ref["status"] == "PASS", "Reference audit failed")

    require(
        evidence["status"] == "PASS",
        "GM-03B-02B evidence failed"
    )

    require(
        evidence["budget_selected"] is False,
        "Unexpected previous budget selection"
    )

    std = float(
        ref["normalization"]["std"]
    )

    require(std > 0, "Invalid training standard deviation")

    aggregate = pd.read_csv(
        EVIDENCE_DIR / "budget_scale_evidence.csv"
    )

    sensor = pd.read_csv(
        EVIDENCE_DIR / "sensor_candidate_evidence.csv"
    )

    require(
        len(aggregate) == 30,
        "Expected 30 empirical references"
    )

    require(
        len(sensor) == 30 * 358,
        "Unexpected sensor evidence coverage"
    )

    # --------------------------------------------------
    # 2. Independent aggregation audit
    # --------------------------------------------------

    matrix = []

    keys = [
        "reference_family",
        "percentile"
    ]

    for _, row in aggregate.iterrows():

        family = row["reference_family"]
        percentile = int(row["percentile"])

        subset = sensor[
            (sensor["reference_family"] == family)
            & (sensor["percentile"] == percentile)
        ]

        require(
            len(subset) == 358,
            f"Sensor coverage failure: {family}, P{percentile}"
        )

        require(
            subset["sensor_index"].nunique() == 358,
            "Duplicate or missing sensor"
        )

        reference = float(row["reference_raw"])

        normalized = reference / std

        require(
            np.isclose(
                normalized,
                row["reference_normalized"],
                rtol=1e-7,
                atol=1e-10
            ),
            "Raw/normalized mapping mismatch"
        )

        # Recompute coordinate-level and sensor-level
        # negative envelope statistics.

        coordinate_negative = float(
            subset["negative_envelope_coordinate_pct"].mean()
        )

        sensor_negative = float(
            (
                subset["negative_envelope_coordinate_pct"] > 0
            ).mean() * 100
        )

        require(
            np.isclose(
                coordinate_negative,
                row["negative_envelope_coordinate_pct"],
                atol=1e-6
            ),
            "Coordinate envelope aggregation mismatch"
        )

        require(
            np.isclose(
                sensor_negative,
                row["negative_envelope_sensor_pct"],
                atol=1e-6
            ),
            "Sensor envelope aggregation mismatch"
        )

        # Conditional mathematical guarantee:
        # A symmetric [-r, r] box over the complete
        # training domain preserves nonnegativity only
        # when every training value is >= r.

        global_box_status = (
            "PASS_IF_NONNEGATIVITY_REQUIRED"
            if coordinate_negative == 0
            else "FAIL_IF_NONNEGATIVITY_REQUIRED"
        )

        matrix.append({

            "reference_family": family,
            "percentile": percentile,

            "reference_scale_raw": reference,
            "reference_scale_normalized": normalized,

            "mad_coverage_pct":
                float(row["mad_coverage_pct"]),

            "median_difference_coverage_pct":
                float(row["median_difference_coverage_pct"]),

            "p90_difference_coverage_pct":
                float(row["p90_difference_coverage_pct"]),

            "p95_difference_coverage_pct":
                float(row["p95_difference_coverage_pct"]),

            "sensor_std_coverage_pct":
                float(row["sensor_std_coverage_pct"]),

            "negative_envelope_coordinate_pct":
                coordinate_negative,

            "negative_envelope_sensor_pct":
                sensor_negative,

            "global_symmetric_box_nonnegative_status":
                global_box_status,

            "domain_requirement":
                "NOT_YET_CONFIRMED",

            "selected_as_delta_budget":
                False,

            "selection_status":
                "NOT_SELECTED"
        })

    matrix_df = pd.DataFrame(matrix)

    # --------------------------------------------------
    # 3. Formal unresolved decision requirements
    # --------------------------------------------------

    requirements = [
        {
            "id": "D01",
            "decision": "Input data domain",
            "question": (
                "Is nonnegative raw traffic a hard constraint "
                "for every perturbed coordinate?"
            ),
            "status": "REQUIRES_DECISION"
        },
        {
            "id": "D02",
            "decision": "Perturbation support",
            "question": (
                "Which sensors and temporal windows may be perturbed?"
            ),
            "status": "REQUIRES_DECISION"
        },
        {
            "id": "D03",
            "decision": "Input distortion",
            "question": (
                "What scientifically justified distortion criterion "
                "defines an acceptable poison input?"
            ),
            "status": "REQUIRES_DECISION"
        },
        {
            "id": "D04",
            "decision": "Budget selection",
            "question": (
                "What preregistered rule determines an acceptable "
                "Delta_delta using empirical and optimization evidence?"
            ),
            "status": "REQUIRES_DECISION"
        },
        {
            "id": "D05",
            "decision": "Seed fraction",
            "question": (
                "What is the authorized alpha_S constraint?"
            ),
            "status": "REQUIRES_DECISION"
        },
        {
            "id": "D06",
            "decision": "Temporal poison rate",
            "question": (
                "What is the authorized alpha_T constraint?"
            ),
            "status": "REQUIRES_DECISION"
        }
    ]

    # --------------------------------------------------
    # 4. Decision template
    # --------------------------------------------------

    decision = {

        "experiment": "GM03B02C",

        "status": "PENDING_USER_DECISION",

        "dataset": "PEMS03",

        "delta_parameterization": "RAW_DATA_SPACE",

        "delta_budget_raw": None,

        "delta_budget_normalized": None,

        "normalization_std": std,

        "normalization_identity": (
            "delta_norm = delta_raw / training_std"
        ),

        "spectral_budget_epsilon": None,

        "trigger_amplitude_delta": None,

        "alpha_S": None,

        "alpha_T": None,

        "nonnegative_domain_constraint": None,

        "perturbation_support": None,

        "distortion_acceptance_criterion": None,

        "budget_selection_rule": None,

        "user_approval": False,

        "optimizer_authorized": False
    }

    # --------------------------------------------------
    # 5. Protocol documentation
    # --------------------------------------------------

    protocol = """
# GM-03B-02C — Formal Budget Selection Protocol

## Objective

Establish an evidence-based procedure for selecting
the clean-label poison perturbation budget Delta_delta.

No budget is selected in this experiment.

## 1. Distinguish the constraints

Delta_delta:
    Raw-space input perturbation budget.

Delta:
    Trigger amplitude budget.

epsilon:
    Spectral stealth budget.

alpha_S:
    Maximum seed-variable fraction.

alpha_T:
    Maximum temporal poison rate.

These quantities are not interchangeable.

## 2. Empirical reference interpretation

The 30 empirical reference scales are descriptive
statistics derived from PEMS03 training data.

MAD, temporal difference quantiles and sensor
standard deviations are not automatically valid
perturbation budgets.

## 3. Data-domain validity

For a symmetric raw-space perturbation box:

    -r <= delta <= r

the global training-domain nonnegativity guarantee
requires every training coordinate to be at least r.

A failed global guarantee does not prove that an
optimized perturbation on a restricted support is invalid.

The actual perturbation support must be evaluated.

## 4. Selection requirements

Before selecting Delta_delta:

1. Confirm the raw data-domain constraint.
2. Define the permitted sensor support.
3. Define the permitted temporal support.
4. Establish an input-distortion criterion.
5. Evaluate empirical candidate scales.
6. Evaluate optimization performance.
7. Record the selection rationale.
8. Obtain explicit budget approval.

No numerical acceptance threshold is inferred here.

## 5. Optimization authorization

GM-03B-03 may begin only after:

- Delta_delta is explicitly specified.
- Raw/normalized mapping is verified.
- Perturbation support is specified.
- The applicable domain constraints are resolved.
- The experiment configuration is recorded.

## 6. Scope

This experiment is read-only.

It does not:
- Select Delta_delta.
- Select epsilon.
- Select Delta.
- Optimize delta.
- Train the victim.
- Modify checkpoints.
- Modify clean labels.
"""

    # --------------------------------------------------
    # 6. Save artifacts
    # --------------------------------------------------

    OUTPUT.mkdir(parents=True, exist_ok=False)

    matrix_df.to_csv(
        OUTPUT / "budget_feasibility_matrix.csv",
        index=False
    )

    with open(
        OUTPUT / "budget_selection_decision_template.json",
        "w"
    ) as f:
        json.dump(decision, f, indent=2)

    with open(
        OUTPUT / "budget_selection_protocol.md",
        "w"
    ) as f:
        f.write(protocol.strip() + "\n")

    report = {

        "experiment": "GM03B02C",

        "status": "PASS",

        "purpose": "Formal budget selection protocol",

        "reference_count": len(matrix_df),

        "sensor_count": 358,

        "normalization_std": std,

        "independent_sensor_aggregation": True,

        "raw_normalized_mapping": True,

        "decision_requirements": requirements,

        "budget_selected": False,

        "delta_budget_raw": None,

        "delta_budget_normalized": None,

        "epsilon_selected": False,

        "trigger_delta_selected": False,

        "optimizer_created": False,

        "optimizer_executed": False,

        "victim_training": False,

        "checkpoint_modified": False,

        "clean_labels_modified": False,

        "scope": (
            "Read-only formalization of budget selection. "
            "Empirical references remain candidates, not "
            "approved perturbation budgets."
        )
    }

    with open(OUTPUT / "report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\nDECISION REQUIREMENTS")
    for item in requirements:
        print(
            item["id"],
            item["decision"],
            item["status"]
        )

    print("\nEMPIRICAL CANDIDATES:", len(matrix_df))
    print("Budget selected: NO")
    print("Optimizer executed: NO")
    print("Victim training: NO")

    print("\nOUTPUT:", OUTPUT)
    print("GM-03B-02C: PASS")


if __name__ == "__main__":
    main()
