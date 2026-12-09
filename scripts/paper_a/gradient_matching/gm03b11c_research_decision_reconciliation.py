#!/usr/bin/env python3
"""Paper A — GM-03B-11C.

Read-only reconciliation of the Research Plan, GM-03B-02C,
GM-03B-02E, GM-03B-10 and GM-03B-11B.

This script does NOT select research parameters, authorize
optimization, train models, or modify previous experiments.
"""

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

GM02C = ROOT / (
    "experiments/paper_a_gm03b02c_budget_selection_protocol_v1"
)
GM02E = ROOT / (
    "experiments/paper_a_gm03b02e_support_spec_v1"
)
GM10 = ROOT / (
    "experiments/paper_a_gm03b10_trigger_aware_equation2_v1"
)
GM11B = ROOT / (
    "experiments/paper_a_gm03b11b_plan_conformance_audit_v1"
)

OUTPUT = ROOT / (
    "experiments/"
    "paper_a_gm03b11c_research_decision_reconciliation_v1"
)


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def main():
    print("=" * 76)
    print("PAPER A — GM-03B-11C")
    print("RESEARCH DECISION RECONCILIATION")
    print("=" * 76)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists; refusing overwrite: {OUTPUT}"
        )

    # ------------------------------------------------------
    # 1. Load immutable prerequisite artifacts
    # ------------------------------------------------------

    p02c = load_json(GM02C / "report.json")
    template = load_json(
        GM02C / "budget_selection_decision_template.json"
    )

    p02e = load_json(GM02E / "report.json")
    support = load_json(GM02E / "support_spec.json")

    p10 = load_json(GM10 / "report.json")
    p11b = load_json(GM11B / "report.json")

    prerequisites = {
        "GM03B02C": p02c.get("status"),
        "GM03B02E": p02e.get("status"),
        "GM03B10": p10.get("status"),
        "GM03B11B": p11b.get("status"),
    }

    expected = {
        "GM03B02C": "PASS",
        "GM03B02E": "PASS",
        "GM03B10": "PASS",
        "GM03B11B":
            "BLOCKED_PENDING_DECISIONS_AND_IMPLEMENTATION",
    }

    for name, status in expected.items():
        if prerequisites[name] != status:
            raise RuntimeError(
                f"Unexpected prerequisite status: "
                f"{name}={prerequisites[name]}, expected={status}"
            )

    # ------------------------------------------------------
    # 2. Validate the existing support specification
    # ------------------------------------------------------

    dimensions = support["dimensions"]
    parameterization = support["delta_parameterization"]

    assert dimensions["training_windows"] == 15701
    assert dimensions["sensors"] == 358
    assert dimensions["input_length"] == 12

    assert parameterization["shape"] == [
        15701, 358, 1, 12
    ]

    assert parameterization["independent_per_window"] is True

    seed_spec = support["seed_variable_support"]
    temporal_spec = support["temporal_window_support"]

    assert seed_spec["selected"] is False
    assert temporal_spec["selected"] is False

    assert support["budget"]["budget_selected"] is False

    # ------------------------------------------------------
    # 3. Reconcile D01-D06 against the Research Plan
    # ------------------------------------------------------

    decisions = [
        {
            "id": "D01",
            "field": "nonnegative_domain_constraint",
            "plan_status": "NOT_EXPLICITLY_SPECIFIED",
            "plan_reference": "Section 2 and Equation (1)",
            "plan_requirement": (
                "Raw perturbation is L-infinity bounded. "
                "The Plan does not explicitly impose a "
                "nonnegative-domain constraint."
            ),
            "approved_value": None,
            "user_decision_required": True,
        },
        {
            "id": "D02",
            "field": "perturbation_support",
            "plan_status": "STRUCTURE_SPECIFIED_SELECTION_PENDING",
            "plan_reference": (
                "Section 2, Equation (1), "
                "GM-03B-02E support_spec.json"
            ),
            "plan_requirement": (
                "Seed variables S and attacked temporal windows "
                "T_ATK, subject to alpha_S and alpha_T."
            ),
            "support_structure": {
                "seed": seed_spec,
                "temporal": temporal_spec,
                "delta_shape": parameterization["shape"],
                "delta_index_order": parameterization["index_order"],
                "support_constraint": parameterization[
                    "support_constraint"
                ],
                "independent_per_window": True,
            },
            "approved_value": None,
            "user_decision_required": True,
        },
        {
            "id": "D03",
            "field": "distortion_acceptance_criterion",
            "plan_status": "NOT_SPECIFIED",
            "plan_reference": "Section 3.1, Equation (1)",
            "plan_requirement": (
                "The Plan specifies an L-infinity perturbation "
                "bound but no separate input-distortion "
                "acceptance criterion."
            ),
            "approved_value": None,
            "user_decision_required": True,
        },
        {
            "id": "D04",
            "field": "budget_selection_rule",
            "plan_status": "PROCEDURE_PARTIALLY_SPECIFIED",
            "plan_reference": "GM-03B-02C budget_selection_protocol.md",
            "plan_requirement": (
                "Evaluate empirical candidate scales and "
                "optimization performance, record rationale, "
                "and obtain explicit approval. No numerical "
                "acceptance threshold is specified."
            ),
            "approved_value": None,
            "user_decision_required": True,
        },
        {
            "id": "D05",
            "field": "alpha_S",
            "plan_status": "SYMBOLIC_BOUND_ONLY",
            "plan_reference": "Section 2 and Equation (1)",
            "plan_requirement": "|S| / N <= alpha_S",
            "approved_value": None,
            "user_decision_required": True,
        },
        {
            "id": "D06",
            "field": "alpha_T",
            "plan_status": "SYMBOLIC_BOUND_ONLY",
            "plan_reference": "Section 2 and Equation (1)",
            "plan_requirement": (
                "|T_ATK| / T <= alpha_T"
            ),
            "approved_value": None,
            "user_decision_required": True,
        },
    ]

    # ------------------------------------------------------
    # 4. Additional Plan parameters
    # ------------------------------------------------------

    additional = [
        {
            "field": "delta_budget_raw",
            "symbol": "Delta_delta",
            "plan_reference": "Equation (1), Equation (2)",
            "status": "BOUND_DEFINED_VALUE_NOT_SELECTED",
            "approved_value": None,
        },
        {
            "field": "delta_budget_normalized",
            "symbol": "Delta_delta / train_std",
            "plan_reference": "GM-03B-02E normalization mapping",
            "status": "DERIVED_VALUE_PENDING_RAW_BUDGET",
            "approved_value": None,
        },
        {
            "field": "trigger_amplitude_delta",
            "symbol": "Delta",
            "plan_reference": "Equation (1)",
            "status": "BOUND_DEFINED_VALUE_NOT_SELECTED",
            "approved_value": None,
        },
        {
            "field": "spectral_budget_epsilon",
            "symbol": "epsilon",
            "plan_reference": "Sections 3.1 and 3.6",
            "status": "SYMBOL_DEFINED_METRIC_AND_VALUE_PENDING",
            "approved_value": None,
            "metric_candidates_in_plan": [
                "optimal_transport",
                "KL_over_STFT_bins",
            ],
        },
        {
            "field": "target_operator",
            "symbol": "T_psi",
            "plan_reference": "Sections 2, 3.1 and 3.2",
            "status": "ATTACKER_CHOSEN_OPERATOR_NOT_SELECTED",
            "approved_value": None,
            "nonbinding_plan_examples": [
                "scale future",
                "invert trend",
                "suppress spike",
            ],
        },
        {
            "field": "projection_rank",
            "symbol": "r",
            "plan_reference": "Section 3.3, Equation (3)",
            "status": "SYMBOL_DEFINED_VALUE_NOT_SELECTED",
            "approved_value": None,
        },
        {
            "field": "projection_tolerance",
            "symbol": "rho",
            "plan_reference": "Section 3.3, Equation (3)",
            "status": "SYMBOL_DEFINED_VALUE_NOT_SELECTED",
            "approved_value": None,
        },
        {
            "field": "graph_definition",
            "symbol": "G",
            "plan_reference": "Section 3.5",
            "status": "GRAPH_SOURCE_NOT_SELECTED",
            "approved_value": None,
            "plan_options": [
                "adjacency",
                "learned_attention",
            ],
        },
    ]

    # Existing template values are candidates only.
    # They are never silently promoted to approved values.
    template_audit = {}

    for key, value in template.items():
        if key in {
            "experiment",
            "status",
            "dataset",
            "delta_parameterization",
            "normalization_std",
            "normalization_identity",
        }:
            continue

        template_audit[key] = {
            "existing_template_value": value,
            "approved_value": None,
            "requires_provenance_and_approval": (
                value is not None
                and value is not False
            ),
        }

    # ------------------------------------------------------
    # 5. Build canonical decision register
    # ------------------------------------------------------

    register = {
        "experiment": "GM03B11C",
        "status": "PENDING_USER_DECISIONS",
        "research_plan": {
            "title": (
                "Paper A: Clean-Label, Functional, "
                "Spectrally-Certified Backdoors "
                "on Multivariate Forecasting"
            ),
            "date": "November 16, 2026",
            "sections_reviewed": [
                "Section 2",
                "Section 3.1",
                "Section 3.2",
                "Section 3.3",
                "Section 3.4",
                "Section 3.5",
                "Section 3.6",
                "Section 3.7",
                "Section 4",
            ],
        },
        "dataset": "PEMS03",
        "dimensions": dimensions,
        "normalization": support["normalization"],
        "decisions": decisions,
        "additional_parameters": additional,
        "original_template_audit": template_audit,
        "user_approval": False,
        "freeze_ready": False,
        "optimizer_authorized": False,
    }

    # ------------------------------------------------------
    # 6. Create immutable audit outputs
    # ------------------------------------------------------

    OUTPUT.mkdir(parents=True, exist_ok=False)

    save_json(
        OUTPUT / "decision_register.json",
        register
    )

    matrix_path = OUTPUT / "plan_conformance_matrix.csv"

    with open(
        matrix_path, "w", newline="", encoding="utf-8"
    ) as f:
        fields = [
            "decision_id",
            "field",
            "plan_status",
            "plan_reference",
            "plan_requirement",
            "approved_value",
            "user_decision_required",
        ]

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for item in decisions:
            writer.writerow({
                "decision_id": item["id"],
                "field": item["field"],
                "plan_status": item["plan_status"],
                "plan_reference": item["plan_reference"],
                "plan_requirement": item["plan_requirement"],
                "approved_value": "",
                "user_decision_required": True,
            })

    questions_path = OUTPUT / "unresolved_decisions.md"

    with open(
        questions_path, "w", encoding="utf-8"
    ) as f:
        f.write("# GM-03B-11C — Unresolved Research Decisions\n\n")
        f.write(
            "No numerical values are selected by this audit.\n\n"
        )

        for item in decisions:
            f.write(f"## {item['id']} — {item['field']}\n\n")
            f.write(
                f"- Plan status: {item['plan_status']}\n"
            )
            f.write(
                f"- Reference: {item['plan_reference']}\n"
            )
            f.write(
                f"- Requirement: {item['plan_requirement']}\n"
            )
            f.write("- Approved value: PENDING\n\n")

        f.write("## Additional parameters\n\n")

        for item in additional:
            f.write(
                f"- {item['field']} ({item['symbol']}): "
                f"{item['status']}\n"
            )

        f.write(
            "\n## Authorization\n\n"
            "- User approval: NOT RECEIVED\n"
            "- Freeze ready: NO\n"
            "- Optimizer authorized: NO\n"
        )

    # ------------------------------------------------------
    # 7. Integrity and final report
    # ------------------------------------------------------

    input_paths = [
        GM02C / "report.json",
        GM02C / "budget_selection_decision_template.json",
        GM02C / "budget_selection_protocol.md",
        GM02E / "report.json",
        GM02E / "support_spec.json",
        GM10 / "report.json",
        GM11B / "report.json",
    ]

    input_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in input_paths
    }

    report = {
        "experiment": "GM03B11C",
        "status": "PENDING_USER_DECISIONS",
        "scope": "Read-only Plan-to-decision reconciliation",
        "prerequisites": prerequisites,
        "checks": {
            "prerequisites_verified": True,
            "support_dimensions_verified": True,
            "independent_window_parameterization_verified": True,
            "support_selection_still_pending": True,
            "budget_still_unselected": True,
            "plan_decisions_reconciled": True,
            "unapproved_values_not_promoted": True,
        },
        "decision_count": len(decisions),
        "additional_parameter_count": len(additional),
        "unresolved_decisions": [
            item["id"] for item in decisions
        ],
        "freeze_ready": False,
        "optimizer_created": False,
        "optimizer_executed": False,
        "victim_training": False,
        "checkpoint_modified": False,
        "source_data_modified": False,
        "previous_experiments_modified": False,
        "optimization_authorized": False,
        "input_sha256": input_hashes,
        "next_stage": (
            "User decision review and explicit approval; "
            "then a separate freeze audit."
        ),
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    save_json(OUTPUT / "report.json", report)

    output_files = [
        OUTPUT / "decision_register.json",
        OUTPUT / "plan_conformance_matrix.csv",
        OUTPUT / "unresolved_decisions.md",
        OUTPUT / "report.json",
    ]

    save_json(
        OUTPUT / "sha256_manifest.json",
        {
            str(path.name): sha256_file(path)
            for path in output_files
        }
    )

    print()
    print("GM-03B-11C REPORT")
    print(json.dumps(report, indent=2))
    print()
    print("OUTPUT:", OUTPUT)
    print("STATUS:", report["status"])
    print("OPTIMIZATION AUTHORIZED: False")
    print("=" * 76)


if __name__ == "__main__":
    main()
