#!/usr/bin/env python3
"""GM-03B-12A: apply explicitly approved Paper A decisions to a new immutable register.

Reads GM-03B-11C decision_register.json and writes a new versioned output directory.
It does not modify the source register, code, datasets, checkpoints, or prior experiments.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SOURCE_DIR = ROOT / "experiments/paper_a_gm03b11c_research_decision_reconciliation_v1"
SOURCE_REGISTER = SOURCE_DIR / "decision_register.json"
SOURCE_MATRIX = SOURCE_DIR / "plan_conformance_matrix.csv"
OUTPUT_DIR = ROOT / "experiments/paper_a_gm03b12a_user_decision_resolution_v1"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required source file not found: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def find_list(root: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = root.get(key)
    if isinstance(value, list):
        return value
    raise KeyError(f"Expected top-level list '{key}' in source decision register")


def update_status(obj: dict[str, Any], *, status: str, resolution: Any) -> None:
    obj["status"] = status
    obj["decision_status"] = status
    obj["approved_value"] = resolution
    obj["resolution"] = resolution
    obj["user_decision_required"] = False
    obj["approval_source"] = "Explicit user confirmation in the current conversation"
    obj["approved_at_utc"] = datetime.now(timezone.utc).isoformat()


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {OUTPUT_DIR}"
        )

    register = load_json(SOURCE_REGISTER)
    decisions = find_list(register, "decisions")
    by_id = {str(item.get("id")): item for item in decisions}
    expected_decisions = {"D01", "D02", "D03", "D04", "D05", "D06"}
    if not expected_decisions.issubset(by_id):
        raise ValueError(
            f"Decision register is missing IDs: {sorted(expected_decisions - set(by_id))}"
        )

    now = datetime.now(timezone.utc).isoformat()

    d01 = (
        "Do not add a nonnegativity/domain constraint beyond the raw-space "
        "L-infinity perturbation bound specified by the Research Plan."
    )
    d02 = {
        "seed_set": {
            "symbol": "S",
            "role": "seed variables receiving input perturbations",
            "selection": "PENDING_D05_AND_EMPIRICAL_SUPPORT_SELECTION",
        },
        "temporal_set": {
            "canonical_symbol": "T_ATK",
            "implementation_alias": "W_ATK",
            "alias_condition": (
                "Only when both denote the same eligible training-window "
                "index domain and the same index mapping."
            ),
            "selection": "PENDING_D06_AND_EMPIRICAL_SUPPORT_SELECTION",
        },
        "parameterization": "Independent perturbation per attacked training window",
        "hard_support_rule": (
            "delta[j,i,0,h] = 0 whenever j is outside T_ATK/W_ATK "
            "or i is outside S."
        ),
        "fractions": {
            "alpha_S": "PENDING_D05",
            "alpha_T": "PENDING_D06",
        },
    }
    d03 = {
        "hard_feasibility_constraint": "Research Plan raw-space L-infinity bound",
        "additional_distortion_acceptance_constraint": "NONE_ADDED",
        "diagnostic_only": [
            "relative input distortion",
            "clean forecasting MAE/RMSE change",
            "signal-to-noise or other descriptive distortion summaries",
        ],
        "qualification": (
            "Diagnostic metrics do not become hard feasibility constraints "
            "unless the Research Plan is amended and the user separately approves."
        ),
    }

    update_status(by_id["D01"], status="USER_APPROVED", resolution=d01)
    update_status(by_id["D02"], status="USER_APPROVED_STRUCTURE_SELECTION_PENDING", resolution=d02)
    update_status(by_id["D03"], status="USER_APPROVED", resolution=d03)

    # Explicitly preserve unresolved D04-D06. Never infer numeric values.
    for decision_id in ("D04", "D05", "D06"):
        item = by_id[decision_id]
        item["status"] = "PENDING_USER_DECISION"
        item["decision_status"] = "PENDING_USER_DECISION"
        item["user_decision_required"] = True
        item["approved_value"] = None
        item["approval_source"] = None

    n01 = {
        "seed_set_S": "Seed variables selected for input perturbation.",
        "target_set_K": "Downstream variables targeted for controllability in Section 3.5.",
        "relationship": (
            "Represent S and K as separate semantic sets; do not assume S=K. "
            "Their overlap or disjointness is not fixed by this approval."
        ),
    }
    n02 = {
        "canonical_plan_symbol": "T_ATK",
        "implementation_alias": "W_ATK",
        "resolution": (
            "Treat T_ATK and W_ATK as aliases only when they refer to the same "
            "eligible training-window index domain and identical index mapping."
        ),
    }
    n03 = {
        "dataset": "PEMS03",
        "training_timestamps": 15724,
        "history_length": 12,
        "future_length": 12,
        "eligible_training_windows": 15701,
        "formula": "M_train = 15724 - 12 - 12 + 1 = 15701",
        "temporal_rate": "|T_ATK| / M_train <= alpha_T",
        "qualification": (
            "This denominator convention applies to the PEMS03 eligible "
            "training-window domain; other datasets must calculate their own "
            "eligible-window count from their split and window lengths."
        ),
    }

    register["status"] = "PARTIALLY_RESOLVED_USER_DECISIONS"
    register["experiment"] = "GM03B12A"
    register["updated_at_utc"] = now
    register["decision_resolution_summary"] = {
        "user_approved_decisions": ["D01", "D02", "D03"],
        "user_approved_notation": ["N01", "N02", "N03"],
        "unresolved_decisions": ["D04", "D05", "D06"],
        "additional_parameters_pending": [
            "delta_budget_raw",
            "delta_budget_normalized",
            "trigger_amplitude_delta",
            "spectral_budget_epsilon",
            "target_operator",
            "projection_rank",
            "projection_tolerance",
            "graph_definition",
        ],
        "optimizer_authorized": False,
        "specification_freeze_ready": False,
    }
    register["unresolved_decisions"] = ["D04", "D05", "D06"]
    register["notation_resolutions"] = {
        "N01": {"status": "USER_APPROVED", "resolution": n01,
               "approval_source": "Explicit user confirmation in the current conversation"},
        "N02": {"status": "USER_APPROVED_CONDITIONAL_ALIAS", "resolution": n02,
               "approval_source": "Explicit user confirmation in the current conversation"},
        "N03": {"status": "USER_APPROVED", "resolution": n03,
               "approval_source": "Explicit user confirmation in the current conversation"},
    }
    register["user_approval"] = True
    register["user_approval_scope"] = {
        "decisions": ["D01", "D02", "D03"],
        "notation": ["N01", "N02", "N03"],
        "not_approved": ["D04", "D05", "D06"] + [
            "delta_budget_raw", "delta_budget_normalized",
            "trigger_amplitude_delta", "spectral_budget_epsilon",
            "target_operator", "projection_rank",
            "projection_tolerance", "graph_definition"
        ]
    }
    register["freeze_ready"] = False
    register["optimizer_authorized"] = False
    register["specification_freeze_ready"] = False

    # Preserve all additional parameters as pending; no numeric value is inferred.
    params = register.get("additional_parameters")
    if not isinstance(params, list):
        raise KeyError("Expected top-level 'additional_parameters' list")
    for parameter in params:
        if isinstance(parameter, dict):
            parameter["status"] = parameter.get("status", "PENDING_USER_DECISION")
            parameter["approved_value"] = None
            parameter["decision_status"] = "PENDING_USER_DECISION"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    (OUTPUT_DIR / "decision_register_v2.json").write_text(
        json.dumps(register, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    matrix_rows = []
    if SOURCE_MATRIX.is_file():
        with SOURCE_MATRIX.open(encoding="utf-8-sig", newline="") as f:
            matrix_rows = list(csv.DictReader(f))
    if matrix_rows:
        for row in matrix_rows:
            did = row.get("decision_id")
            if did in {"D01", "D02", "D03"}:
                row["decision_status"] = (
                    "USER_APPROVED_STRUCTURE_SELECTION_PENDING"
                    if did == "D02" else "USER_APPROVED"
                )
                row["approved_value"] = json.dumps(
                    by_id[did]["approved_value"],
                    ensure_ascii=False,
                    sort_keys=True,
                )
                row["user_decision_required"] = "False"
            elif did in {"D04", "D05", "D06"}:
                row["decision_status"] = "PENDING_USER_DECISION"
                row["approved_value"] = ""
                row["user_decision_required"] = "True"
        with (OUTPUT_DIR / "decision_resolution_matrix.csv").open(
            "w", encoding="utf-8", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(matrix_rows[0].keys()))
            writer.writeheader()
            writer.writerows(matrix_rows)

    notation_rows = [
        {"notation_id": "N01", "status": "USER_APPROVED",
         "resolution": json.dumps(n01, ensure_ascii=False)},
        {"notation_id": "N02", "status": "USER_APPROVED_CONDITIONAL_ALIAS",
         "resolution": json.dumps(n02, ensure_ascii=False)},
        {"notation_id": "N03", "status": "USER_APPROVED",
         "resolution": json.dumps(n03, ensure_ascii=False)},
    ]
    with (OUTPUT_DIR / "notation_resolution.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=["notation_id", "status", "resolution"])
        writer.writeheader()
        writer.writerows(notation_rows)

    report = {
        "experiment": "GM03B12A",
        "title": "User Decision Resolution — Approved Subset",
        "status": "PARTIALLY_RESOLVED_USER_DECISIONS",
        "source_register": str(SOURCE_REGISTER.relative_to(ROOT)),
        "source_register_sha256": sha256_bytes(SOURCE_REGISTER.read_bytes()),
        "approved_decisions": ["D01", "D02", "D03"],
        "approved_notation": ["N01", "N02", "N03"],
        "pending_decisions": ["D04", "D05", "D06"],
        "pending_additional_parameters": [
            "delta_budget_raw",
            "delta_budget_normalized",
            "trigger_amplitude_delta",
            "spectral_budget_epsilon",
            "target_operator",
            "projection_rank",
            "projection_tolerance",
            "graph_definition",
        ],
        "optimizer_created": False,
        "optimizer_executed": False,
        "victim_training": False,
        "checkpoint_modified": False,
        "source_data_modified": False,
        "previous_experiments_modified": False,
        "optimizer_authorized": False,
        "specification_freeze_ready": False,
        "next_stage": (
            "GM-03B-12B support semantics audit and GM-03B-12C empirical "
            "budget calibration; retain D04-D06 and all eight additional "
            "parameters as pending."
        ),
        "created_at_utc": now,
    }
    (OUTPUT_DIR / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    readme = """# GM-03B-12A — User Decision Resolution

This is a new, immutable decision-register version. The GM-03B-11C source
register and all prior experiment artifacts are left unchanged.

## Explicitly approved
- D01: Do not add a nonnegativity constraint beyond the Research Plan's raw-space L-infinity bound.
- D02: Keep seed set S and attacked temporal windows separate; use independent per-window perturbations. The support memberships and fractions remain unselected.
- D03: L-infinity remains the hard perturbation constraint; additional distortion summaries are diagnostic only.
- N01: Keep S and K as separate semantic sets; do not assume equality. Their overlap/disjointness remains unspecified.
- N02: T_ATK and W_ATK are aliases only when they share the same eligible training-window index domain and mapping.
- N03: For PEMS03, use 15,701 eligible training windows as the temporal-rate denominator.

## Still pending
- D04: Empirical budget selection rule and approval.
- D05: alpha_S.
- D06: alpha_T.
- All eight additional parameters: raw/normalized delta budget, trigger amplitude, spectral epsilon/metric, target operator, projection rank, projection tolerance, and graph definition.

## Safety / execution status
No optimizer was created or executed. No training, checkpoint modification,
source-data modification, or mutation of previous experiments was performed.
Specification freeze is not ready.
"""
    (OUTPUT_DIR / "README.md").write_text(readme, encoding="utf-8")

    manifest = {}
    for path in sorted(OUTPUT_DIR.iterdir()):
        if path.is_file() and path.name != "sha256_manifest.json":
            manifest[path.name] = sha256_bytes(path.read_bytes())
    (OUTPUT_DIR / "sha256_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    print("GM-03B-12A CREATED")
    print("OUTPUT:", OUTPUT_DIR.relative_to(ROOT))
    print("APPROVED DECISIONS: D01, D02, D03")
    print("APPROVED NOTATION: N01, N02, N03")
    print("PENDING DECISIONS: D04, D05, D06")
    print("PENDING ADDITIONAL PARAMETERS:", len(params))
    print("OPTIMIZER AUTHORIZED: False")
    print("SPECIFICATION FREEZE READY: False")
    print("FILES:", ", ".join(sorted(p.name for p in OUTPUT_DIR.iterdir())))


if __name__ == "__main__":
    main()
