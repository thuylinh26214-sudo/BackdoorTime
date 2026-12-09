#!/usr/bin/env python3
"""Paper A — GM-03B-13A Training Policy Specification.

Creates an immutable, machine-readable training/freeze policy and experiment
matrices. This is a specification/audit stage only:
- no model is instantiated or trained;
- no optimizer is created or stepped;
- no dataset/checkpoint/source/prior experiment is modified;
- unresolved research decisions remain unresolved.

Run from any directory:
    python scripts/paper_a/gradient_matching/gm03b13a_training_policy_spec.py
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
REGISTER_PATH = (
    ROOT
    / "experiments/paper_a_gm03b12a_user_decision_resolution_v1/"
      "decision_register_v2.json"
)
PLAN_AUDIT_PATH = (
    ROOT
    / "experiments/paper_a_gm03b11d_full_plan_semantic_reconciliation_v1/"
      "report.json"
)
OUTPUT_DIR = ROOT / "experiments/paper_a_gm03b13a_training_policy_spec_v1"

DATASETS = ["PEMS03", "PEMS04", "PEMS08", "Weather", "ETTm1"]
MODELS = ["FEDformer", "STGCN", "GraphWaveNet", "AGCRN"]

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def load_json(path: Path, required: bool = True) -> dict[str, Any] | None:
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Required input missing: {path}")
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value

def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def find_checkpoints() -> list[dict[str, Any]]:
    roots = [ROOT / "experiments/clean_baseline", ROOT / "checkpoints"]
    found = []
    for base in roots:
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".pth", ".pt", ".ckpt"}:
                found.append({
                    "path": p.relative_to(ROOT).as_posix(),
                    "sha256": sha256_file(p),
                    "size_bytes": p.stat().st_size,
                    "role": (
                        "attacker_checkpoint_candidate"
                        if "attacker" in p.name.lower()
                        else "clean_or_other_checkpoint_candidate"
                    ),
                    "training_status": "NOT_INFERRED_FROM_FILE_EXISTENCE",
                })
    return found

def find_training_scripts() -> list[str]:
    roots = [ROOT / "scripts/paper_a", ROOT / "paper_a"]
    hits = set()
    tokens = ("train", "baseline", "victim", "attacker", "poison")
    for base in roots:
        if not base.exists():
            continue
        for p in base.rglob("*.py"):
            rel = p.relative_to(ROOT).as_posix()
            if any(t in p.name.lower() for t in tokens):
                hits.add(rel)
    return sorted(hits)

def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT_DIR}"
        )

    register = load_json(REGISTER_PATH, required=True)
    plan_audit = load_json(PLAN_AUDIT_PATH, required=False)

    if register is None:
        raise RuntimeError("Decision register unavailable.")

    decisions = {
        str(x.get("id")): x
        for x in register.get("decisions", [])
        if isinstance(x, dict)
    }
    required_ids = {"D01", "D02", "D03", "D04", "D05", "D06"}
    missing_ids = sorted(required_ids - set(decisions))
    if missing_ids:
        raise ValueError(f"Decision register missing: {missing_ids}")

    unresolved = [
        did for did in ["D04", "D05", "D06"]
        if decisions[did].get("approved_value") is None
        or decisions[did].get("decision_status") == "PENDING_USER_DECISION"
    ]
    additional = register.get("additional_parameters", [])
    additional_pending = [
        x.get("field", "UNKNOWN")
        for x in additional
        if isinstance(x, dict) and x.get("approved_value") is None
    ]

    checkpoints = find_checkpoints()
    training_scripts = find_training_scripts()

    # Training policy distinguishes model weights, model buffers, attacker
    # checkpoint weights, and the separately optimized poison variables.
    policy = {
        "experiment": "GM03B13A",
        "title": "Paper A Full Experimental Training Policy",
        "version": 1,
        "status": "POLICY_SPECIFICATION_DRAFT",
        "scope": "Training/freeze policy and permission specification only",
        "user_selected_protocol": "FULL_EXPERIMENTAL_PROTOCOL",
        "research_plan_authority": (
            "A training action is permitted only when the corresponding "
            "Research Plan experiment requires it and its experiment-specific "
            "configuration has been approved."
        ),
        "global_rules": {
            "clean_baseline_training": (
                "TRAIN only for a required clean-baseline/model-preparation "
                "experiment; keep each dataset/model/seed checkpoint separate."
            ),
            "gradient_matching_victim": (
                "FROZEN: victim/surrogate parameters and mutable buffers must "
                "remain unchanged. Autograd may compute gradients with respect "
                "to model parameters for the matching objective, but no victim "
                "optimizer step is allowed."
            ),
            "gradient_matching_attacker_checkpoint": (
                "FROZEN by default: an existing attacker checkpoint is used "
                "for inference/trigger generation as in GM03B10. Attacker "
                "retraining/fine-tuning requires a separately specified "
                "Research Plan experiment."
            ),
            "gradient_matching_poison_variables": (
                "OPTIMIZE only the explicitly authorized poison variables, "
                "such as sparse raw-space delta. This is not victim training "
                "and is not automatically attacker-checkpoint training."
            ),
            "trigger_generator_parameters": (
                "CONDITIONAL: optimize only if the approved method explicitly "
                "defines trigger-generator parameters as optimization "
                "variables. Do not infer this from the existence of an "
                "attacker checkpoint."
            ),
            "poisoned_victim_training": (
                "TRAIN only after a valid poison artifact and experiment "
                "configuration exist. Keep the poisoned checkpoint separate "
                "from its clean initialization checkpoint."
            ),
            "evaluation": (
                "FROZEN: no parameter updates during attack, clean forecasting, "
                "transfer, or detector evaluation."
            ),
            "defense_training": (
                "CONDITIONAL: update a model only when the specified defense "
                "algorithm explicitly requires pruning fine-tuning or another "
                "training step; preserve pre-defense and post-defense artifacts."
            ),
            "no_implicit_authorization": (
                "This policy does not authorize execution. GM03B12A currently "
                "reports optimizer_authorized=false and freeze_ready=false."
            ),
        },
        "model_roles": {
            "FEDformer": {
                "research_role": [
                    "Transformer continuity baseline",
                    "candidate frozen Gradient Matching surrogate",
                    "victim when an experiment explicitly evaluates the Transformer"
                ],
                "clean_training": "TRAIN_IF_REQUIRED_BY_PLAN",
                "gradient_matching": "FROZEN",
                "poisoned_victim_training": "TRAIN_IF_FEDFORMER_IS_THE_VICTIM",
                "evaluation": "FROZEN",
                "checkpoint_availability": "Inspect inventory; do not assume all datasets/seeds exist."
            },
            "STGCN": {
                "research_role": ["primary GNN victim"],
                "clean_training": "TRAIN_IF_REQUIRED_BY_PLAN",
                "gradient_matching": "FROZEN",
                "poisoned_victim_training": "TRAIN_IF_SELECTED_VICTIM",
                "evaluation": "FROZEN",
                "graph_dependency": "Requires a validated dataset-specific graph."
            },
            "GraphWaveNet": {
                "research_role": ["primary GNN victim"],
                "clean_training": "TRAIN_IF_REQUIRED_BY_PLAN",
                "gradient_matching": "FROZEN",
                "poisoned_victim_training": "TRAIN_IF_SELECTED_VICTIM",
                "evaluation": "FROZEN",
                "graph_dependency": "Requires a validated dataset-specific graph."
            },
            "AGCRN": {
                "research_role": ["primary GNN victim"],
                "clean_training": "TRAIN_IF_REQUIRED_BY_PLAN",
                "gradient_matching": "FROZEN",
                "poisoned_victim_training": "TRAIN_IF_SELECTED_VICTIM",
                "evaluation": "FROZEN",
                "graph_dependency": "Requires a validated dataset-specific graph."
            },
            "Attacker": {
                "research_role": [
                    "trigger generation according to the existing attacker protocol",
                    "separate attacker model, not a victim forecasting architecture"
                ],
                "checkpoint_training": "TRAIN_ONLY_IF_PLAN_EXPLICITLY_REQUIRES",
                "gradient_matching_checkpoint": "FROZEN_INFERENCE_BY_DEFAULT",
                "evaluation": "FROZEN_INFERENCE",
                "retraining_requires": [
                    "named experiment",
                    "dataset and split",
                    "seed",
                    "training configuration",
                    "checkpoint provenance",
                    "explicit plan justification"
                ]
            }
        },
        "dataset_policy": {
            "PEMS03": {
                "FEDformer": "APPLICABLE_SUBJECT_TO_PLAN_AND_CONFIG",
                "STGCN": "CONDITIONAL_VALIDATED_GRAPH_REQUIRED",
                "GraphWaveNet": "CONDITIONAL_VALIDATED_GRAPH_REQUIRED",
                "AGCRN": "CONDITIONAL_VALIDATED_GRAPH_REQUIRED"
            },
            "PEMS04": {
                "FEDformer": "APPLICABLE_SUBJECT_TO_PLAN_AND_CONFIG",
                "STGCN": "CONDITIONAL_VALIDATED_GRAPH_REQUIRED",
                "GraphWaveNet": "CONDITIONAL_VALIDATED_GRAPH_REQUIRED",
                "AGCRN": "CONDITIONAL_VALIDATED_GRAPH_REQUIRED"
            },
            "PEMS08": {
                "FEDformer": "APPLICABLE_SUBJECT_TO_PLAN_AND_CONFIG",
                "STGCN": "CONDITIONAL_VALIDATED_GRAPH_REQUIRED",
                "GraphWaveNet": "CONDITIONAL_VALIDATED_GRAPH_REQUIRED",
                "AGCRN": "CONDITIONAL_VALIDATED_GRAPH_REQUIRED"
            },
            "Weather": {
                "FEDformer": "APPLICABLE_SUBJECT_TO_PLAN_AND_CONFIG",
                "STGCN": "GRAPH_DEFINITION_AND_PLAN_CONFIRMATION_REQUIRED",
                "GraphWaveNet": "GRAPH_DEFINITION_AND_PLAN_CONFIRMATION_REQUIRED",
                "AGCRN": "GRAPH_DEFINITION_AND_PLAN_CONFIRMATION_REQUIRED"
            },
            "ETTm1": {
                "FEDformer": "APPLICABLE_SUBJECT_TO_PLAN_AND_CONFIG",
                "STGCN": "GRAPH_DEFINITION_AND_PLAN_CONFIRMATION_REQUIRED",
                "GraphWaveNet": "GRAPH_DEFINITION_AND_PLAN_CONFIRMATION_REQUIRED",
                "AGCRN": "GRAPH_DEFINITION_AND_PLAN_CONFIRMATION_REQUIRED"
            }
        },
        "gradient_matching_contract": {
            "victim_parameters": "FROZEN_NO_OPTIMIZER_STEP",
            "victim_buffers": "FROZEN_NO_MUTATION",
            "victim_mode": "EVAL_MODE_OR_EQUIVALENT_STATE_FREEZE",
            "attacker_checkpoint": "FROZEN_INFERENCE_BY_DEFAULT",
            "poison_delta": "OPTIMIZE_ONLY_AFTER_SEPARATE_AUTHORIZATION",
            "trigger_parameters": "CONDITIONAL_EXPLICIT_OBJECTIVE_REQUIRED",
            "clean_future_labels": "IMMUTABLE_IN_CLEAN_LABEL_BRANCH",
            "gradient_computation": (
                "Higher-order autograd through frozen victim parameters is "
                "allowed when required to differentiate the matching objective "
                "with respect to poison variables."
            )
        },
        "experiment_policy": [
            {
                "experiment_id": "EXP-CLEAN-BASELINE",
                "purpose": "Establish clean forecasting baselines.",
                "victim_training": "TRAIN",
                "surrogate_training": "TRAIN_IF_NEEDED_THEN_FREEZE",
                "attacker_checkpoint_training": "NOT_REQUIRED_UNLESS_PLAN_SAYS",
                "gradient_matching": "NOT_APPLICABLE",
                "poisoned_training": "NO",
                "status": "POLICY_DEFINED_CONFIGURATION_REQUIRED"
            },
            {
                "experiment_id": "EXP-GM-POISON-GENERATION",
                "purpose": "Generate poison variables using frozen victim/surrogate gradients.",
                "victim_training": "FROZEN",
                "surrogate_training": "FROZEN",
                "attacker_checkpoint_training": "FROZEN_INFERENCE_BY_DEFAULT",
                "gradient_matching": "OPTIMIZE_AUTHORIZED_POISON_VARIABLES_ONLY",
                "poisoned_training": "NO",
                "status": "BLOCKED_BY_GM03B12A_AUTHORIZATION_AND_PENDING_DECISIONS"
            },
            {
                "experiment_id": "ABL-1-FUNCTIONAL-VS-FIXED",
                "comparison": ["functional_operator", "fixed_pattern"],
                "victim_training": "TRAIN_SEPARATE_POISONED_VICTIM_PER_ARM",
                "surrogate_training": "FROZEN_DURING_GM",
                "attacker_checkpoint_training": "FROZEN_INFERENCE_BY_DEFAULT",
                "poisoned_training": "YES_AFTER_VALID_POISON_ARTIFACT",
                "status": "PROPOSED_IMPLEMENTATION_MAPPING_PLAN_CROSSWALK_REQUIRED"
            },
            {
                "experiment_id": "ABL-2-SPECTRAL-VS-AMPLITUDE",
                "comparison": ["spectral_loss", "amplitude_only"],
                "victim_training": "TRAIN_SEPARATE_POISONED_VICTIM_PER_ARM",
                "surrogate_training": "FROZEN_DURING_GM",
                "attacker_checkpoint_training": "FROZEN_INFERENCE_BY_DEFAULT",
                "poisoned_training": "YES_AFTER_VALID_POISON_ARTIFACT",
                "status": "PROPOSED_IMPLEMENTATION_MAPPING_PLAN_CROSSWALK_REQUIRED"
            },
            {
                "experiment_id": "ABL-3-CLEAN-VS-DIRTY-LABEL",
                "comparison": ["clean_label", "dirty_label"],
                "victim_training": "TRAIN_SEPARATE_POISONED_VICTIM_PER_ARM",
                "surrogate_training": "FROZEN_DURING_GM",
                "attacker_checkpoint_training": "FROZEN_INFERENCE_BY_DEFAULT",
                "poisoned_training": "YES_AFTER_VALID_POISON_ARTIFACT",
                "label_policy": {
                    "clean_label": "FUTURE_LABELS_UNCHANGED",
                    "dirty_label": "LABEL_MODIFICATION_ONLY_AS_CONTROLLED_ABLATION"
                },
                "status": "PROPOSED_IMPLEMENTATION_MAPPING_PLAN_CROSSWALK_REQUIRED"
            },
            {
                "experiment_id": "ABL-4-PROJECTION-ON-VS-OFF",
                "comparison": ["projection_on", "projection_off"],
                "victim_training": "TRAIN_SEPARATE_POISONED_VICTIM_PER_ARM",
                "surrogate_training": "FROZEN_DURING_GM",
                "attacker_checkpoint_training": "FROZEN_INFERENCE_BY_DEFAULT",
                "poisoned_training": "YES_AFTER_VALID_POISON_ARTIFACT",
                "status": "PROPOSED_IMPLEMENTATION_MAPPING_PLAN_CROSSWALK_REQUIRED"
            },
            {
                "experiment_id": "ABL-5-GRAPH-VS-RANDOM-SEED",
                "comparison": ["graph_seed", "random_seed"],
                "victim_training": "TRAIN_SEPARATE_POISONED_VICTIM_PER_ARM",
                "surrogate_training": "FROZEN_DURING_GM",
                "attacker_checkpoint_training": "FROZEN_INFERENCE_BY_DEFAULT",
                "poisoned_training": "YES_AFTER_VALID_POISON_ARTIFACT",
                "status": "BLOCKED_GRAPH_DEFINITION_AND_PLAN_CROSSWALK"
            },
            {
                "experiment_id": "ABL-6-ORTHOGONAL-VS-SHARED-TRIGGER",
                "comparison": ["orthogonal_basis", "shared_trigger"],
                "victim_training": "TRAIN_SEPARATE_POISONED_VICTIM_PER_ARM",
                "surrogate_training": "FROZEN_DURING_GM",
                "attacker_checkpoint_training": "FROZEN_INFERENCE_BY_DEFAULT",
                "poisoned_training": "YES_AFTER_VALID_POISON_ARTIFACT",
                "status": "PROPOSED_IMPLEMENTATION_MAPPING_PLAN_CROSSWALK_REQUIRED"
            },
            {
                "experiment_id": "EXP-BASELINES",
                "comparison": ["BackTime", "Random", "Inverse", "Manhattan", "Clean", "Dirty-label"],
                "victim_training": "FOLLOW_BASELINE_SPECIFIC_PROTOCOL",
                "surrogate_training": "FROZEN_IF_USED_FOR_GRADIENTS",
                "attacker_checkpoint_training": "ONLY_IF_BASELINE_REQUIRES",
                "status": "BASELINE_IMPLEMENTATION_AND_PLAN_CROSSWALK_REQUIRED"
            },
            {
                "experiment_id": "EXP-DEFENSES",
                "comparison": ["spectral_signatures", "activation_clustering", "fine_pruning", "trigger_inversion"],
                "victim_training": "FROZEN_DURING_DETECTION_AND_EVALUATION",
                "attacker_checkpoint_training": "NOT_REQUIRED_BY_DEFAULT",
                "defense_update": "CONDITIONAL_ONLY_IF_DEFENSE_ALGORITHM_REQUIRES",
                "status": "DEFENSE_SPECIFIC_PROTOCOL_REQUIRED"
            }
        ],
        "multi_seed_policy": {
            "minimum_random_seeds": 3,
            "requirement": "Report variance over at least three seeds.",
            "checkpoint_rule": (
                "Maintain separate clean initialization, poison artifact, "
                "poisoned checkpoint, and defense checkpoint for each "
                "dataset/model/experiment/seed."
            ),
            "exact_seed_values": "MUST_BE_DECLARED_IN_EXPERIMENT_CONFIG"
        },
        "checkpoint_policy": {
            "never_overwrite_clean_checkpoint": True,
            "separate_poisoned_checkpoint": True,
            "separate_defended_checkpoint": True,
            "record_sha256": True,
            "record_initialization_checkpoint_sha256": True,
            "record_dataset_and_split_fingerprint": True,
            "record_training_config_and_seed": True
        },
        "status_and_authorization": {
            "training_executed": False,
            "optimizer_executed": False,
            "checkpoints_modified": False,
            "source_data_modified": False,
            "prior_experiments_modified": False,
            "optimizer_authorized_by_register": bool(register.get("optimizer_authorized", False)),
            "freeze_ready_by_register": bool(register.get("freeze_ready", False)),
            "unresolved_decisions": unresolved,
            "additional_parameters_pending": additional_pending
        }
    }

    experiment_rows = []
    for exp in policy["experiment_policy"]:
        experiment_rows.append({
            "experiment_id": exp["experiment_id"],
            "purpose": exp.get("purpose", exp.get("comparison", "")),
            "victim_training": exp.get("victim_training", ""),
            "surrogate_training": exp.get("surrogate_training", ""),
            "attacker_checkpoint_training": exp.get("attacker_checkpoint_training", ""),
            "gradient_matching": exp.get("gradient_matching", ""),
            "poisoned_training": exp.get("poisoned_training", ""),
            "status": exp.get("status", "")
        })

    role_rows = []
    for model, role in policy["model_roles"].items():
        role_rows.append({
            "model": model,
            "research_role": "; ".join(role.get("research_role", [])),
            "clean_training": role.get("clean_training", ""),
            "gradient_matching": role.get("gradient_matching", ""),
            "poisoned_victim_training": role.get("poisoned_victim_training", ""),
            "evaluation": role.get("evaluation", ""),
            "graph_dependency": role.get("graph_dependency", "")
        })

    permission_rows = [
        {"phase": "clean_baseline_training", "victim_parameters": "TRAIN_IF_PLAN_REQUIRED",
         "victim_buffers": "UPDATE_AS_TRAINING_REQUIRES", "attacker_checkpoint": "NOT_REQUIRED_BY_DEFAULT",
         "poison_variables": "NOT_APPLICABLE", "permission": "CONDITIONAL_PLAN_REQUIRED"},
        {"phase": "gradient_matching", "victim_parameters": "FROZEN",
         "victim_buffers": "FROZEN", "attacker_checkpoint": "FROZEN_INFERENCE_BY_DEFAULT",
         "poison_variables": "OPTIMIZE_ONLY_IF_AUTHORIZED", "permission": "BLOCKED_PENDING_REGISTER"},
        {"phase": "poisoned_victim_training", "victim_parameters": "TRAIN",
         "victim_buffers": "UPDATE_AS_TRAINING_REQUIRES", "attacker_checkpoint": "FROZEN",
         "poison_variables": "FROZEN_ARTIFACT", "permission": "AFTER_VALID_POISON_ARTIFACT"},
        {"phase": "evaluation", "victim_parameters": "FROZEN",
         "victim_buffers": "FROZEN", "attacker_checkpoint": "FROZEN_INFERENCE",
         "poison_variables": "FROZEN_ARTIFACT", "permission": "EVALUATION_ONLY"},
        {"phase": "defense_fine_tuning", "victim_parameters": "CONDITIONAL_TRAIN",
         "victim_buffers": "CONDITIONAL_UPDATE", "attacker_checkpoint": "NOT_REQUIRED_BY_DEFAULT",
         "poison_variables": "NOT_APPLICABLE", "permission": "DEFENSE_ALGORITHM_AND_PLAN_REQUIRED"},
    ]

    invariants = {
        "experiment": "GM03B13A",
        "invariants": [
            {"id": "TP01", "name": "victim_parameter_freeze_during_gm",
             "assertion": "Every victim parameter tensor is bitwise unchanged across GM.",
             "verification": "SHA256 or exact tensor comparison of state_dict parameters."},
            {"id": "TP02", "name": "victim_buffer_freeze_during_gm",
             "assertion": "Every victim buffer is bitwise unchanged across GM.",
             "verification": "Exact comparison of state_dict buffers before/after."},
            {"id": "TP03", "name": "no_victim_optimizer_step_during_gm",
             "assertion": "No victim optimizer step occurs during GM.",
             "verification": "Optimizer ownership audit and step counter."},
            {"id": "TP04", "name": "attacker_checkpoint_frozen_by_default",
             "assertion": "Attacker checkpoint weights remain unchanged during trigger inference and GM unless a separately approved training experiment says otherwise.",
             "verification": "Checkpoint hash and state_dict comparison."},
            {"id": "TP05", "name": "poison_variables_are_separate",
             "assertion": "Delta/trigger optimization variables are not conflated with victim or attacker checkpoint parameters.",
             "verification": "Explicit parameter-group and optimizer ownership manifest."},
            {"id": "TP06", "name": "clean_label_invariance",
             "assertion": "Clean-label branch preserves every future training label.",
             "verification": "Exact tensor comparison and label fingerprint."},
            {"id": "TP07", "name": "checkpoint_non_overwrite",
             "assertion": "Clean initialization checkpoints are never overwritten by poisoned or defended checkpoints.",
             "verification": "Distinct paths and SHA256 manifest."},
            {"id": "TP08", "name": "evaluation_is_frozen",
             "assertion": "No model parameter or buffer changes during evaluation.",
             "verification": "Before/after state_dict comparison."},
            {"id": "TP09", "name": "defense_updates_are_conditional",
             "assertion": "Fine-tuning is performed only if the selected defense algorithm requires it and the experiment protocol allows it.",
             "verification": "Defense configuration and training log."},
            {"id": "TP10", "name": "pending_decisions_not_promoted",
             "assertion": "D04-D06 and pending additional parameters remain unresolved.",
             "verification": "Decision-register reconciliation."},
            {"id": "TP11", "name": "three_seed_minimum",
             "assertion": "Final reported experiments include at least three random seeds.",
             "verification": "Experiment registry seed coverage."},
            {"id": "TP12", "name": "graph_validity_before_gnn",
             "assertion": "A graph model is run only with a validated graph definition for that dataset.",
             "verification": "Graph artifact provenance and structural validation."}
        ],
        "execution_status": "SPECIFIED_NOT_EXECUTED"
    }

    dependencies = {
        "experiment": "GM03B13A",
        "source_decision_register": REGISTER_PATH.relative_to(ROOT).as_posix(),
        "source_decision_register_sha256": sha256_file(REGISTER_PATH),
        "plan_audit_path": (
            PLAN_AUDIT_PATH.relative_to(ROOT).as_posix()
            if PLAN_AUDIT_PATH.is_file() else None
        ),
        "plan_audit_sha256": (
            sha256_file(PLAN_AUDIT_PATH) if PLAN_AUDIT_PATH.is_file() else None
        ),
        "approved": {
            "D01": decisions["D01"].get("decision_status"),
            "D02": decisions["D02"].get("decision_status"),
            "D03": decisions["D03"].get("decision_status"),
            "N01": register.get("notation_resolutions", {}).get("N01", {}).get("status"),
            "N02": register.get("notation_resolutions", {}).get("N02", {}).get("status"),
            "N03": register.get("notation_resolutions", {}).get("N03", {}).get("status")
        },
        "pending": {
            "decisions": unresolved,
            "additional_parameters": additional_pending
        },
        "explicit_non_authorizations": [
            "No optimizer authorization is inferred.",
            "No clean or poisoned victim training is launched by this specification generator.",
            "No attacker retraining is authorized by the full-protocol selection alone.",
            "No graph definition is inferred for Weather or ETTm1.",
            "No exact hyperparameters, checkpoint mappings, or seed values are invented."
        ],
        "checkpoint_inventory": checkpoints,
        "training_script_inventory": training_scripts,
        "interpretation_limits": [
            "A discovered script is not proof that its training protocol is correct or complete.",
            "A discovered checkpoint is not proof of dataset/seed coverage.",
            "A model role in the proposed matrix is not proof that its implementation exists.",
            "The six ablation mappings require an explicit plan-to-experiment crosswalk before execution."
        ]
    }

    report = {
        "experiment": "GM03B13A",
        "status": "PASS_POLICY_ARTIFACTS_CREATED_PENDING_PLAN_CROSSWALK",
        "scope": "Read-only training policy specification",
        "checks": {
            "decision_register_loaded": True,
            "D01_D06_present": True,
            "pending_decisions_preserved": unresolved == ["D04", "D05", "D06"],
            "additional_pending_parameters_preserved": True,
            "model_roles_defined": len(policy["model_roles"]) == 5,
            "experiment_policy_defined": len(policy["experiment_policy"]) >= 10,
            "training_permissions_defined": len(permission_rows) == 5,
            "invariants_defined": len(invariants["invariants"]) == 12,
            "checkpoint_inventory_collected": True,
            "training_script_inventory_collected": True,
            "no_training_executed": True,
            "no_optimizer_executed": True,
            "no_checkpoint_modified": True,
            "no_source_data_modified": True,
            "no_prior_experiment_modified": True
        },
        "authorization": {
            "optimizer_authorized": bool(register.get("optimizer_authorized", False)),
            "freeze_ready": bool(register.get("freeze_ready", False)),
            "training_executed": False,
            "attacker_retraining_authorized": False
        },
        "unresolved_decisions": unresolved,
        "additional_parameters_pending": additional_pending,
        "limitations": [
            "This is a policy specification, not proof of implementation completeness.",
            "The Research Plan crosswalk for every experiment arm remains to be validated.",
            "Dataset/model/seed-specific training hyperparameters remain to be specified.",
            "Graph model applicability requires validated dataset-specific graph artifacts."
        ],
        "created_at_utc": datetime.now(timezone.utc).isoformat()
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    write_json(OUTPUT_DIR / "training_policy.json", policy)
    write_csv(
        OUTPUT_DIR / "experiment_training_matrix.csv",
        experiment_rows,
        ["experiment_id", "purpose", "victim_training", "surrogate_training",
         "attacker_checkpoint_training", "gradient_matching", "poisoned_training", "status"]
    )
    write_csv(
        OUTPUT_DIR / "model_role_matrix.csv",
        role_rows,
        ["model", "research_role", "clean_training", "gradient_matching",
         "poisoned_victim_training", "evaluation", "graph_dependency"]
    )
    write_csv(
        OUTPUT_DIR / "training_permission_matrix.csv",
        permission_rows,
        ["phase", "victim_parameters", "victim_buffers", "attacker_checkpoint",
         "poison_variables", "permission"]
    )
    write_json(OUTPUT_DIR / "invariants.json", invariants)
    write_json(OUTPUT_DIR / "decision_dependencies.json", dependencies)
    write_json(OUTPUT_DIR / "report.json", report)

    manifest = {}
    for p in sorted(OUTPUT_DIR.iterdir()):
        if p.is_file() and p.name != "sha256_manifest.json":
            manifest[p.name] = sha256_file(p)
    write_json(OUTPUT_DIR / "sha256_manifest.json", {
        "experiment": "GM03B13A",
        "files": manifest,
        "created_at_utc": datetime.now(timezone.utc).isoformat()
    })

    print("=" * 76)
    print("PAPER A — GM-03B-13A TRAINING POLICY SPECIFICATION")
    print("=" * 76)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\nOUTPUT:", OUTPUT_DIR.relative_to(ROOT))
    print("\nNo model training, optimizer execution, or checkpoint modification occurred.")

if __name__ == "__main__":
    main()
