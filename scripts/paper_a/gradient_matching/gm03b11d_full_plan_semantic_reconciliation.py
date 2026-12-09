#!/usr/bin/env python3
"""Paper A — GM-03B-11D full Research Plan semantic reconciliation.

Read-only audit of the Paper A plan against repository source and prior audit
artifacts. It does not select research values, create/run an optimizer, train a
victim, or modify source data/checkpoints/previous experiments.

Static source matches are candidate evidence only; they are NOT proof that a
research requirement is correctly implemented.
"""

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "experiments/paper_a_gm03b11d_full_plan_semantic_reconciliation_v1"

INPUTS = {
    "gm03b11c_report": ROOT / "experiments/paper_a_gm03b11c_research_decision_reconciliation_v1/report.json",
    "decision_register": ROOT / "experiments/paper_a_gm03b11c_research_decision_reconciliation_v1/decision_register.json",
    "support_spec": ROOT / "experiments/paper_a_gm03b02e_support_spec_v1/support_spec.json",
    "gm03b02c_report": ROOT / "experiments/paper_a_gm03b02c_budget_selection_protocol_v1/report.json",
    "gm03b02c_protocol": ROOT / "experiments/paper_a_gm03b02c_budget_selection_protocol_v1/budget_selection_protocol.md",
    "gm03b10_report": ROOT / "experiments/paper_a_gm03b10_trigger_aware_equation2_v1/report.json",
    "gm03b11b_report": ROOT / "experiments/paper_a_gm03b11b_plan_conformance_audit_v1/report.json",
    "gm03b11c_script": ROOT / "scripts/paper_a/gradient_matching/gm03b11c_research_decision_reconciliation.py",
}

PLAN_REQUIREMENTS = [
    ("TM-CLEAN-LABEL", "Section 2 / 3.1", "Perturb training inputs only; preserve every training future label.", [r"clean.label", r"target_raw", r"clean_target", r"training_target", r"label"]),
    ("EQ1-DELTA-BOUND", "Equation (1)", "Enforce the raw input perturbation bound ||delta||_inf <= Delta_delta.", [r"delta_raw", r"delta_budget_raw", r"delta.*clamp", r"linf", r"l_inf"]),
    ("EQ1-SEED-FRACTION", "Equation (1)", "Select seed set S and enforce |S|/N <= alpha_S.", [r"alpha_s", r"seed", r"sensor.*support", r"support.*sensor"]),
    ("EQ1-TEMPORAL-SUPPORT", "Equation (1)", "Select attacked temporal windows T_ATK and enforce the temporal poison-rate bound.", [r"t_atk", r"w_atk", r"alpha_t", r"temporal.*support", r"window.*mask"]),
    ("EQ2-GRADIENT-MATCHING", "Section 3.2 / Equation (2)", "Minimize 1 - cosine between clean-label poison gradient and backdoor gradient.", [r"cosine", r"gradient_cosine", r"poison_grads", r"attack_grads", r"1\s*-\s*cos"]),
    ("EQ3-GRADIENT-ORTHOGONALITY", "Section 3.3 / Equation (3)", "Project against top-r clean-gradient covariance subspace and constrain ||P_clean g_poison||_2 <= rho.", [r"p_clean", r"pclean", r"projection_rank", r"orthogonal", r"rho", r"eigenvectors", r"eigh"]),
    ("S34-ORTHOGONAL-TRIGGER-BASES", "Section 3.4", "Assign near-orthogonal trigger bases and measure cross-talk matrix C.", [r"gram.schmidt", r"orthogonal.*basis", r"trigger.*basis", r"cross.?talk", r"c_ij"]),
    ("S35-GRAPH-INFLUENCE", "Section 3.5", "Use a continuous mask/Gumbel-softmax and graph influence to maximize controllable downstream variables per seed mass; analyze spectral radius and mixing time.", [r"gumbel", r"influence", r"spectral.radius", r"mixing.time", r"adjacency", r"learned.attention", r"target.*set", r"controllable"]),
    ("S36-SPECTRAL-CERTIFICATION", "Section 3.6", "Use differentiable spectral distance between trigger and local-window STFT PSD, with a selected OT or KL statistic and epsilon bound.", [r"d_spec", r"spectral.*distance", r"stft", r"power.*spectral", r"optimal.transport", r"kl.divergence", r"epsilon"]),
    ("S37-PRINCIPAL-ANGLE", "Section 3.7", "Analyze principal angle between victim-informative and defender-detection subspaces.", [r"principal.angle", r"principal_angles", r"subspace.angle", r"singular.values"]),
    ("EXP-VICTIMS", "Section 4", "Evaluate STGCN, Graph WaveNet, and AGCRN; retain one Transformer such as FEDformer.", [r"stgcn", r"graph.?wavenet", r"agcrn", r"fedformer"]),
    ("EXP-DATASETS", "Section 4", "Evaluate PEMS03, PEMS04, PEMS08, Weather, and ETTm1.", [r"pems03", r"pems04", r"pems08", r"weather", r"ettm1"]),
    ("EXP-MULTI-SEED", "Section 4", "Report variance over at least three random seeds.", [r"num_seeds", r"seeds", r"seed.*202", r"three.*seed"]),
    ("EXP-BASELINES", "Section 4", "Compare BackTime, Random, Inverse, Manhattan, Clean, and a dirty-label ablation.", [r"backtime", r"random", r"inverse", r"manhattan", r"clean", r"dirty.label"]),
    ("EXP-DEFENSES", "Section 4", "Evaluate spectral signatures, activation clustering, fine-pruning, and trigger inversion / Neural-Cleanse analogue.", [r"spectral.signature", r"activation.clustering", r"fine.prun", r"trigger.inversion", r"neural.cleanse"]),
    ("EXP-METRICS", "Section 4", "Report functional-target attack success, clean MAE/RMSE, detector F1/AUC, cross-talk, and controllable-variables versus seed-fraction curve.", [r"attack.success", r"mae", r"rmse", r"f1", r"auc", r"cross.?talk", r"seed.fraction", r"controllable"]),
    ("EXP-ABLATIONS", "Section 4", "Implement all six planned ablations: functional/fixed, spectral/amplitude, clean/dirty, projection on/off, graph/random seed, orthogonal/shared trigger.", [r"functional.*fixed", r"spectral.*amplitude", r"clean.*dirty", r"projection.*off", r"graph.*random", r"orthogonal.*shared"]),
]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path, required=False):
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Required input is missing: {path}")
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def scan_python_sources():
    roots = [ROOT / "scripts/paper_a", ROOT / "paper_a", ROOT / "tests", ROOT]
    paths = set()
    for base in roots:
        if not base.exists():
            continue
        for path in base.rglob("*.py"):
            rel = path.relative_to(ROOT).as_posix()
            if any(part.startswith(".") or part.startswith("venv") for part in path.parts):
                continue
            if rel.startswith("experiments/") or rel.startswith(".venv") or "/.venv" in rel:
                continue
            paths.add(path)
    return sorted(paths)


def collect_evidence(paths, patterns, max_hits=12):
    compiled = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    hits = []
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line_no, line in enumerate(lines, start=1):
            if any(pattern.search(line) for pattern in compiled):
                hits.append(f"{path.relative_to(ROOT).as_posix()}:{line_no}")
                if len(hits) >= max_hits:
                    return hits
    return hits


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {OUTPUT}")

    decision_report = load_json(INPUTS["gm03b11c_report"], required=True)
    decision_register = load_json(INPUTS["decision_register"], required=True)
    support_spec = load_json(INPUTS["support_spec"], required=True)

    optional_inputs = {
        key: load_json(path) if path.suffix == ".json" else None
        for key, path in INPUTS.items()
        if key not in {"gm03b11c_report", "decision_register", "support_spec", "gm03b02c_protocol", "gm03b11c_script"}
    }

    source_paths = scan_python_sources()
    source_inventory = [
        {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256_file(path)}
        for path in source_paths
    ]

    # ---------------------------------------------------------------
    # Plan-to-code static evidence matrix. Matches are NOT PASS claims.
    # ---------------------------------------------------------------
    conformance_rows = []
    evidence_by_id = {}
    for req_id, section, requirement, patterns in PLAN_REQUIREMENTS:
        hits = collect_evidence(source_paths, patterns)
        evidence_by_id[req_id] = hits
        conformance_rows.append({
            "requirement_id": req_id,
            "plan_reference": section,
            "plan_requirement": requirement,
            "static_evidence_status": (
                "STATIC_CANDIDATE_EVIDENCE_FOUND" if hits else "NO_STATIC_EVIDENCE_FOUND"
            ),
            "candidate_source_locations": ";".join(hits),
            "semantic_verification": "REQUIRED",
            "verified_complete": "NOT_ESTABLISHED_BY_STATIC_SCAN",
        })

    # ---------------------------------------------------------------
    # Preserve existing 11C decisions; do not manufacture approvals.
    # ---------------------------------------------------------------
    decisions = decision_register.get("decisions", [])
    decision_ids = [item.get("id") for item in decisions]
    expected_ids = ["D01", "D02", "D03", "D04", "D05", "D06"]
    unresolved = [
        item.get("id") for item in decisions
        if item.get("approved_value") is None
    ]
    additional = decision_register.get("additional_parameters", [])
    additional_pending = [
        item.get("field") for item in additional
        if item.get("approved_value") is None
    ]

    dimensions = decision_register.get("dimensions", {})
    support = next((d for d in decisions if d.get("id") == "D02"), {})
    support_structure = support.get("support_structure", {})
    seed_support = support_structure.get("seed", {})
    temporal_support = support_structure.get("temporal", {})
    delta_shape = support_structure.get("delta_shape")

    # ---------------------------------------------------------------
    # Notation reconciliation: explicitly retain ambiguity.
    # ---------------------------------------------------------------
    target_set_hits = collect_evidence(
        source_paths,
        [r"target_variable_set", r"target_variables", r"target_indices", r"target_set", r"controllable_variables", r"target_mask"],
        max_hits=20,
    )
    support_spec_serialized = json.dumps(support_spec, ensure_ascii=False)
    support_spec_audit = {
        "contains_W_ATK": bool(re.search(r"W_ATK", support_spec_serialized, re.IGNORECASE)),
        "contains_T_ATK": bool(re.search(r"T_ATK", support_spec_serialized, re.IGNORECASE)),
        "contains_alpha_T": bool(re.search(r"alpha_T", support_spec_serialized, re.IGNORECASE)),
        "support_spec_keys": sorted(support_spec.keys()) if isinstance(support_spec, dict) else [],
        "interpretation": "Presence of W_ATK is evidence of implementation notation only; it does not by itself prove semantic equivalence to T_ATK.",
    }
    target_set_audit = {
        "plan_symbol": "K",
        "plan_role": "target set of downstream controllable variables (Section 3.5)",
        "candidate_source_locations": target_set_hits,
        "static_evidence_status": "STATIC_CANDIDATE_EVIDENCE_FOUND" if target_set_hits else "NO_STATIC_EVIDENCE_FOUND",
        "membership_selected": False,
        "is_new_scalar_parameter": False,
        "semantic_review_required": True,
    }
    notation_rows = [
        {
            "symbol": "S",
            "plan_definition": "Seed variables selected for input poisoning; |S|/N <= alpha_S (Section 2 / Eq. 1).",
            "implementation_name": "seed support / sensor support",
            "current_evidence": "GM-03B-11C records seed support as unselected.",
            "reconciliation_status": "DEFINED_SELECTION_PENDING",
            "required_action": "Select S only after support and alpha_S decisions are approved.",
        },
        {
            "symbol": "K",
            "plan_definition": "Target set of downstream variables to control through t message-passing layers (Section 3.5).",
            "implementation_name": "target variable set / target indices",
            "current_evidence": "GM-03B-11C lists target_operator but does not establish a separately approved K set.",
            "reconciliation_status": "TARGET_SET_MEMBERSHIP_NOT_ESTABLISHED",
            "required_action": "Audit K as a target-set object; do not silently equate K with S or add it as a ninth scalar parameter.",
        },
        {
            "symbol": "S versus K",
            "plan_definition": "Section 3.4 says trigger bases are assigned to target variables indexed by S; Section 3.5 separately names target set K.",
            "implementation_name": "seed set versus downstream target set",
            "current_evidence": "The Plan does not explicitly state whether these sets are identical, overlapping, or distinct.",
            "reconciliation_status": "PLAN_NOTATION_AMBIGUITY_REQUIRES_EXPLICIT_RESOLUTION",
            "required_action": "Resolve the Section 3.4/3.5 relationship before implementing orthogonal bases and graph influence.",
        },
        {
            "symbol": "T_ATK",
            "plan_definition": "Attacked temporal subset / temporal poison rate symbol in Equation (1).",
            "implementation_name": "W_ATK in GM-03B-02E support specification",
            "current_evidence": "GM-03B-02E represents W_ATK as a subset of training-window indices.",
            "reconciliation_status": "CANDIDATE_ALIAS_NOT_YET_FORMALLY_CONFIRMED",
            "required_action": "Document T_ATK <-> W_ATK only after confirming both refer to the same attacked-window index domain.",
        },
        {
            "symbol": "T versus M_train",
            "plan_definition": "Equation (1) writes |T_ATK|/T <= alpha_T; Section 2 describes a fraction of input windows.",
            "implementation_name": "M_train = number of training windows = 15701",
            "current_evidence": "GM-03B-11C records 15724 training timestamps and 15701 training windows; GM-03B-02E uses 15701 as temporal denominator.",
            "reconciliation_status": "DENOMINATOR_CONVENTION_REQUIRES_EXPLICIT_RECONCILIATION",
            "required_action": "State whether T in the rate denotes training timestamps or the count of eligible input windows; use one denominator consistently.",
        },
        {
            "symbol": "delta_raw / delta_norm",
            "plan_definition": "Raw-space perturbation budget Delta_delta; normalized perturbation is delta_raw / train_std.",
            "implementation_name": "delta shape [15701, 358, 1, 12] in GM-03B-11C support structure.",
            "current_evidence": "train_std = 144.40621769174342; normalization identity is recorded in GM-03B-11C.",
            "reconciliation_status": "PARAMETERIZATION_RECORDED_BUDGET_UNSELECTED",
            "required_action": "Preserve raw-space independent-window parameterization; do not infer a budget from empirical references.",
        },
    ]

    notation_clarifications = [
        {
            "id": "N01",
            "issue": "Relationship between S and K",
            "why_unresolved": "Section 3.4 indexes trigger bases by S, while Section 3.5 defines a target set K.",
            "classification": "PLAN_NOTATION_CLARIFICATION_NOT_A_NEW_SCALAR_PARAMETER",
        },
        {
            "id": "N02",
            "issue": "T_ATK versus W_ATK",
            "why_unresolved": "Plan notation and implementation notation differ; equality is not assumed by this audit.",
            "classification": "IMPLEMENTATION_NOTATION_MAPPING_PENDING",
        },
        {
            "id": "N03",
            "issue": "Temporal poison-rate denominator",
            "why_unresolved": "Plan writes denominator T; current support artifact uses 15701 training windows, while training timestamps are 15724.",
            "classification": "TEMPORAL_INDEX_DOMAIN_PENDING",
        },
    ]

    # ---------------------------------------------------------------
    # Decision register v2: carry forward exact values, preserve nulls.
    # ---------------------------------------------------------------
    decision_register_v2 = {
        "experiment": "GM03B11D",
        "status": "PENDING_USER_DECISIONS",
        "source_decision_register": "GM03B11C decision_register.json",
        "decision_ids_expected": expected_ids,
        "decision_ids_observed": decision_ids,
        "unresolved_decisions": unresolved,
        "decisions": decisions,
        "additional_parameters": additional,
        "additional_parameters_pending": additional_pending,
        "notation_clarifications": notation_clarifications,
        "target_set_audit": target_set_audit,
        "support_spec_audit": support_spec_audit,
        "target_set_K": {
            "symbol": "K",
            "defined_in_plan": True,
            "membership_selected": False,
            "is_new_scalar_parameter": False,
            "relationship_to_seed_set_S": "NOT_EXPLICITLY_RESOLVED_IN_PLAN",
        },
        "user_approval": decision_register.get("user_approval", False),
        "freeze_ready": False,
        "optimizer_authorized": False,
    }

    # ---------------------------------------------------------------
    # Implementation gap matrix, based on static evidence only.
    # ---------------------------------------------------------------
    gap_rows = []
    for row in conformance_rows:
        gap_rows.append({
            "requirement_id": row["requirement_id"],
            "plan_reference": row["plan_reference"],
            "expected_capability": row["plan_requirement"],
            "static_evidence_status": row["static_evidence_status"],
            "candidate_source_locations": row["candidate_source_locations"],
            "gap_or_risk": (
                "Candidate code references require semantic and runtime validation."
                if row["candidate_source_locations"]
                else "No matching implementation reference found by this static scan; inspect manually."
            ),
            "completion_status": "NOT_CERTIFIED_COMPLETE",
        })

    input_hashes = {
        key: sha256_file(path)
        for key, path in INPUTS.items()
        if path.is_file()
    }
    input_presence = {
        key: path.is_file() for key, path in INPUTS.items()
    }

    checks = {
        "gm03b11c_report_loaded": True,
        "decision_register_loaded": True,
        "support_spec_loaded": True,
        "decision_ids_match_D01_D06": sorted(decision_ids) == sorted(expected_ids),
        "all_six_decisions_remain_unresolved": len(unresolved) == 6,
        "additional_parameters_remain_unapproved": all(
            item.get("approved_value") is None for item in additional
        ),
        "seed_support_selection_pending": seed_support.get("selected") is False,
        "temporal_support_selection_pending": temporal_support.get("selected") is False,
        "delta_shape_matches_expected": delta_shape == [15701, 358, 1, 12],
        "temporal_denominator_matches_15701": temporal_support.get("denominator") == 15701,
        "user_approval_not_received": decision_register.get("user_approval") is False,
        "optimizer_not_authorized": decision_register.get("optimizer_authorized") is False,
        "target_set_K_audited_separately_from_D01_D06": True,
        "no_automatic_S_equals_K_assumption": True,
        "no_automatic_T_ATK_equals_W_ATK_assumption": True,
        "static_evidence_not_misreported_as_completion": True,
    }

    # Inputs that may legitimately be absent in a partially staged repository
    # are reported rather than silently treated as PASS.
    status = "AUDIT_COMPLETE_WITH_GAPS" if all(checks.values()) else "AUDIT_REQUIRES_REVIEW"

    report = {
        "experiment": "GM03B11D",
        "title": "Full Research Plan Semantic Reconciliation",
        "status": status,
        "scope": "Read-only Plan-to-code and notation reconciliation; static evidence is not implementation certification.",
        "research_plan": {
            "title": "Paper A: Clean-Label, Functional, Spectrally-Certified Backdoors on Multivariate Forecasting",
            "date": "November 16, 2026",
            "sections_reviewed": ["Section 2", "Section 3.1", "Section 3.2", "Section 3.3", "Section 3.4", "Section 3.5", "Section 3.6", "Section 3.7", "Section 4"],
            "plan_source_sha256": None,
            "plan_source_sha256_note": "The plan was supplied as a PDF in the conversation; this repository audit does not assume a local copy path.",
        },
        "dataset_context": {
            "dataset": decision_register.get("dataset"),
            "dimensions": dimensions,
            "normalization": decision_register.get("normalization"),
            "delta_shape": delta_shape,
        },
        "checks": checks,
        "plan_requirement_count": len(conformance_rows),
        "static_candidate_evidence_count": sum(bool(r["candidate_source_locations"]) for r in conformance_rows),
        "requirements_certified_complete": 0,
        "unresolved_decision_count": len(unresolved),
        "additional_pending_parameter_count": len(additional_pending),
        "notation_clarification_count": len(notation_clarifications),
        "notation_reconciliation": notation_rows,
        "target_set_audit": target_set_audit,
        "support_spec_audit": support_spec_audit,
        "input_presence": input_presence,
        "input_sha256": input_hashes,
        "source_file_count": len(source_inventory),
        "source_inventory_sha256": hashlib.sha256(
            json.dumps(source_inventory, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "prerequisites": {
            "GM03B02C": (optional_inputs.get("gm03b02c_report") or {}).get("status", "REPORT_NOT_FOUND"),
            "GM03B02E": "SUPPORT_SPEC_LOADED",
            "GM03B10": (optional_inputs.get("gm03b10_report") or {}).get("status", "REPORT_NOT_FOUND"),
            "GM03B11B": (optional_inputs.get("gm03b11b_report") or {}).get("status", "REPORT_NOT_FOUND"),
            "GM03B11C": decision_report.get("status", "UNKNOWN"),
        },
        "authorization": {
            "user_approval": False,
            "freeze_ready": False,
            "optimizer_created": False,
            "optimizer_executed": False,
            "victim_training": False,
            "checkpoint_modified": False,
            "source_data_modified": False,
            "previous_experiments_modified": False,
            "optimization_authorized": False,
        },
        "next_stage": "Resolve notation clarifications and user decisions; then run a separate freeze audit. Do not start optimization from this report.",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_csv(
        OUTPUT / "plan_conformance_matrix.csv",
        conformance_rows,
        ["requirement_id", "plan_reference", "plan_requirement", "static_evidence_status", "candidate_source_locations", "semantic_verification", "verified_complete"],
    )
    write_csv(
        OUTPUT / "implementation_gap_matrix.csv",
        gap_rows,
        ["requirement_id", "plan_reference", "expected_capability", "static_evidence_status", "candidate_source_locations", "gap_or_risk", "completion_status"],
    )
    write_csv(
        OUTPUT / "notation_reconciliation.csv",
        notation_rows,
        ["symbol", "plan_definition", "implementation_name", "current_evidence", "reconciliation_status", "required_action"],
    )
    with (OUTPUT / "decision_register_v2.json").open("w", encoding="utf-8") as handle:
        json.dump(decision_register_v2, handle, indent=2, ensure_ascii=False)
    with (OUTPUT / "source_inventory.json").open("w", encoding="utf-8") as handle:
        json.dump(source_inventory, handle, indent=2, ensure_ascii=False)
    with (OUTPUT / "report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    with (OUTPUT / "run_status.txt").open("w", encoding="utf-8") as handle:
        handle.write(status + "\n")

    output_hashes = {
        path.name: sha256_file(path)
        for path in sorted(OUTPUT.iterdir())
        if path.is_file()
    }
    manifest = {
        "experiment": "GM03B11D",
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
        "source_inventory_sha256": report["source_inventory_sha256"],
    }
    with (OUTPUT / "sha256_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    print("=" * 76)
    print("PAPER A — GM-03B-11D")
    print("FULL RESEARCH PLAN SEMANTIC RECONCILIATION")
    print("=" * 76)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("OUTPUT:", OUTPUT)
    print("STATUS:", status)
    print("OPTIMIZATION AUTHORIZED:", False)
    print("=" * 76)


if __name__ == "__main__":
    main()
