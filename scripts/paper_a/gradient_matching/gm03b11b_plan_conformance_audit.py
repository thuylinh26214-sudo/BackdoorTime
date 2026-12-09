import ast
import hashlib
import json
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

B01R_SOURCE = ROOT / (
    "scripts/paper_a/gradient_matching/"
    "gm03b01r_raw_delta_optimization.py"
)
GM10_SOURCE = ROOT / (
    "scripts/paper_a/gradient_matching/"
    "gm03b10_trigger_aware_equation2.py"
)

OUTPUT = ROOT / (
    "experiments/paper_a_gm03b11b_plan_conformance_audit_v1"
)

checks = {}
blockers = []
gaps = []
failures = []


def record(name, status, detail):
    checks[name] = {
        "status": status,
        "detail": detail
    }
    if status == "BLOCKED":
        blockers.append(name)
    elif status == "GAP":
        gaps.append(name)
    elif status == "FAIL":
        failures.append(name)


def load_json(path, name):
    if not path.is_file():
        record(name, "FAIL", f"Missing: {path}")
        return None

    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        record(name, "FAIL", str(exc))
        return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)
    return h.hexdigest()


print("=" * 76)
print("PAPER A — GM-03B-11B")
print("PLAN-TO-CODE CONFORMANCE AUDIT")
print("=" * 76)


# ============================================================
# A. BUDGET DECISION ARTIFACTS
# ============================================================

budget = load_json(GM02C / "report.json", "gm02c_report")
decision = load_json(
    GM02C / "budget_selection_decision_template.json",
    "gm02c_decision_template"
)

if budget is not None:
    requirements = budget.get("decision_requirements", [])

    unresolved = [
        x.get("id")
        for x in requirements
        if x.get("status") == "REQUIRES_DECISION"
    ]

    record(
        "gm02c_protocol",
        "PASS" if budget.get("status") == "PASS" else "FAIL",
        {
            "status": budget.get("status"),
            "reference_count": budget.get("reference_count"),
            "unresolved_decisions": unresolved
        }
    )

    selected = budget.get("budget_selected") is True
    record(
        "delta_budget_selection",
        "PASS" if selected else "BLOCKED",
        {
            "selected": selected,
            "delta_budget_raw": budget.get("delta_budget_raw"),
            "delta_budget_normalized":
                budget.get("delta_budget_normalized")
        }
    )

if decision is not None:
    fields = [
        "alpha_S",
        "alpha_T",
        "delta_budget_raw",
        "delta_budget_normalized",
        "spectral_budget_epsilon",
        "trigger_amplitude_delta",
        "nonnegative_domain_constraint",
        "perturbation_support",
        "distortion_acceptance_criterion",
        "budget_selection_rule"
    ]

    unresolved_fields = [
        key for key in fields
        if decision.get(key) is None
    ]

    record(
        "decision_template_completeness",
        "PASS" if not unresolved_fields else "BLOCKED",
        {
            "unresolved_fields": unresolved_fields,
            "user_approval": decision.get("user_approval"),
            "optimizer_authorized":
                decision.get("optimizer_authorized")
        }
    )


# ============================================================
# B. WINDOW-LEVEL SUPPORT SPECIFICATION
# ============================================================

support = load_json(GM02E / "support_spec.json", "gm02e_spec")
support_report = load_json(
    GM02E / "report.json", "gm02e_report"
)
support_validation = load_json(
    GM02E / "support_validation.json",
    "gm02e_validation"
)

if support is not None:
    dimensions = support.get("dimensions", {})
    seed = support.get("seed_variable_support", {})
    temporal = support.get("temporal_window_support", {})
    delta = support.get("delta_parameterization", {})
    normalization = support.get("normalization", {})
    labels = support.get("label_policy", {})
    overlap = support.get("overlap_policy", {})

    record(
        "dataset_dimensions",
        "PASS" if (
            dimensions.get("sensors") == 358
            and dimensions.get("training_windows") == 15701
            and dimensions.get("input_length") == 12
            and dimensions.get("future_length") == 12
        ) else "FAIL",
        dimensions
    )

    expected_shape = [15701, 358, 1, 12]

    record(
        "full_window_delta_parameterization",
        "PASS" if (
            delta.get("shape") == expected_shape
            and delta.get("space") == "raw_data_space"
            and delta.get("independent_per_window") is True
        ) else "FAIL",
        delta
    )

    record(
        "seed_and_temporal_support_definitions",
        "PASS" if (
            seed.get("symbol") == "S"
            and temporal.get("symbol") == "W_ATK"
            and seed.get("selected") is False
            and temporal.get("selected") is False
        ) else "FAIL",
        {
            "seed": seed,
            "temporal": temporal
        }
    )

    record(
        "normalization_mapping",
        "PASS" if (
            abs(
                normalization.get("std_raw", 0)
                - 144.40621769174342
            ) < 1e-8
            and normalization.get("raw_to_normalized")
                == "delta_norm = delta_raw / train_std"
        ) else "FAIL",
        normalization
    )

    record(
        "clean_label_policy",
        "PASS" if (
            labels.get("training_labels_modified") is False
            and labels.get("validation_labels_modified") is False
            and labels.get("test_labels_modified") is False
        ) else "FAIL",
        labels
    )

    record(
        "overlap_parameterization",
        "PASS" if (
            overlap.get("delta_parameterization")
                == "independent per training window"
            and overlap.get("shared_poisoned_data_mutation")
                is False
        ) else "FAIL",
        overlap
    )

if support_report is not None:
    validation_checks = support_report.get("checks", {})
    all_pass = (
        bool(validation_checks)
        and all(v is True for v in validation_checks.values())
    )

    record(
        "gm02e_validation",
        "PASS" if (
            support_report.get("status") == "PASS"
            and all_pass
        ) else "FAIL",
        validation_checks
    )

if support_validation is not None:
    mask = support_validation.get("mask_validation", {})

    record(
        "fixture_mask_validation",
        "PASS" if (
            mask.get("outside_support_zero") is True
            and mask.get("mask_broadcasting_correct") is True
            and mask.get("unit_sentinel_is_budget") is False
        ) else "FAIL",
        mask
    )


# ============================================================
# C. GM03B10 TRIGGER-AWARE EQUATION (2)
# ============================================================

gm10 = load_json(GM10 / "report.json", "gm10_report")

if gm10 is not None:
    record(
        "gm10_equation2_derivative",
        "PASS" if (
            gm10.get("status") == "PASS"
            and gm10.get("delta_gradient_finite") is True
            and gm10.get("finite_difference_verified") is True
        ) else "FAIL",
        {
            "status": gm10.get("status"),
            "gradient_finite":
                gm10.get("delta_gradient_finite"),
            "finite_difference_verified":
                gm10.get("finite_difference_verified"),
            "best_fd_relative_error":
                gm10.get("best_finite_difference_relative_error")
        }
    )

    record(
        "gm10_clean_label_invariant",
        "PASS" if gm10.get("clean_label_invariant") is True
        else "FAIL",
        gm10.get("clean_label_invariant")
    )

    if gm10.get("perturbation_budget_enforced") is False:
        record(
            "gm10_budget_enforcement",
            "GAP",
            "GM03B10 verifies the derivative but does not enforce "
            "the final research perturbation budget."
        )

    if gm10.get("sparse_delta_fixture_is_research_support_selection") is False:
        record(
            "gm10_fixture_support",
            "GAP",
            {
                "fixture_sensors":
                    gm10.get("sparse_delta_fixture_sensors"),
                "research_support_selection": False
            }
        )

    if gm10.get("target_operator_settings_are_provisional") is True:
        record(
            "gm10_target_operator",
            "GAP",
            {
                "operator": gm10.get("functional_target_operator"),
                "target_scale": gm10.get("target_scale"),
                "provisional": True
            }
        )


# ============================================================
# D. LEGACY SINGLE-WINDOW OPTIMIZER SOURCE AUDIT
# ============================================================

if B01R_SOURCE.is_file():
    source = B01R_SOURCE.read_text(encoding="utf-8")

    try:
        ast.parse(source)
        record("b01r_python_syntax", "PASS", "AST parse succeeded")
    except SyntaxError as exc:
        record("b01r_python_syntax", "FAIL", str(exc))

    single_window = (
        "delta_raw = nn.Parameter(torch.zeros_like(x_norm))"
        in source
    )

    record(
        "b01r_full_support_shape",
        "GAP" if single_window else "PASS",
        {
            "single_sample_parameterization": single_window,
            "required_full_shape": [15701, 358, 1, 12]
        }
    )

    has_optimizer_step = "optimizer.step()" in source
    has_raw_projection = "delta_raw.clamp_(" in source
    has_zero_trigger = "zero-trigger placeholder" in source

    record(
        "b01r_legacy_scope",
        "GAP" if (
            single_window
            and has_optimizer_step
            and has_zero_trigger
        ) else "PASS",
        {
            "optimizer_step_present": has_optimizer_step,
            "raw_projection_present": has_raw_projection,
            "zero_trigger_placeholder": has_zero_trigger
        }
    )

    support_tokens = [
        "W_ATK",
        "alpha_S",
        "alpha_T",
        "support_mask",
        "delta_mask"
    ]

    missing_support_logic = [
        token for token in support_tokens
        if token not in source
    ]

    record(
        "b01r_seed_window_mask",
        "GAP" if missing_support_logic else "PASS",
        {
            "missing_support_logic_tokens": missing_support_logic
        }
    )
else:
    record(
        "b01r_source",
        "FAIL",
        f"Missing: {B01R_SOURCE}"
    )


# ============================================================
# E. SOURCE PROVENANCE
# ============================================================

source_hashes = {}

for name, path in [
    ("gm03b01r", B01R_SOURCE),
    ("gm03b10", GM10_SOURCE)
]:
    if path.is_file():
        source_hashes[name] = sha256(path)
    else:
        record(
            f"{name}_source_exists",
            "FAIL",
            str(path)
        )


# ============================================================
# F. FINAL AUDIT STATUS
# ============================================================

if failures:
    status = "FAIL"
elif blockers or gaps:
    status = "BLOCKED_PENDING_DECISIONS_AND_IMPLEMENTATION"
else:
    status = "PASS"

report = {
    "experiment": "GM03B11B",
    "status": status,
    "scope": "Read-only Research Plan and implementation audit",
    "dataset": "PEMS03",
    "training_windows": 15701,
    "sensors": 358,
    "input_length": 12,
    "delta_parameterization": "independent per training window",
    "checks": checks,
    "blockers": blockers,
    "implementation_gaps": gaps,
    "failed_checks": failures,
    "source_sha256": source_hashes,
    "optimizer_created": False,
    "optimizer_executed": False,
    "victim_training": False,
    "checkpoint_modified": False,
    "source_data_modified": False,
    "optimization_authorized": False,
    "next_stage": (
        "Resolve the pending research decisions, then implement "
        "the full window-level bounded delta parameterization."
    )
}

if OUTPUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite: {OUTPUT}"
    )

OUTPUT.mkdir(parents=True)

with open(OUTPUT / "report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

with open(OUTPUT / "run_status.txt", "w", encoding="utf-8") as f:
    f.write(status + "\n")

print("\n" + "=" * 76)
print("GM-03B-11B FINAL REPORT")
print("=" * 76)
print(json.dumps(report, indent=2))
print("\nOUTPUT:", OUTPUT)
print("STATUS:", status)
print("=" * 76)
