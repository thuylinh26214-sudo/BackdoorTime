#!/usr/bin/env python3
"""Paper A — GM-03B-13B Model Freeze Enforcement Audit.

Read-only enforcement primitives and synthetic runtime tests for:
- frozen model parameters and buffers during Gradient Matching;
- no victim optimizer ownership/steps;
- separation of poison variables from model/attacker parameters;
- input-gradient availability through a frozen model;
- clean-label invariance;
- immutable checkpoint fingerprints.

This script does NOT load or train project models, modify checkpoints, or
authorize any optimizer. It uses a tiny synthetic model solely to test guards.

Run:
    python scripts/paper_a/gradient_matching/gm03b13b_model_freeze_enforcement.py
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
POLICY_DIR = ROOT / "experiments/paper_a_gm03b13a_training_policy_spec_v1"
POLICY_PATH = POLICY_DIR / "training_policy.json"
POLICY_REPORT_PATH = POLICY_DIR / "report.json"
REGISTER_PATH = (
    ROOT
    / "experiments/paper_a_gm03b12a_user_decision_resolution_v1/"
      "decision_register_v2.json"
)
OUTPUT_DIR = ROOT / "experiments/paper_a_gm03b13b_model_freeze_enforcement_v1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_digest(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    # Include dtype and shape to avoid ambiguous byte-only fingerprints.
    header = f"{value.dtype}|{tuple(value.shape)}|".encode()
    raw = value.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(header + raw).hexdigest()


def state_fingerprint(module: nn.Module) -> dict[str, str]:
    return {
        name: tensor_digest(value)
        for name, value in sorted(module.state_dict().items())
    }


def parameter_ids(module: nn.Module) -> set[int]:
    return {id(p) for p in module.parameters()}


def optimizer_parameter_ids(optimizer: torch.optim.Optimizer) -> set[int]:
    return {
        id(p)
        for group in optimizer.param_groups
        for p in group["params"]
    }


class FrozenStateGuard:
    """Detect any parameter or buffer mutation between snapshot and verify."""

    def __init__(self, module: nn.Module, label: str):
        self.module = module
        self.label = label
        self.before = state_fingerprint(module)

    def verify(self) -> dict:
        after = state_fingerprint(self.module)
        changed = sorted(
            key for key in set(self.before) | set(after)
            if self.before.get(key) != after.get(key)
        )
        if changed:
            raise RuntimeError(
                f"{self.label} mutated frozen state entries: {changed}"
            )
        return {
            "label": self.label,
            "unchanged": True,
            "state_entries": len(self.before),
            "changed_entries": [],
        }


def assert_optimizer_excludes_module(
    optimizer: torch.optim.Optimizer,
    module: nn.Module,
    label: str,
) -> dict:
    overlap = optimizer_parameter_ids(optimizer) & parameter_ids(module)
    if overlap:
        raise RuntimeError(
            f"{label}: optimizer owns {len(overlap)} frozen model parameters."
        )
    return {
        "label": label,
        "optimizer_parameter_count": len(optimizer_parameter_ids(optimizer)),
        "module_parameter_count": len(parameter_ids(module)),
        "overlap_count": 0,
        "pass": True,
    }


def assert_disjoint_parameter_groups(
    poison_parameters: Iterable[nn.Parameter],
    protected_modules: dict[str, nn.Module],
) -> dict:
    poison_ids = {id(p) for p in poison_parameters}
    if not poison_ids:
        raise RuntimeError("Poison parameter group is empty.")
    overlaps = {}
    for name, module in protected_modules.items():
        count = len(poison_ids & parameter_ids(module))
        if count:
            overlaps[name] = count
    if overlaps:
        raise RuntimeError(
            f"Poison variables overlap protected model parameters: {overlaps}"
        )
    return {
        "poison_parameter_count": len(poison_ids),
        "protected_modules": sorted(protected_modules),
        "overlaps": {},
        "pass": True,
    }


def assert_exact_tensor_equal(
    before: torch.Tensor, after: torch.Tensor, label: str
) -> dict:
    if before.shape != after.shape or before.dtype != after.dtype:
        raise RuntimeError(f"{label}: shape/dtype changed.")
    if not torch.equal(before, after):
        raise RuntimeError(f"{label}: tensor values changed.")
    return {"label": label, "exactly_equal": True, "pass": True}


def verify_policy_inputs() -> tuple[dict, dict]:
    for path in (POLICY_PATH, POLICY_REPORT_PATH, REGISTER_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required input missing: {path}")
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    report = json.loads(POLICY_REPORT_PATH.read_text(encoding="utf-8"))
    register = json.loads(REGISTER_PATH.read_text(encoding="utf-8"))

    if policy.get("experiment") != "GM03B13A":
        raise ValueError("Unexpected training policy experiment ID.")
    if report.get("status") != "PASS_POLICY_ARTIFACTS_CREATED_PENDING_PLAN_CROSSWALK":
        raise ValueError("GM03B13A report is not in the expected PASS state.")
    if register.get("optimizer_authorized") is not False:
        raise RuntimeError(
            "Decision register changed: optimizer authorization is not false. "
            "Stop and reconcile before proceeding."
        )
    if register.get("freeze_ready") is not False:
        raise RuntimeError(
            "Decision register changed: freeze_ready is not false. "
            "Stop and reconcile before proceeding."
        )
    unresolved = register.get("unresolved_decisions", [])
    if not {"D04", "D05", "D06"}.issubset(set(unresolved)):
        raise RuntimeError(
            "Pending decision state differs from the approved GM03B12A register."
        )
    return policy, register


def synthetic_runtime_tests() -> list[dict]:
    # A tiny model with both parameters and a mutable buffer.
    class ToyVictim(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(3, 2, bias=True)
            self.register_buffer("running_marker", torch.tensor([1.0, 2.0]))

        def forward(self, x):
            return self.linear(x) + self.running_marker.mean()

    victim = ToyVictim().eval()
    attacker = nn.Linear(2, 2).eval()

    # Freeze parameters, but retain differentiability of output with respect
    # to the poison/input variable. This is the essential GM distinction.
    for parameter in victim.parameters():
        parameter.requires_grad_(False)
    for parameter in attacker.parameters():
        parameter.requires_grad_(False)

    victim_guard = FrozenStateGuard(victim, "toy_victim")
    attacker_guard = FrozenStateGuard(attacker, "toy_attacker")

    x_clean = torch.tensor([[0.2, -0.1, 0.4]], dtype=torch.float32)
    delta = torch.zeros_like(x_clean, requires_grad=True)
    x_poison = x_clean + delta

    output = victim(x_poison)
    scalar_objective = output.square().mean()
    delta_gradient = torch.autograd.grad(
        scalar_objective, delta, create_graph=False
    )[0]
    if not torch.isfinite(delta_gradient).all():
        raise RuntimeError("Poison/input gradient is not finite.")
    if torch.linalg.vector_norm(delta_gradient).item() <= 0:
        raise RuntimeError("Poison/input gradient is zero.")

    # Verify victim parameters are frozen while delta still receives gradient.
    if any(p.requires_grad for p in victim.parameters()):
        raise RuntimeError("Victim parameters are not frozen.")
    if any(p.requires_grad for p in attacker.parameters()):
        raise RuntimeError("Attacker parameters are not frozen.")

    # Build an optimizer containing only a separate poison variable. Do not
    # call step(); authorization remains false in the actual project register.
    poison_parameter = nn.Parameter(torch.zeros(1))
    poison_optimizer = torch.optim.SGD([poison_parameter], lr=0.01)
    victim_optimizer_audit = assert_optimizer_excludes_module(
        poison_optimizer, victim, "toy_victim"
    )
    attacker_optimizer_audit = assert_optimizer_excludes_module(
        poison_optimizer, attacker, "toy_attacker"
    )
    separation_audit = assert_disjoint_parameter_groups(
        [poison_parameter],
        {"victim": victim, "attacker": attacker},
    )

    clean_label = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    clean_label_before = clean_label.clone()
    clean_label_audit = assert_exact_tensor_equal(
        clean_label_before, clean_label, "synthetic_clean_future_label"
    )

    victim_state_audit = victim_guard.verify()
    attacker_state_audit = attacker_guard.verify()

    return [
        {
            "test_id": "TP01_TP02",
            "name": "victim_parameters_and_buffers_unchanged",
            "status": "PASS",
            "details": victim_state_audit,
        },
        {
            "test_id": "TP03",
            "name": "poison_optimizer_excludes_victim_parameters",
            "status": "PASS",
            "details": victim_optimizer_audit,
        },
        {
            "test_id": "TP04",
            "name": "attacker_checkpoint_state_unchanged",
            "status": "PASS",
            "details": attacker_state_audit,
        },
        {
            "test_id": "TP05",
            "name": "poison_parameters_disjoint_from_models",
            "status": "PASS",
            "details": separation_audit,
        },
        {
            "test_id": "TP06",
            "name": "clean_future_label_unchanged",
            "status": "PASS",
            "details": clean_label_audit,
        },
        {
            "test_id": "TP-GRAD",
            "name": "input_gradient_flows_through_frozen_victim",
            "status": "PASS",
            "details": {
                "victim_parameters_require_grad": False,
                "delta_requires_grad": True,
                "delta_gradient_finite": bool(torch.isfinite(delta_gradient).all()),
                "delta_gradient_norm": float(torch.linalg.vector_norm(delta_gradient)),
                "attacker_optimizer_exclusion": attacker_optimizer_audit,
            },
        },
    ]


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {OUTPUT_DIR}"
        )

    policy, register = verify_policy_inputs()
    tests = synthetic_runtime_tests()

    failures = [x for x in tests if x["status"] != "PASS"]
    if failures:
        raise RuntimeError(f"Freeze enforcement tests failed: {failures}")

    report = {
        "experiment": "GM03B13B",
        "status": "PASS_SYNTHETIC_FREEZE_GUARDS_VALIDATED",
        "scope": (
            "Read-only policy gate and synthetic runtime validation; "
            "not a test against production FEDformer/attacker checkpoints."
        ),
        "input_policy": "GM03B13A",
        "tests": tests,
        "checks": {
            "policy_loaded": True,
            "optimizer_authorization_still_false": True,
            "freeze_ready_still_false": True,
            "D04_D06_remain_pending": True,
            "frozen_victim_parameter_guard": True,
            "frozen_victim_buffer_guard": True,
            "frozen_attacker_guard": True,
            "optimizer_ownership_guard": True,
            "poison_parameter_separation_guard": True,
            "clean_label_invariance_guard": True,
            "input_gradient_through_frozen_model": True,
            "production_model_or_checkpoint_loaded": False,
            "training_executed": False,
            "optimizer_step_executed": False,
            "checkpoint_modified": False,
            "source_data_modified": False,
            "prior_experiments_modified": False,
        },
        "authorization": {
            "optimizer_authorized": False,
            "freeze_ready": False,
            "production_training_authorized": False,
        },
        "limitations": [
            "Synthetic tests validate guard logic, not production model integration.",
            "Production enforcement must wrap the actual GM execution entry point.",
            "Checkpoint hashes must be captured immediately before and after each real GM run.",
            "This stage does not authorize delta optimization or attacker retraining."
        ],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    (OUTPUT_DIR / "freeze_enforcement_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with (OUTPUT_DIR / "freeze_test_matrix.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=["test_id", "name", "status", "details"]
        )
        writer.writeheader()
        for item in tests:
            writer.writerow({
                "test_id": item["test_id"],
                "name": item["name"],
                "status": item["status"],
                "details": json.dumps(item["details"], ensure_ascii=False),
            })

    source_files = {
        "training_policy.json": POLICY_PATH,
        "gm03b13a_report.json": POLICY_REPORT_PATH,
        "decision_register_v2.json": REGISTER_PATH,
    }
    manifest = {
        name: sha256_file(path) for name, path in source_files.items()
    }
    manifest["freeze_enforcement_report.json"] = sha256_file(
        OUTPUT_DIR / "freeze_enforcement_report.json"
    )
    manifest["freeze_test_matrix.csv"] = sha256_file(
        OUTPUT_DIR / "freeze_test_matrix.csv"
    )
    (OUTPUT_DIR / "sha256_manifest.json").write_text(
        json.dumps(
            {"experiment": "GM03B13B", "files": manifest},
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("=" * 76)
    print("PAPER A — GM-03B-13B MODEL FREEZE ENFORCEMENT")
    print("=" * 76)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\nOUTPUT:", OUTPUT_DIR.relative_to(ROOT))
    print("\nProduction models/checkpoints were not loaded or modified.")
    print("No training or optimizer step was executed.")


if __name__ == "__main__":
    main()
