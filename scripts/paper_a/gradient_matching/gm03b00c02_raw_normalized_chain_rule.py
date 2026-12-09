#!/usr/bin/env python3
"""
Paper A — GM-03B-00C-02
Read-only raw/normalized parameterization and chain-rule validation.

This experiment:
- reuses the exact PEMS03/FEDformer/sample/checkpoint configuration from GM-03B-01;
- constructs the fixed attack gradient once;
- computes the same gradient-matching objective in normalized-delta and raw-delta
  coordinates at delta = 0;
- verifies grad_delta_raw = grad_delta_norm / training_std;
- performs no optimizer step, victim training, or budget selection.

No perturbation budget (epsilon) is defined or selected here.
"""

import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

BASE_SCRIPT = (
    ROOT
    / "scripts/paper_a/gradient_matching/"
    / "gm03b01_bounded_delta_optimization.py"
)
OUTPUT = ROOT / "experiments/paper_a_gm03b00c02_chain_rule_v1"

# These are numerical comparison tolerances for float32 arithmetic.
# They are NOT perturbation budgets and are unrelated to epsilon.
CHAIN_RULE_RTOL = 1e-4
CHAIN_RULE_ATOL = 1e-7
OBJECTIVE_RTOL = 1e-6
OBJECTIVE_ATOL = 1e-8


def load_gm03b01_module():
    if not BASE_SCRIPT.is_file():
        raise FileNotFoundError(f"GM-03B-01 source not found: {BASE_SCRIPT}")

    spec = importlib.util.spec_from_file_location(
        "gm03b01_source_for_chain_rule_audit",
        BASE_SCRIPT,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load GM-03B-01 source module.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tensor_digest(tensors):
    digest = hashlib.sha256()
    for index, tensor in enumerate(tensors):
        digest.update(str(index).encode("utf-8"))
        if tensor is None:
            digest.update(b"<NONE>")
        else:
            array = tensor.detach().cpu().contiguous().numpy()
            digest.update(str(array.dtype).encode("utf-8"))
            digest.update(str(array.shape).encode("utf-8"))
            digest.update(array.tobytes())
    return digest.hexdigest()


def finite_or_raise(tensor, name):
    if not torch.isfinite(tensor).all():
        raise RuntimeError(f"Non-finite tensor: {name}")


def compute_objective_and_delta_gradient(
    base,
    model,
    params,
    x_norm,
    target_raw,
    x_mark,
    x_dec,
    train_set,
    attack_grads,
    train_std,
    coordinate,
):
    """
    Compute J and dJ/d(delta) in one coordinate system.

    coordinate='normalized':
        x_poison_norm = x_norm + delta_norm

    coordinate='raw':
        x_poison_norm = x_norm + delta_raw / train_std
    """
    delta = torch.zeros_like(x_norm, requires_grad=True)

    if coordinate == "normalized":
        delta_for_model = delta
    elif coordinate == "raw":
        delta_for_model = delta / train_std
    else:
        raise ValueError(f"Unknown coordinate: {coordinate}")

    x_poison_norm = x_norm + delta_for_model

    prediction_raw = base.predict_raw(
        model,
        x_poison_norm,
        x_mark,
        x_dec,
        train_set,
    )
    poison_loss = F.smooth_l1_loss(
        prediction_raw,
        target_raw,
        reduction="mean",
        beta=base.SMOOTH_L1_BETA,
    )
    finite_or_raise(poison_loss, f"{coordinate} poison loss")

    poison_grads = torch.autograd.grad(
        poison_loss,
        params,
        allow_unused=True,
        create_graph=True,
    )

    for index, gradient in enumerate(poison_grads):
        if gradient is not None:
            finite_or_raise(gradient, f"{coordinate} model gradient {index}")

    cosine, poison_norm, attack_norm = base.gradient_cosine(
        poison_grads,
        attack_grads,
        params,
    )
    objective = 1.0 - cosine
    finite_or_raise(objective, f"{coordinate} matching objective")

    delta_gradient = torch.autograd.grad(
        objective,
        delta,
        allow_unused=False,
        create_graph=False,
    )[0]
    finite_or_raise(delta_gradient, f"{coordinate} delta gradient")

    # Return only detached values so the second-order graph can be released
    # before the other coordinate system is evaluated.
    result = {
        "delta_gradient": delta_gradient.detach(),
        "objective": float(objective.detach().item()),
        "cosine": float(cosine.detach().item()),
        "poison_loss": float(poison_loss.detach().item()),
        "poison_gradient_norm": float(poison_norm.detach().item()),
        "attack_gradient_norm": float(attack_norm.detach().item()),
    }
    return result


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {OUTPUT}"
        )

    base = load_gm03b01_module()
    config = base.parser_args()

    if config.dataset != "PEMS03" or config.model_name != "FEDformer":
        raise RuntimeError("Configuration must remain PEMS03/FEDformer.")

    torch.manual_seed(base.SEED)
    np.random.seed(base.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base.SEED)

    device = base.DEVICE

    print("=" * 76)
    print("PAPER A — GM-03B-00C-02 RAW/NORMALIZED CHAIN-RULE AUDIT")
    print("=" * 76)
    print("Device:", device)
    print("No perturbation budget is selected.")
    print("No optimizer will be created.")

    # ------------------------------------------------------------
    # 1. Exact train-split normalization and fixed sample
    # ------------------------------------------------------------
    raw = np.load(config.Dataset.data_filename)["data"]
    train_raw = raw[: int(0.6 * len(raw))]

    mean_array = np.mean(train_raw, axis=(0, 1))
    std_array = np.std(train_raw, axis=(0, 1))
    mean = float(np.asarray(mean_array).reshape(-1)[0])
    train_std = float(np.asarray(std_array).reshape(-1)[0])

    if not math.isfinite(train_std) or train_std <= 0:
        raise RuntimeError(f"Invalid training standard deviation: {train_std}")

    train_set = base.TimeDataset(
        train_raw,
        mean,
        train_std,
        device,
        num_for_hist=12,
        num_for_futr=12,
    )

    indices = np.load(base.INDEX_PATH).astype(np.int64)
    if indices.ndim != 1 or len(indices) == 0:
        raise RuntimeError("Invalid GM-03A sample index file.")
    sample_index = int(indices[0])

    batch = base.default_collate([train_set[sample_index]])
    x_item, training_target, clean_target, _ = batch

    if not torch.equal(training_target, clean_target):
        raise RuntimeError("Clean-label invariant failed.")

    x_norm = (
        x_item.squeeze(2)
        .to(device)
        .permute(0, 2, 1)
        .contiguous()
    )
    target_raw = (
        clean_target.to(device)
        .permute(0, 2, 1)
        .contiguous()
    )

    if tuple(x_norm.shape) != (1, 12, 358):
        raise RuntimeError(f"Unexpected x_norm shape: {tuple(x_norm.shape)}")
    if tuple(target_raw.shape) != (1, 12, 358):
        raise RuntimeError(
            f"Unexpected target_raw shape: {tuple(target_raw.shape)}"
        )

    finite_or_raise(x_norm, "normalized input")
    finite_or_raise(target_raw, "raw target")

    x_mark = torch.zeros(1, 12, 4, device=device)
    x_dec = torch.zeros_like(target_raw)

    # ------------------------------------------------------------
    # 2. Verify and load the exact frozen victim checkpoint
    # ------------------------------------------------------------
    checkpoint_hash = base.sha256_file(base.CHECKPOINT)
    if checkpoint_hash != base.EXPECTED_CHECKPOINT_HASH:
        raise RuntimeError("Checkpoint SHA256 mismatch.")

    checkpoint = torch.load(
        base.CHECKPOINT,
        map_location=device,
        weights_only=False,
    )
    if checkpoint.get("seed") != base.SEED or checkpoint.get("epoch") != 65:
        raise RuntimeError("Checkpoint seed/epoch mismatch.")

    model = base.FEDformer(config.Model).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    named_params = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    params = [parameter for _, parameter in named_params]
    parameter_count = sum(parameter.numel() for parameter in params)

    if parameter_count != base.EXPECTED_PARAMS:
        raise RuntimeError(
            f"Parameter count mismatch: {parameter_count} "
            f"!= {base.EXPECTED_PARAMS}"
        )

    model_digest_before = base.model_digest(model)

    # ------------------------------------------------------------
    # 3. Construct the fixed attack gradient once
    # ------------------------------------------------------------
    operator = base.ScaleTargetOperator(
        num_variables=358,
        target_indices=base.TARGET_INDICES,
        initial_scale=base.INITIAL_TARGET_SCALE,
    ).to(device)

    target_attack_raw = operator(target_raw).detach()
    zero_trigger_norm = torch.zeros_like(x_norm)
    x_attack_norm = x_norm + zero_trigger_norm

    attack_prediction_raw = base.predict_raw(
        model,
        x_attack_norm,
        x_mark,
        x_dec,
        train_set,
    )
    attack_loss = F.smooth_l1_loss(
        attack_prediction_raw,
        target_attack_raw,
        reduction="mean",
        beta=base.SMOOTH_L1_BETA,
    )
    finite_or_raise(attack_loss, "fixed attack loss")

    attack_grads_raw = torch.autograd.grad(
        attack_loss,
        params,
        allow_unused=True,
        create_graph=False,
    )
    attack_grads = tuple(
        None if gradient is None else gradient.detach()
        for gradient in attack_grads_raw
    )
    attack_gradient_digest_before = tensor_digest(attack_grads)
    attack_active_tensors = sum(
        gradient is not None for gradient in attack_grads
    )

    # ------------------------------------------------------------
    # 4. Evaluate both coordinate systems at delta = 0
    # ------------------------------------------------------------
    normalized_result = compute_objective_and_delta_gradient(
        base,
        model,
        params,
        x_norm,
        target_raw,
        x_mark,
        x_dec,
        train_set,
        attack_grads,
        train_std,
        "normalized",
    )

    raw_result = compute_objective_and_delta_gradient(
        base,
        model,
        params,
        x_norm,
        target_raw,
        x_mark,
        x_dec,
        train_set,
        attack_grads,
        train_std,
        "raw",
    )

    grad_norm = normalized_result["delta_gradient"]
    grad_raw = raw_result["delta_gradient"]
    grad_raw_expected = grad_norm / train_std

    finite_or_raise(grad_norm, "normalized delta gradient")
    finite_or_raise(grad_raw, "raw delta gradient")
    finite_or_raise(grad_raw_expected, "chain-rule expected raw gradient")

    difference = grad_raw - grad_raw_expected
    abs_error = difference.abs()
    max_abs_error = float(abs_error.max().item())

    numerator = torch.linalg.vector_norm(difference.to(torch.float64))
    denominator = torch.linalg.vector_norm(
        grad_raw_expected.to(torch.float64)
    )
    gradient_relative_error = float(
        (numerator / denominator.clamp_min(torch.finfo(torch.float64).tiny))
        .item()
    )

    chain_rule_close = torch.allclose(
        grad_raw,
        grad_raw_expected,
        rtol=CHAIN_RULE_RTOL,
        atol=CHAIN_RULE_ATOL,
    )

    objective_difference = abs(
        raw_result["objective"] - normalized_result["objective"]
    )
    objective_close = math.isclose(
        raw_result["objective"],
        normalized_result["objective"],
        rel_tol=OBJECTIVE_RTOL,
        abs_tol=OBJECTIVE_ATOL,
    )

    # ------------------------------------------------------------
    # 5. Independent directional contraction check
    # ------------------------------------------------------------
    generator = torch.Generator(device=device)
    generator.manual_seed(base.SEED + 17)

    direction_raw = torch.randn(
        x_norm.shape,
        generator=generator,
        device=device,
        dtype=x_norm.dtype,
    )
    direction_norm_value = torch.linalg.vector_norm(direction_raw)
    if direction_norm_value.item() == 0.0:
        raise RuntimeError("Generated directional vector has zero norm.")

    direction_raw = direction_raw / direction_norm_value
    direction_norm = direction_raw / train_std

    directional_raw = torch.sum(
        grad_raw.to(torch.float64)
        * direction_raw.to(torch.float64)
    )
    directional_normalized = torch.sum(
        grad_norm.to(torch.float64)
        * direction_norm.to(torch.float64)
    )

    directional_abs_error = float(
        torch.abs(directional_raw - directional_normalized).item()
    )
    directional_scale = max(
        abs(float(directional_raw.item())),
        abs(float(directional_normalized.item())),
        torch.finfo(torch.float64).tiny,
    )
    directional_relative_error = directional_abs_error / directional_scale

    directional_close = torch.isclose(
        directional_raw,
        directional_normalized,
        rtol=CHAIN_RULE_RTOL,
        atol=CHAIN_RULE_ATOL,
    ).item()

    # ------------------------------------------------------------
    # 6. Integrity checks
    # ------------------------------------------------------------
    model_digest_after = base.model_digest(model)
    model_unchanged = model_digest_before == model_digest_after

    attack_gradient_digest_after = tensor_digest(attack_grads)
    attack_gradient_unchanged = (
        attack_gradient_digest_before == attack_gradient_digest_after
    )

    victim_parameter_grads_empty = all(
        parameter.grad is None for parameter in params
    )

    if not model_unchanged:
        raise RuntimeError("Victim model changed during read-only audit.")
    if not attack_gradient_unchanged:
        raise RuntimeError("Fixed attack gradient changed.")
    if not victim_parameter_grads_empty:
        raise RuntimeError("Unexpected victim parameter .grad was populated.")

    # ------------------------------------------------------------
    # 7. Write auditable artifacts
    # ------------------------------------------------------------
    OUTPUT.mkdir(parents=True, exist_ok=False)

    grad_norm_flat = grad_norm.detach().cpu().reshape(-1).numpy()
    grad_raw_flat = grad_raw.detach().cpu().reshape(-1).numpy()
    expected_flat = grad_raw_expected.detach().cpu().reshape(-1).numpy()
    abs_error_flat = abs_error.detach().cpu().reshape(-1).numpy()

    with open(OUTPUT / "chain_rule_validation.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "flat_index",
            "gradient_normalized",
            "gradient_raw",
            "gradient_raw_expected",
            "absolute_error",
        ])
        for index, values in enumerate(
            zip(grad_norm_flat, grad_raw_flat, expected_flat, abs_error_flat)
        ):
            writer.writerow([index, *[float(value) for value in values]])

    with open(OUTPUT / "directional_validation.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "directional_derivative_raw",
            "directional_derivative_normalized",
            "absolute_error",
            "relative_error",
        ])
        writer.writerow([
            float(directional_raw.item()),
            float(directional_normalized.item()),
            directional_abs_error,
            directional_relative_error,
        ])

    checks = {
        "objective_equivalence": bool(objective_close),
        "chain_rule_gradient": bool(chain_rule_close),
        "directional_derivative": bool(directional_close),
        "model_unchanged": bool(model_unchanged),
        "attack_gradient_unchanged": bool(attack_gradient_unchanged),
        "victim_parameter_grads_empty": bool(victim_parameter_grads_empty),
    }
    status = "PASS" if all(checks.values()) else "FAIL"

    report = {
        "experiment": "GM03B00C02",
        "status": status,
        "dataset": "PEMS03",
        "model": "FEDformer",
        "seed": base.SEED,
        "checkpoint_epoch": 65,
        "checkpoint_sha256": checkpoint_hash,
        "sample_index": sample_index,
        "parameter_count": parameter_count,
        "input_shape": list(x_norm.shape),
        "target_shape": list(target_raw.shape),
        "training_mean_raw": mean,
        "training_std_raw": train_std,
        "target_indices": base.TARGET_INDICES,
        "target_indices_are_provisional": True,
        "target_scale": base.INITIAL_TARGET_SCALE,
        "target_scale_is_provisional": True,
        "fixed_attack_loss_raw": float(attack_loss.detach().item()),
        "attack_active_parameter_tensors": attack_active_tensors,
        "normalized_objective": normalized_result["objective"],
        "raw_objective": raw_result["objective"],
        "objective_absolute_difference": objective_difference,
        "normalized_delta_gradient_norm": float(
            torch.linalg.vector_norm(grad_norm).item()
        ),
        "raw_delta_gradient_norm": float(
            torch.linalg.vector_norm(grad_raw).item()
        ),
        "expected_raw_gradient_norm": float(
            torch.linalg.vector_norm(grad_raw_expected).item()
        ),
        "chain_rule": (
            "grad_delta_raw = grad_delta_normalized / training_std"
        ),
        "chain_rule_max_absolute_error": max_abs_error,
        "chain_rule_relative_l2_error": gradient_relative_error,
        "chain_rule_rtol": CHAIN_RULE_RTOL,
        "chain_rule_atol": CHAIN_RULE_ATOL,
        "directional_derivative_raw": float(directional_raw.item()),
        "directional_derivative_normalized": float(
            directional_normalized.item()
        ),
        "directional_absolute_error": directional_abs_error,
        "directional_relative_error": directional_relative_error,
        "checks": checks,
        "model_digest_before": model_digest_before,
        "model_digest_after": model_digest_after,
        "attack_gradient_digest_before": attack_gradient_digest_before,
        "attack_gradient_digest_after": attack_gradient_digest_after,
        "model_unchanged": model_unchanged,
        "attack_gradient_unchanged": attack_gradient_unchanged,
        "victim_training": False,
        "victim_optimizer_created": False,
        "victim_optimizer_step": False,
        "delta_optimizer_created": False,
        "delta_optimizer_step": False,
        "delta_initialized_zero": True,
        "delta_budget_selected": False,
        "delta_budget_raw": None,
        "delta_budget_normalized": None,
        "trigger": "zero-trigger placeholder",
        "scope": (
            "Read-only chain-rule validation at delta=0. Establishes the "
            "raw/normalized parameterization identity for the current "
            "provisional target operator. Does not select a perturbation "
            "budget, optimize delta, train the victim, or validate final "
            "target semantics."
        ),
    }

    with open(OUTPUT / "report.json", "w") as handle:
        json.dump(report, handle, indent=2)

    with open(OUTPUT / "run_status.txt", "w") as handle:
        handle.write(status + "\n")

    print("\n" + "=" * 76)
    print("GM-03B-00C-02 REPORT")
    print(json.dumps(report, indent=2))
    print("OUTPUT:", OUTPUT)
    print("GM-03B-00C-02:", status)
    print("=" * 76)

    if status != "PASS":
        raise RuntimeError("GM-03B-00C-02 validation failed.")


if __name__ == "__main__":
    main()
