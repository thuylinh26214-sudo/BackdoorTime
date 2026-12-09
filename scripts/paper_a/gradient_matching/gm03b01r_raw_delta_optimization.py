#!/usr/bin/env python3
"""
Paper A — GM-03B-01-R raw-space delta optimization.

The research budget is defined in raw data units:
    ||delta_raw||_inf <= DELTA_BUDGET_RAW

FEDformer receives normalized inputs, so:
    delta_raw is optimized directly in raw PEMS03 data units.
    delta_norm = delta_raw / train_std
    x_poison_norm = x_norm + delta_raw / train_std
    budget_norm_equivalent = DELTA_BUDGET_RAW / train_std

No perturbation budget is hard-coded. The raw-space budget, number of
optimization steps, learning rate, and output directory are CLI arguments.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import default_collate

from run import parser_args
from dataset import TimeDataset
from forecast_models import FEDformer
from gm02_functional_targets import ScaleTargetOperator


SEED = 2026
EXPECTED_PARAMS = 13_906_278
EXPECTED_CHECKPOINT_HASH = (
    "b4f4085e1baf3f271a657b7333b0afd"
    "5683d5a8feb3127fcdc4e005626c6481c"
)

TARGET_INDICES = [0, 17, 100, 357]  # Provisional; inherited from GM-03A.
INITIAL_TARGET_SCALE = 1.3          # Provisional; inherited from GM-03A.
SMOOTH_L1_BETA = 1.0

CHECKPOINT = Path(
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)
INDEX_PATH = Path(
    "experiments/clean_gradient_subspace_v2/sample_indices.npy"
)
DEFAULT_OUTPUT = Path(
    "experiments/paper_a_gm03b01r_raw_delta_v1"
)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def parse_args():
    parser = argparse.ArgumentParser(
        description="GM-03B-01-R raw-space delta optimization"
    )
    parser.add_argument(
        "--delta-budget-raw",
        type=float,
        required=True,
        help=(
            "User-specified L-infinity perturbation budget in raw PEMS03 "
            "data units. No default is provided."
        ),
    )
    parser.add_argument(
        "--steps",
        type=int,
        required=True,
        help="Number of Adam optimization steps.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        required=True,
        help="Adam learning rate for the raw-space delta parameter.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"New output directory (default: {DEFAULT_OUTPUT}).",
    )
    return parser.parse_args()


def load_default_config():
    """Load the repository's default config without re-parsing GM CLI flags.

    run.parser_args() may parse sys.argv internally. The GM-specific flags have
    already been consumed by this script, so temporarily expose only argv[0]
    to the repository parser. Restore argv even if parsing raises.
    """
    original_argv = sys.argv[:]
    try:
        sys.argv = [original_argv[0]]
        return parser_args()
    finally:
        sys.argv = original_argv


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(
            tensor.detach().cpu().contiguous().numpy().tobytes()
        )
    return digest.hexdigest()


def check_finite(value, name):
    if not torch.isfinite(value).all():
        raise RuntimeError(f"Non-finite tensor/value: {name}")


def predict_raw(model, x_norm, x_mark, x_dec, dataset):
    """FEDformer output is converted back to raw units before the loss."""
    output_norm = model(x_norm, x_mark, x_dec, None)
    return dataset.denormalize(output_norm)


def gradient_cosine(g1, g2, params):
    """
    Cosine between two full parameter-gradient vectors.
    Accumulation is float64; source gradients retain their graph as needed.
    """
    dot = torch.zeros((), dtype=torch.float64, device=DEVICE)
    n1 = torch.zeros((), dtype=torch.float64, device=DEVICE)
    n2 = torch.zeros((), dtype=torch.float64, device=DEVICE)

    for parameter, grad_a, grad_b in zip(params, g1, g2):
        if grad_a is None:
            a64 = torch.zeros_like(parameter, dtype=torch.float64)
        else:
            a64 = grad_a.to(torch.float64)

        if grad_b is None:
            b64 = torch.zeros_like(parameter, dtype=torch.float64)
        else:
            b64 = grad_b.detach().to(torch.float64)

        dot = dot + torch.sum(a64 * b64)
        n1 = n1 + torch.sum(a64.square())
        n2 = n2 + torch.sum(b64.square())

    norm_a = torch.sqrt(n1)
    norm_b = torch.sqrt(n2)
    denominator = norm_a * norm_b

    if denominator.detach().item() == 0.0:
        raise RuntimeError("Gradient cosine undefined: zero gradient norm.")

    cosine = dot / denominator
    check_finite(cosine, "gradient cosine")
    return cosine, norm_a, norm_b


def compute_poison_objective(
    model,
    params,
    x_norm,
    delta_raw,
    train_std,
    x_mark,
    x_dec,
    target_raw,
    dataset,
    attack_grads,
):
    """Compute J(delta_raw)=1-cos(g_poison(delta_raw), fixed g_attack)."""
    delta_norm = delta_raw / train_std
    x_poison_norm = x_norm + delta_norm

    prediction_raw = predict_raw(
        model, x_poison_norm, x_mark, x_dec, dataset
    )
    poison_loss = F.smooth_l1_loss(
        prediction_raw,
        target_raw,
        reduction="mean",
        beta=SMOOTH_L1_BETA,
    )
    check_finite(poison_loss, "poison loss")

    poison_grads = torch.autograd.grad(
        poison_loss,
        params,
        allow_unused=True,
        create_graph=True,
    )

    cosine, poison_grad_norm, attack_grad_norm = gradient_cosine(
        poison_grads, attack_grads, params
    )
    objective = 1.0 - cosine
    check_finite(objective, "matching objective")

    return (
        objective,
        cosine,
        poison_loss,
        poison_grad_norm,
        attack_grad_norm,
    )


def main():
    args = parse_args()

    if not math.isfinite(args.delta_budget_raw) or args.delta_budget_raw <= 0:
        raise ValueError("--delta-budget-raw must be finite and strictly positive.")
    if args.steps <= 0:
        raise ValueError("--steps must be a positive integer.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("--lr must be finite and strictly positive.")

    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {output_dir}"
        )

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.reset_peak_memory_stats()

    print("=" * 76)
    print("PAPER A — GM-03B-01-R RAW-SPACE DELTA OPTIMIZATION")
    print("=" * 76)
    print("Device:", DEVICE)
    print("Raw-space delta budget:", args.delta_budget_raw)
    print("Optimization steps:", args.steps)
    print("Adam learning rate:", args.lr)

    # ------------------------------------------------------------
    # 1. DATA AND EXACT TRAIN-SPLIT NORMALIZATION
    # ------------------------------------------------------------
    config = load_default_config()
    dataset_name = getattr(config.Dataset, "dataset_name", None)
    configured_model_name = getattr(config, "model_name", None)
    if dataset_name != "PEMS03":
        raise RuntimeError(
            f"This experiment is locked to PEMS03; got {dataset_name!r}."
        )
    if configured_model_name not in (None, "FEDformer"):
        raise RuntimeError(
            "This experiment is locked to FEDformer; "
            f"got {configured_model_name!r}."
        )

    raw = np.load(config.Dataset.data_filename)["data"]
    train_raw = raw[: int(0.6 * len(raw))]

    mean_array = np.mean(train_raw, axis=(0, 1))
    std_array = np.std(train_raw, axis=(0, 1))

    mean = float(np.asarray(mean_array).reshape(-1)[0])
    train_std = float(np.asarray(std_array).reshape(-1)[0])

    if not math.isfinite(train_std) or train_std <= 0:
        raise RuntimeError(f"Invalid training standard deviation: {train_std}")

    budget_norm_exact = args.delta_budget_raw / train_std
    if not math.isfinite(budget_norm_exact) or budget_norm_exact <= 0:
        raise RuntimeError("Converted normalized budget is invalid.")

    # Projection is performed directly in raw data units. Because delta_raw
    # is float32, round the representable projection limit DOWN if its cast
    # would otherwise exceed the exact user-specified raw-space budget.
    budget_raw_tensor = torch.tensor(
        args.delta_budget_raw, dtype=torch.float32, device=DEVICE
    )
    if not torch.isfinite(budget_raw_tensor):
        raise RuntimeError(
            "The raw-space budget cannot be represented as float32; "
            "no optimization started."
        )
    if float(budget_raw_tensor.item()) > args.delta_budget_raw:
        budget_raw_tensor = torch.nextafter(
            budget_raw_tensor,
            torch.zeros_like(budget_raw_tensor),
        )
    if budget_raw_tensor.item() <= 0:
        raise RuntimeError(
            "The raw-space budget underflows float32; no optimization started."
        )

    train_set = TimeDataset(
        train_raw,
        mean,
        train_std,
        DEVICE,
        num_for_hist=12,
        num_for_futr=12,
    )

    indices = np.load(INDEX_PATH).astype(np.int64)
    if indices.ndim != 1 or len(indices) == 0:
        raise RuntimeError("Invalid GM-03A sample index file.")
    sample_index = int(indices[0])
    if sample_index < 0 or sample_index >= len(train_set):
        raise IndexError(
            f"GM-03A sample index {sample_index} is outside train_set "
            f"[0, {len(train_set) - 1}]."
        )

    batch = default_collate([train_set[sample_index]])
    x_item, training_target, clean_target, _ = batch

    if not torch.equal(training_target, clean_target):
        raise RuntimeError("Clean-label invariant failed.")

    # TimeDataset returns normalized historical input and raw future target.
    x_norm = (
        x_item.squeeze(2)
        .to(DEVICE)
        .permute(0, 2, 1)
        .contiguous()
    )
    target_raw = (
        clean_target.to(DEVICE)
        .permute(0, 2, 1)
        .contiguous()
    )

    if x_norm.shape != (1, 12, 358):
        raise RuntimeError(f"Unexpected normalized input shape: {x_norm.shape}")
    if target_raw.shape != (1, 12, 358):
        raise RuntimeError(f"Unexpected raw target shape: {target_raw.shape}")
    check_finite(x_norm, "normalized input")
    check_finite(target_raw, "raw target")

    # Verify the float32 raw-space projection limit is no larger than the
    # exact user-specified budget.
    applied_raw_limit = float(budget_raw_tensor.item())
    if applied_raw_limit > args.delta_budget_raw:
        raise RuntimeError(
            "Float32 raw-space projection limit exceeds the requested budget."
        )

    x_mark = torch.zeros(1, 12, 4, device=DEVICE)
    x_dec = torch.zeros_like(target_raw)

    print("\nNORMALIZATION AUDIT")
    print("Training mean:", mean)
    print("Training std:", train_std)
    print("Raw-space budget:", args.delta_budget_raw)
    print("Exact normalized-equivalent budget:", budget_norm_exact)
    print("Applied float32 raw projection limit:", budget_raw_tensor.item())
    print("Sample index:", sample_index)

    # ------------------------------------------------------------
    # 2. CHECKPOINT AND VICTIM MODEL
    # ------------------------------------------------------------
    checkpoint_hash = sha256_file(CHECKPOINT)
    if checkpoint_hash != EXPECTED_CHECKPOINT_HASH:
        raise RuntimeError("Checkpoint SHA256 mismatch.")

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )
    if checkpoint.get("seed") != SEED or checkpoint.get("epoch") != 65:
        raise RuntimeError("Checkpoint seed/epoch does not match GM-03A.")

    model = FEDformer(config.Model).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    named_params = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    parameter_names = [name for name, _ in named_params]
    params = [parameter for _, parameter in named_params]
    parameter_count = sum(parameter.numel() for parameter in params)

    if parameter_count != EXPECTED_PARAMS:
        raise RuntimeError(
            f"Parameter count mismatch: {parameter_count} != {EXPECTED_PARAMS}"
        )

    before_digest = model_digest(model)

    # ------------------------------------------------------------
    # 3. FIXED ATTACK GRADIENT (ZERO-TRIGGER PLACEHOLDER)
    # ------------------------------------------------------------
    operator = ScaleTargetOperator(
        num_variables=358,
        target_indices=TARGET_INDICES,
        initial_scale=INITIAL_TARGET_SCALE,
    ).to(DEVICE)

    target_attack_raw = operator(target_raw).detach()

    target_mask = operator.target_mask
    torch.testing.assert_close(
        target_attack_raw[..., TARGET_INDICES],
        INITIAL_TARGET_SCALE * target_raw[..., TARGET_INDICES],
    )
    torch.testing.assert_close(
        target_attack_raw[..., ~target_mask],
        target_raw[..., ~target_mask],
    )

    zero_trigger_norm = torch.zeros_like(x_norm)
    x_attack_norm = x_norm + zero_trigger_norm

    attack_prediction_raw = predict_raw(
        model, x_attack_norm, x_mark, x_dec, train_set
    )
    attack_loss = F.smooth_l1_loss(
        attack_prediction_raw,
        target_attack_raw,
        reduction="mean",
        beta=SMOOTH_L1_BETA,
    )
    check_finite(attack_loss, "attack loss")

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
    attack_loss_value = float(attack_loss.detach().item())

    # Do not retain the attack forward graph throughout delta optimization.
    del attack_prediction_raw, attack_loss, attack_grads_raw

    attack_active_tensors = sum(
        gradient is not None for gradient in attack_grads
    )
    attack_grad_norm_sq = torch.zeros(
        (), dtype=torch.float64, device=DEVICE
    )
    for parameter, gradient in zip(params, attack_grads):
        if gradient is not None:
            attack_grad_norm_sq += gradient.detach().to(torch.float64).square().sum()
    attack_grad_norm = torch.sqrt(attack_grad_norm_sq)

    if attack_grad_norm.item() == 0.0:
        raise RuntimeError("Fixed attack gradient has zero norm.")

    # ------------------------------------------------------------
    # 4. RAW-SPACE DELTA WITH DIRECT RAW-SPACE BOUND
    # ------------------------------------------------------------
    delta_raw = nn.Parameter(torch.zeros_like(x_norm))
    optimizer = torch.optim.Adam([delta_raw], lr=args.lr)

    initial_delta_raw = delta_raw.detach().to(torch.float64)
    if initial_delta_raw.abs().max().item() != 0.0:
        raise RuntimeError("Delta did not initialize at zero.")

    # Baseline objective at delta=0.
    (
        baseline_objective,
        baseline_cosine,
        baseline_poison_loss,
        baseline_poison_norm,
        baseline_attack_norm,
    ) = compute_poison_objective(
        model,
        params,
        x_norm,
        delta_raw,
        train_std,
        x_mark,
        x_dec,
        target_raw,
        train_set,
        attack_grads,
    )

    baseline_objective_value = float(baseline_objective.detach().item())
    baseline_cosine_value = float(baseline_cosine.detach().item())
    baseline_poison_loss_value = float(baseline_poison_loss.detach().item())

    # Release the baseline higher-order graph before starting optimization.
    del (
        baseline_objective,
        baseline_cosine,
        baseline_poison_loss,
        baseline_poison_norm,
        baseline_attack_norm,
    )

    print("\nBASELINE")
    print("Attack loss:", attack_loss_value)
    print("Poison loss:", baseline_poison_loss_value)
    print("Gradient cosine:", baseline_cosine_value)
    print("Matching objective:", baseline_objective_value)
    print("Attack active parameter tensors:", attack_active_tensors)

    # ------------------------------------------------------------
    # 5. BOUNDED ADAM OPTIMIZATION
    # ------------------------------------------------------------
    history = []

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)

        (
            objective,
            cosine,
            poison_loss,
            poison_grad_norm,
            current_attack_grad_norm,
        ) = compute_poison_objective(
            model,
            params,
            x_norm,
            delta_raw,
            train_std,
            x_mark,
            x_dec,
            target_raw,
            train_set,
            attack_grads,
        )

        delta_gradient = torch.autograd.grad(
            objective,
            delta_raw,
            allow_unused=False,
            create_graph=False,
        )[0]
        check_finite(delta_gradient, "delta gradient")

        delta_gradient_norm = torch.linalg.vector_norm(delta_gradient)
        delta_raw.grad = delta_gradient.detach()

        # The only optimizer update in this experiment is to delta_raw.
        optimizer.step()

        # Project directly in raw data units; no normalized-space projection.
        with torch.no_grad():
            delta_raw.clamp_(
                min=-budget_raw_tensor,
                max=budget_raw_tensor,
            )
            check_finite(delta_raw, "delta_raw after projection")

        delta_raw_after = delta_raw.detach().to(torch.float64)
        delta_norm_after = delta_raw_after / train_std
        delta_norm_linf = float(delta_norm_after.abs().max().item())
        delta_raw_linf = float(delta_raw_after.abs().max().item())

        # Strict raw-space feasibility check. The projection limit was
        # rounded downward above to avoid exceeding the requested budget.
        if delta_raw_linf > args.delta_budget_raw:
            raise RuntimeError(
                "Raw-space L-infinity budget violated after projection: "
                f"{delta_raw_linf} > {args.delta_budget_raw}"
            )

        row = {
            "step": step,
            "objective_before_step": float(objective.detach().item()),
            "cosine_before_step": float(cosine.detach().item()),
            "poison_loss_before_step": float(poison_loss.detach().item()),
            "poison_gradient_norm": float(poison_grad_norm.detach().item()),
            "attack_gradient_norm": float(current_attack_grad_norm.detach().item()),
            "delta_gradient_norm": float(delta_gradient_norm.detach().item()),
            "delta_norm_linf_after_projection": delta_norm_linf,
            "delta_raw_linf_after_projection": delta_raw_linf,
            "raw_budget": args.delta_budget_raw,
            "normalized_budget_equivalent_exact": budget_norm_exact,
            "raw_projection_limit_applied": float(budget_raw_tensor.item()),
        }
        history.append(row)

        if step == 1 or step % max(1, args.steps // 10) == 0 or step == args.steps:
            print(
                f"step={step:5d}/{args.steps} | "
                f"J={row['objective_before_step']:.8f} | "
                f"cos={row['cosine_before_step']:.8f} | "
                f"||delta_raw||inf={delta_raw_linf:.8g}"
            )

    # ------------------------------------------------------------
    # 6. FINAL EVALUATION AT THE OPTIMIZED DELTA
    # ------------------------------------------------------------
    optimizer.zero_grad(set_to_none=True)

    (
        final_objective,
        final_cosine,
        final_poison_loss,
        final_poison_grad_norm,
        final_attack_grad_norm,
    ) = compute_poison_objective(
        model,
        params,
        x_norm,
        delta_raw,
        train_std,
        x_mark,
        x_dec,
        target_raw,
        train_set,
        attack_grads,
    )

    final_delta_gradient = torch.autograd.grad(
        final_objective,
        delta_raw,
        allow_unused=False,
        create_graph=False,
    )[0]
    check_finite(final_delta_gradient, "final delta gradient")

    delta_raw_array = (
        delta_raw.detach().to(torch.float64).cpu().numpy()
    ).astype(np.float64)
    delta_norm_array = (delta_raw_array / train_std).astype(np.float64)

    delta_norm_linf = float(np.max(np.abs(delta_norm_array)))
    delta_raw_linf = float(np.max(np.abs(delta_raw_array)))
    delta_raw_l2 = float(np.linalg.norm(delta_raw_array.reshape(-1)))

    if delta_raw_linf > args.delta_budget_raw:
        raise RuntimeError(
            f"Final raw-space budget violation: {delta_raw_linf} "
            f"> {args.delta_budget_raw}"
        )

    # ------------------------------------------------------------
    # 7. INTEGRITY AND OUTPUT VALIDATION
    # ------------------------------------------------------------
    after_digest = model_digest(model)
    model_unchanged = before_digest == after_digest

    if not model_unchanged:
        raise RuntimeError("Victim model changed during delta optimization.")
    if any(parameter.grad is not None for parameter in params):
        raise RuntimeError("Unexpected victim parameter .grad was populated.")
    if not np.isfinite(delta_norm_array).all():
        raise RuntimeError("Non-finite normalized delta.")
    if not np.isfinite(delta_raw_array).all():
        raise RuntimeError("Non-finite raw delta.")

    output_dir.mkdir(parents=True, exist_ok=False)

    np.save(output_dir / "delta_normalized.npy", delta_norm_array)
    np.save(output_dir / "delta_raw.npy", delta_raw_array)

    with open(output_dir / "optimization_history.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    with open(output_dir / "parameter_manifest.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["parameter_name", "numel"])
        for name, parameter in named_params:
            writer.writerow([name, parameter.numel()])

    objective_improved = (
        float(final_objective.detach().item()) < baseline_objective_value
    )

    report = {
        "experiment": "GM03B01R",
        "status": "COMPLETED",
        "optimization_objective_decreased": objective_improved,
        "dataset": "PEMS03",
        "model": "FEDformer",
        "seed": SEED,
        "checkpoint_epoch": 65,
        "checkpoint_sha256": checkpoint_hash,
        "sample_index": sample_index,
        "input_shape": list(x_norm.shape),
        "target_shape": list(target_raw.shape),
        "parameter_count": parameter_count,
        "training_mean_raw": mean,
        "training_std_raw": train_std,
        "delta_parameterization": "delta_raw optimized directly; delta_norm = delta_raw / training_std; x_poison_norm = x_norm + delta_norm",
        "delta_budget_definition": "raw data space",
        "delta_budget_raw": args.delta_budget_raw,
        "delta_budget_normalized_equivalent_exact": budget_norm_exact,
        "delta_budget_raw_projection_limit_applied": float(budget_raw_tensor.item()),
        "delta_normalized_linf_final": delta_norm_linf,
        "delta_raw_linf_final": delta_raw_linf,
        "delta_raw_l2_final": delta_raw_l2,
        "raw_budget_satisfied": delta_raw_linf <= args.delta_budget_raw,
        "optimization_steps": args.steps,
        "optimizer": "Adam",
        "learning_rate": args.lr,
        "baseline_poison_loss_raw": baseline_poison_loss_value,
        "attack_loss_raw": attack_loss_value,
        "baseline_gradient_cosine": baseline_cosine_value,
        "baseline_matching_objective": baseline_objective_value,
        "final_poison_loss_raw": float(final_poison_loss.detach().item()),
        "final_gradient_cosine": float(final_cosine.detach().item()),
        "final_matching_objective": float(final_objective.detach().item()),
        "final_delta_gradient_norm": float(
            torch.linalg.vector_norm(final_delta_gradient).detach().item()
        ),
        "attack_active_parameter_tensors": attack_active_tensors,
        "target_indices": TARGET_INDICES,
        "target_indices_are_provisional": True,
        "target_scale": INITIAL_TARGET_SCALE,
        "target_scale_is_provisional": True,
        "smooth_l1_beta_raw_units": SMOOTH_L1_BETA,
        "trigger": "zero-trigger placeholder",
        "victim_training": False,
        "victim_optimizer_step": False,
        "delta_optimizer_step": True,
        "optimized_parameter": "delta_raw only",
        "model_unchanged": model_unchanged,
        "model_digest_before": before_digest,
        "model_digest_after": after_digest,
        "scope": (
            "Single-window bounded raw-space delta optimization with fixed "
            "attack gradient and zero-trigger placeholder. The optimized "
            "parameter is delta_raw; model input uses delta_raw/training_std, "
            "and projection is enforced directly in raw data units. This "
            "does not complete trigger optimization or validate final "
            "provisional target semantics."
        ),
    }

    with open(output_dir / "report.json", "w") as handle:
        json.dump(report, handle, indent=2)

    with open(output_dir / "run_status.txt", "w") as handle:
        handle.write("PASS\n")

    print("\n" + "=" * 76)
    print("GM-03B-01-R REPORT")
    print(json.dumps(report, indent=2))
    print("OUTPUT:", output_dir)
    print("GM-03B-01-R COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()
