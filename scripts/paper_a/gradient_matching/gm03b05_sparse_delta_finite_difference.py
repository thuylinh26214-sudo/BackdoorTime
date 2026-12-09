import os
import sys
import csv
import json
import math
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 2026
EXPECTED_PARAMS = 13_906_278

EXPECTED_CHECKPOINT_HASH = (
    "b4f4085e1baf3f271a657b7333b0afd"
    "5683d5a8feb3127fcdc4e005626c6481c"
)

HISTORY = 12
FUTURE = 12
NUM_SENSORS = 358

FD_STEPS = [0.2, 0.1, 0.05, 0.02, 0.01]
FD_REL_TOL = 0.10
FD_REPEAT_TOL = 1e-8
GRAD_REPRO_RTOL = 1e-3
GRAD_REPRO_ATOL = 1e-8

GM04_DIR = ROOT / (
    "experiments/"
    "paper_a_gm03b04_real_dataset_sparse_delta_v1"
)

BASE_SCRIPT = ROOT / (
    "scripts/paper_a/gradient_matching/"
    "gm03b01r_raw_delta_optimization.py"
)

OUTPUT = ROOT / (
    "experiments/"
    "paper_a_gm03b05_sparse_delta_fd_v1"
)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# HELPERS
# ============================================================

def load_base():
    spec = importlib.util.spec_from_file_location(
        "gm03b01r_base",
        BASE_SCRIPT
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load base module.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def finite_or_raise(value, name):
    if not torch.isfinite(value).all():
        raise RuntimeError(
            f"Non-finite value: {name}"
        )


def scalar(value):
    return float(value.detach().item())


# ============================================================
# MAIN
# ============================================================

def main():

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing overwrite: {OUTPUT}"
        )

    report_path = GM04_DIR / "report.json"
    gradient_path = GM04_DIR / "delta_sparse_gradient.npy"

    if not report_path.is_file():
        raise FileNotFoundError(report_path)

    if not gradient_path.is_file():
        raise FileNotFoundError(gradient_path)

    with open(report_path) as f:
        previous = json.load(f)

    if previous["status"] != "PASS":
        raise RuntimeError("GM-03B-04 did not PASS.")

    if previous["window_ids"] != [4708, 4709]:
        raise RuntimeError("Unexpected window fixture.")

    if previous["support"]["selected_sensors"] != [2, 5]:
        raise RuntimeError("Unexpected sensor fixture.")

    base = load_base()
    config = base.load_default_config()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print("=" * 76)
    print("PAPER A — GM-03B-05")
    print("SPARSE DELTA FINITE-DIFFERENCE VALIDATION")
    print("=" * 76)

    print("Device:", DEVICE)

    # --------------------------------------------------------
    # 1. RECONSTRUCT EXACT GM-03B-04 DATA
    # --------------------------------------------------------

    raw = np.load(
        config.Dataset.data_filename
    )["data"]

    train_raw = raw[:int(0.6 * len(raw))]

    mean = float(
        np.asarray(
            np.mean(train_raw, axis=(0, 1))
        ).reshape(-1)[0]
    )

    train_std = float(
        np.asarray(
            np.std(train_raw, axis=(0, 1))
        ).reshape(-1)[0]
    )

    if not math.isfinite(train_std) or train_std <= 0:
        raise RuntimeError("Invalid training std.")

    train_set = base.TimeDataset(
        train_raw,
        mean,
        train_std,
        DEVICE,
        num_for_hist=HISTORY,
        num_for_futr=FUTURE
    )

    window_ids = previous["window_ids"]
    sensors = previous["support"]["selected_sensors"]

    batch = base.default_collate([
        train_set[i] for i in window_ids
    ])

    x_item, training_target, clean_target, indices = batch

    if indices.cpu().tolist() != window_ids:
        raise RuntimeError("Window indexing mismatch.")

    if not torch.equal(training_target, clean_target):
        raise RuntimeError("Clean-label invariant failed.")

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

    B = len(window_ids)
    KT = len(window_ids)
    KS = len(sensors)

    if tuple(x_norm.shape) != (B, HISTORY, NUM_SENSORS):
        raise RuntimeError("Unexpected input dimensions.")

    if tuple(target_raw.shape) != (B, FUTURE, NUM_SENSORS):
        raise RuntimeError("Unexpected target dimensions.")

    # --------------------------------------------------------
    # 2. LOAD FROZEN CHECKPOINT
    # --------------------------------------------------------

    checkpoint_hash = base.sha256_file(
        base.CHECKPOINT
    )

    if checkpoint_hash != EXPECTED_CHECKPOINT_HASH:
        raise RuntimeError("Checkpoint hash mismatch.")

    checkpoint = torch.load(
        base.CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    if checkpoint.get("seed") != SEED:
        raise RuntimeError("Checkpoint seed mismatch.")

    if checkpoint.get("epoch") != 65:
        raise RuntimeError("Checkpoint epoch mismatch.")

    model = base.FEDformer(config.Model).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    parameter_count = sum(
        p.numel() for p in params
    )

    if parameter_count != EXPECTED_PARAMS:
        raise RuntimeError("Model parameter mismatch.")

    model_before = base.model_digest(model)

    # --------------------------------------------------------
    # 3. FIXED ATTACK GRADIENT
    # --------------------------------------------------------

    operator = base.ScaleTargetOperator(
        num_variables=NUM_SENSORS,
        target_indices=previous["target_indices"],
        initial_scale=previous["target_scale"]
    ).to(DEVICE)

    target_attack = operator(target_raw)

    x_mark = torch.zeros(
        B, HISTORY, 4, device=DEVICE
    )

    x_dec = torch.zeros_like(target_raw)

    # IMPORTANT:
    # This reproduces the GM-03B-04 zero-trigger
    # placeholder, not a finalized trigger.

    zero_trigger = torch.zeros_like(x_norm)
    x_attack = x_norm + zero_trigger

    attack_prediction = base.predict_raw(
        model,
        x_attack,
        x_mark,
        x_dec,
        train_set
    )

    attack_loss = F.smooth_l1_loss(
        attack_prediction,
        target_attack,
        reduction="mean",
        beta=base.SMOOTH_L1_BETA
    )

    finite_or_raise(attack_loss, "attack loss")

    attack_grads_raw = torch.autograd.grad(
        attack_loss,
        params,
        allow_unused=True,
        create_graph=False
    )

    attack_grads = tuple(
        None if g is None else g.detach()
        for g in attack_grads_raw
    )

    # --------------------------------------------------------
    # 4. SPARSE-TO-DENSE MAPPING
    # --------------------------------------------------------

    def scatter_delta(delta_sparse):

        dense = torch.zeros_like(x_norm)

        for k in range(KT):
            for s, sensor in enumerate(sensors):

                dense[k, :, sensor] = (
                    delta_sparse[k, s, 0, :]
                )

        return dense

    # --------------------------------------------------------
    # 5. OBJECTIVE FUNCTION
    # --------------------------------------------------------

    def evaluate_objective(
        delta_sparse,
        create_graph
    ):

        delta_dense_raw = scatter_delta(
            delta_sparse
        )

        delta_normalized = (
            delta_dense_raw / train_std
        )

        x_poison = (
            x_norm + delta_normalized
        )

        prediction = base.predict_raw(
            model,
            x_poison,
            x_mark,
            x_dec,
            train_set
        )

        poison_loss = F.smooth_l1_loss(
            prediction,
            target_raw,
            reduction="mean",
            beta=base.SMOOTH_L1_BETA
        )

        finite_or_raise(
            poison_loss,
            "poison loss"
        )

        poison_grads = torch.autograd.grad(
            poison_loss,
            params,
            allow_unused=True,
            create_graph=create_graph
        )

        cosine, _, _ = base.gradient_cosine(
            poison_grads,
            attack_grads,
            params
        )

        objective = 1.0 - cosine

        finite_or_raise(
            objective,
            "matching objective"
        )

        return objective

    # --------------------------------------------------------
    # 6. AUTODIFF SPARSE GRADIENT
    # --------------------------------------------------------

    delta_zero = torch.zeros(
        KT, KS, 1, HISTORY,
        dtype=torch.float32,
        device=DEVICE,
        requires_grad=True
    )

    objective_zero = evaluate_objective(
        delta_zero,
        create_graph=True
    )

    delta_gradient = torch.autograd.grad(
        objective_zero,
        delta_zero,
        allow_unused=False,
        create_graph=False
    )[0]

    finite_or_raise(
        delta_gradient,
        "autodiff sparse gradient"
    )

    gradient_norm = torch.linalg.vector_norm(
        delta_gradient
    )

    gradient_norm_value = scalar(gradient_norm)

    if gradient_norm_value <= 0:
        raise RuntimeError("Sparse gradient is zero.")

    # Compare with the saved GM-03B-04 gradient.
    saved_gradient = torch.from_numpy(
        np.load(gradient_path)
    ).to(
        device=DEVICE,
        dtype=torch.float32
    )

    if tuple(saved_gradient.shape) != tuple(delta_gradient.shape):
        raise RuntimeError("Saved gradient shape mismatch.")

    gradient_reproduction = torch.allclose(
        delta_gradient.detach(),
        saved_gradient,
        rtol=GRAD_REPRO_RTOL,
        atol=GRAD_REPRO_ATOL
    )

    # Unit direction of the analytical gradient.
    direction = (
        delta_gradient.detach() / gradient_norm
    )

    analytic_directional = scalar(
        (delta_gradient.detach() * direction).sum()
    )

    # --------------------------------------------------------
    # 7. OBJECTIVE REPEATABILITY
    # --------------------------------------------------------

    delta_constant = torch.zeros_like(
        delta_zero.detach()
    )

    repeat_a = scalar(
        evaluate_objective(
            delta_constant,
            create_graph=False
        )
    )

    repeat_b = scalar(
        evaluate_objective(
            delta_constant,
            create_graph=False
        )
    )

    repeat_spread = abs(repeat_a - repeat_b)

    # --------------------------------------------------------
    # 8. FIVE-POINT CENTRAL FINITE DIFFERENCE
    # --------------------------------------------------------

    fd_rows = []

    def objective_scalar(delta_value):

        result = evaluate_objective(
            delta_value,
            create_graph=False
        )

        value = scalar(result)

        del result

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        return value

    for h in FD_STEPS:

        fm2 = objective_scalar(
            delta_constant - 2.0 * h * direction
        )

        fm1 = objective_scalar(
            delta_constant - h * direction
        )

        fp1 = objective_scalar(
            delta_constant + h * direction
        )

        fp2 = objective_scalar(
            delta_constant + 2.0 * h * direction
        )

        # Fourth-order five-point central derivative.
        fd5 = (
            fm2 - 8.0 * fm1
            + 8.0 * fp1 - fp2
        ) / (12.0 * h)

        # Two-point derivative, for comparison.
        fd2 = (
            fp1 - fm1
        ) / (2.0 * h)

        relative_error = abs(
            fd5 - analytic_directional
        ) / max(
            abs(fd5),
            abs(analytic_directional),
            1e-12
        )

        row = {
            "h": h,
            "f_minus_2h": fm2,
            "f_minus_h": fm1,
            "f_plus_h": fp1,
            "f_plus_2h": fp2,
            "autograd_directional": analytic_directional,
            "finite_difference_5point": fd5,
            "finite_difference_2point": fd2,
            "relative_error": relative_error,
            "sign_agreement": (
                fd5 * analytic_directional > 0
            )
        }

        fd_rows.append(row)

        print(
            f"h={h:.5f} | "
            f"autograd={analytic_directional:.10e} | "
            f"FD5={fd5:.10e} | "
            f"relative_error={relative_error:.6f}"
        )

    best_row = min(
        fd_rows,
        key=lambda row: row["relative_error"]
    )

    finite_difference_verified = (
        best_row["relative_error"] <= FD_REL_TOL
        and repeat_spread <= FD_REPEAT_TOL
        and any(row["sign_agreement"] for row in fd_rows)
    )

    # --------------------------------------------------------
    # 9. INTEGRITY
    # --------------------------------------------------------

    model_after = base.model_digest(model)

    model_unchanged = (
        model_before == model_after
    )

    parameter_grads_empty = all(
        p.grad is None for p in params
    )

    checks = {
        "checkpoint_hash": (
            checkpoint_hash == EXPECTED_CHECKPOINT_HASH
        ),
        "parameter_count": (
            parameter_count == EXPECTED_PARAMS
        ),
        "gradient_finite": bool(
            torch.isfinite(delta_gradient).all()
        ),
        "gradient_nonzero": (
            gradient_norm_value > 0
        ),
        "gradient_reproduced": gradient_reproduction,
        "finite_difference_verified": finite_difference_verified,
        "objective_repeatability": (
            repeat_spread <= FD_REPEAT_TOL
        ),
        "model_unchanged": model_unchanged,
        "victim_parameter_grads_empty": parameter_grads_empty,
    }

    status = (
        "PASS"
        if all(checks.values())
        else "INCONCLUSIVE"
    )

    # --------------------------------------------------------
    # 10. REPORT
    # --------------------------------------------------------

    report = {
        "experiment": "GM03B05",
        "status": status,

        "dataset": "PEMS03",
        "model": "FEDformer",
        "seed": SEED,
        "device": str(DEVICE),

        "checkpoint_sha256": checkpoint_hash,
        "parameter_count": parameter_count,

        "window_ids": window_ids,
        "sensor_ids": sensors,

        "input_shape": list(x_norm.shape),
        "sparse_delta_shape": list(delta_zero.shape),

        "training_std_raw": train_std,

        "objective_at_zero": scalar(objective_zero),
        "objective_repeat_spread": repeat_spread,

        "delta_gradient_norm": gradient_norm_value,
        "delta_gradient_reproduced": gradient_reproduction,

        "autograd_directional_derivative": (
            analytic_directional
        ),

        "finite_difference_steps": FD_STEPS,
        "finite_difference_relative_tolerance": FD_REL_TOL,
        "best_finite_difference_h": best_row["h"],
        "best_relative_error": best_row["relative_error"],
        "finite_difference_results": fd_rows,

        "zero_trigger_placeholder": True,
        "trigger_finalized": False,

        "delta_budget_selected": False,
        "delta_budget_raw": None,
        "delta_optimizer_created": False,
        "delta_optimizer_step": False,
        "victim_training": False,

        "model_digest_before": model_before,
        "model_digest_after": model_after,

        "checks": checks,

        "scope": (
            "Sparse raw-delta numerical validation on the exact "
            "GM03B04 real-data fixture. The attack input retains "
            "the zero-trigger placeholder. This validates the "
            "current provisional objective only, not the finalized "
            "trigger-aware Equation (2). No optimization or "
            "victim training is performed."
        )
    }

    # --------------------------------------------------------
    # 11. SAVE ARTIFACTS
    # --------------------------------------------------------

    OUTPUT.mkdir(parents=True, exist_ok=False)

    np.save(
        OUTPUT / "delta_gradient_recomputed.npy",
        delta_gradient.detach().cpu().numpy()
    )

    np.save(
        OUTPUT / "direction.npy",
        direction.detach().cpu().numpy()
    )

    with open(
        OUTPUT / "finite_difference_audit.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(fd_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(fd_rows)

    with open(
        OUTPUT / "report.json",
        "w"
    ) as f:
        json.dump(report, f, indent=2)

    with open(
        OUTPUT / "run_status.txt",
        "w"
    ) as f:
        f.write(status + "\n")

    print("\n" + "=" * 76)
    print("GM-03B-05 REPORT")
    print(json.dumps(report, indent=2))
    print("OUTPUT:", OUTPUT)
    print("GM-03B-05:", status)
    print("=" * 76)

    if status != "PASS":
        raise RuntimeError(
            "GM-03B-05 numerical validation is inconclusive."
        )


if __name__ == "__main__":
    main()
