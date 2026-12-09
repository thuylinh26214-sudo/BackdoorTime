import os
import sys
import json
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import default_collate
from run import parser_args
from dataset import TimeDataset
from forecast_models import FEDformer
from gm02_functional_targets import ScaleTargetOperator


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 2026
EXPECTED_PARAMS = 13_906_278

EXPECTED_HASH = (
    "b4f4085e1baf3f271a657b7333b0afd"
    "5683d5a8feb3127fcdc4e005626c6481c"
)

TARGETS = [0, 17, 100, 357]
INITIAL_SCALE = 1.3

FD_STEPS = [2e-1, 1e-1, 5e-2, 2e-2, 1e-2]
FD_REL_TOL = 0.10
FD_REPEAT_TOL = 1e-8

CHECKPOINT = Path(
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

INDEX_PATH = Path(
    "experiments/clean_gradient_subspace_v2/"
    "sample_indices.npy"
)

OUTPUT = Path(
    "experiments/"
    "paper_a_gm03a_fd2_numerical_validation_v1"
)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def model_digest(model):
    h = hashlib.sha256()

    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(
            tensor.detach().cpu().contiguous()
            .numpy().tobytes()
        )

    return h.hexdigest()


def predict_raw(model, x, x_mark, x_dec, dataset):
    output = model(x, x_mark, x_dec, None)
    return dataset.denormalize(output)


def check_finite(value, name):
    if not torch.isfinite(value).all():
        raise RuntimeError(f"Non-finite: {name}")


def gradient_cosine(g1, g2, params, graph=False):
    # Accumulate large parameter-vector products in float64.
    # Original model and gradient tensors remain float32.

    dot = torch.zeros(
        (), dtype=torch.float64, device=DEVICE
    )
    n1 = torch.zeros(
        (), dtype=torch.float64, device=DEVICE
    )
    n2 = torch.zeros(
        (), dtype=torch.float64, device=DEVICE
    )

    for p, a, b in zip(params, g1, g2):

        if a is None:
            a64 = torch.zeros_like(
                p, dtype=torch.float64
            )
        else:
            if not graph:
                a = a.detach()
            a64 = a.to(torch.float64)

        if b is None:
            b64 = torch.zeros_like(
                p, dtype=torch.float64
            )
        else:
            if not graph:
                b = b.detach()
            b64 = b.to(torch.float64)

        dot = dot + torch.sum(a64 * b64)
        n1 = n1 + torch.sum(a64.square())
        n2 = n2 + torch.sum(b64.square())

    cosine = dot / (
        torch.sqrt(n1 * n2) + 1e-30
    )

    return cosine, torch.sqrt(n1), torch.sqrt(n2)

def cosine_objective(g1, g2, params):
    cosine, _, _ = gradient_cosine(
        g1, g2, params, graph=False
    )
    return 1.0 - cosine


def compute_poison_gradient(
    model, params, x_input, x_mark, x_dec,
    target, dataset
):
    prediction = predict_raw(
        model, x_input, x_mark, x_dec, dataset
    )

    loss = F.smooth_l1_loss(
        prediction,
        target,
        reduction="mean",
        beta=1.0
    )

    grads = torch.autograd.grad(
        loss,
        params,
        allow_unused=True
    )

    return grads, loss.detach()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)
    print("PAPER A — GM-03A DELTA GRADIENT PREFLIGHT")
    print("=" * 76)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUTPUT}"
        )

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        print(
            "GPU free GiB:",
            torch.cuda.mem_get_info()[0] / 1024**3
        )

    # --------------------------------------------------------
    # 1. DATA
    # --------------------------------------------------------

    config = parser_args()

    assert config.dataset == "PEMS03"
    assert config.model_name == "FEDformer"

    raw = np.load(
        config.Dataset.data_filename
    )["data"]

    train_raw = raw[:int(0.6 * len(raw))]

    mean = np.mean(train_raw, axis=(0, 1))
    std = np.std(train_raw, axis=(0, 1))

    if len(mean.shape) == 1:
        mean = mean[0]
        std = std[0]

    train_set = TimeDataset(
        train_raw,
        mean,
        std,
        DEVICE,
        num_for_hist=12,
        num_for_futr=12
    )

    indices = np.load(INDEX_PATH).astype(np.int64)

    assert indices.shape == (320,)

    sample_index = int(indices[0])

    batch = default_collate([
        train_set[sample_index]
    ])

    x_raw, y_raw, clean_y, _ = batch

    assert torch.equal(y_raw, clean_y)

    x = (
        x_raw.squeeze(2)
        .to(DEVICE)
        .permute(0, 2, 1)
        .contiguous()
    )

    target = (
        clean_y.to(DEVICE)
        .permute(0, 2, 1)
        .contiguous()
    )

    assert x.shape == (1, 12, 358)
    assert target.shape == (1, 12, 358)

    x_mark = torch.zeros(
        1, 12, 4, device=DEVICE
    )

    x_dec = torch.zeros_like(target)

    # --------------------------------------------------------
    # 2. CHECKPOINT
    # --------------------------------------------------------

    checkpoint_hash = sha256_file(CHECKPOINT)

    if checkpoint_hash != EXPECTED_HASH:
        raise RuntimeError("Checkpoint SHA256 mismatch")

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    assert checkpoint["seed"] == SEED
    assert checkpoint["epoch"] == 65

    model = FEDformer(config.Model).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    named_params = [
        (name, p)
        for name, p in model.named_parameters()
        if p.requires_grad
    ]

    names = [name for name, _ in named_params]
    params = [p for _, p in named_params]

    P = sum(p.numel() for p in params)

    assert P == EXPECTED_PARAMS

    before_digest = model_digest(model)

    print("Sample:", sample_index)
    print("Parameters:", P)
    print("Checkpoint:", checkpoint_hash)

    # --------------------------------------------------------
    # 3. FUNCTIONAL TARGET
    # --------------------------------------------------------

    operator = ScaleTargetOperator(
        num_variables=358,
        target_indices=TARGETS,
        initial_scale=INITIAL_SCALE
    ).to(DEVICE)

    target_atk = operator(target)

    # --------------------------------------------------------
    # 4. LEARNABLE DELTA
    # --------------------------------------------------------

    delta = torch.zeros_like(
        x,
        requires_grad=True
    )

    # Diagnostic only. No budget or optimizer update.
    x_poison = x + delta

    # Trigger remains an explicit placeholder.
    zero_trigger = torch.zeros_like(x)
    x_attack = x + zero_trigger

    # --------------------------------------------------------
    # 5. CLEAN AND ATTACK GRADIENTS
    # --------------------------------------------------------

    pred_poison = predict_raw(
        model, x_poison, x_mark, x_dec, train_set
    )

    pred_attack = predict_raw(
        model, x_attack, x_mark, x_dec, train_set
    )

    clean_loss = F.smooth_l1_loss(
        pred_poison,
        target,
        reduction="mean",
        beta=1.0
    )

    attack_loss = F.smooth_l1_loss(
        pred_attack,
        target_atk,
        reduction="mean",
        beta=1.0
    )

    clean_grads = torch.autograd.grad(
        clean_loss,
        params,
        allow_unused=True,
        create_graph=True,
        retain_graph=True
    )

    attack_grads = torch.autograd.grad(
        attack_loss,
        params,
        allow_unused=True,
        create_graph=False,
        retain_graph=True
    )

    # Attack gradient is the fixed matching target
    # during this delta-gradient diagnostic.
    attack_grads = tuple(
        None if g is None else g.detach()
        for g in attack_grads
    )

    # --------------------------------------------------------
    # 6. GRADIENT-MATCHING OBJECTIVE
    # --------------------------------------------------------

    cosine, poison_norm, attack_norm = gradient_cosine(
        clean_grads,
        attack_grads,
        params,
        graph=True
    )

    matching_objective = 1.0 - cosine

    check_finite(matching_objective, "matching objective")

    # --------------------------------------------------------
    # 7. ACTUAL EQUATION (2) DERIVATIVE
    # --------------------------------------------------------

    delta_grad = torch.autograd.grad(
        matching_objective,
        delta,
        allow_unused=True
    )[0]

    if delta_grad is None:
        raise RuntimeError(
            "Delta gradient is disconnected"
        )

    check_finite(delta_grad, "delta gradient")

    delta_grad_norm = torch.linalg.vector_norm(
        delta_grad
    ).item()

    # --------------------------------------------------------
    # 8. HIGH-PRECISION FIVE-POINT FINITE DIFFERENCE

    print("\nChecking objective repeatability...")

    # Reproducible unit direction for directional derivative.
    torch.manual_seed(SEED + 1)

    direction = torch.randn_like(x)
    direction = direction / torch.linalg.vector_norm(
        direction
    ).clamp_min(1e-12)

    # High-precision directional derivative from autograd.
    autodiff_directional = torch.sum(
        delta_grad.detach().to(torch.float64)
        * direction.to(torch.float64)
    ).item()

    def objective_at(alpha):
        x_probe = x + alpha * direction

        grads_probe, _ = compute_poison_gradient(
            model,
            params,
            x_probe,
            x_mark,
            x_dec,
            target,
            train_set
        )

        return cosine_objective(
            grads_probe,
            attack_grads,
            params
        ).item()

    repeated_values = [
        objective_at(0.0)
        for _ in range(3)
    ]

    repeat_spread = (
        max(repeated_values) - min(repeated_values)
    )

    print("Objective repeat spread:", repeat_spread)

    fd_rows = []

    for h in FD_STEPS:

        fm2 = objective_at(-2.0 * h)
        fm1 = objective_at(-h)
        fp1 = objective_at(h)
        fp2 = objective_at(2.0 * h)

        fd5 = (
            fm2 - 8.0 * fm1
            + 8.0 * fp1 - fp2
        ) / (12.0 * h)

        fd2 = (fp1 - fm1) / (2.0 * h)

        abs_error = abs(
            fd5 - autodiff_directional
        )

        relative_error = abs_error / max(
            abs(fd5),
            abs(autodiff_directional),
            1e-12
        )

        sign_agreement = (
            fd5 * autodiff_directional > 0
        )

        row = {
            "h": h,
            "f_minus_2h": fm2,
            "f_minus_h": fm1,
            "f_plus_h": fp1,
            "f_plus_2h": fp2,
            "autograd_directional": autodiff_directional,
            "finite_difference_5point": fd5,
            "finite_difference_2point": fd2,
            "absolute_error": abs_error,
            "relative_error": relative_error,
            "sign_agreement": sign_agreement
        }

        fd_rows.append(row)

        print(
            f"h={h:.3e} | "
            f"AD={autodiff_directional:.8e} | "
            f"FD5={fd5:.8e} | "
            f"relative error={relative_error:.6e}"
        )

    best_row = min(
        fd_rows,
        key=lambda r: r["relative_error"]
    )

    finite_difference_verified = bool(
        best_row["relative_error"] <= FD_REL_TOL
        and best_row["sign_agreement"]
        and repeat_spread <= FD_REPEAT_TOL
    )

    fd_status = (
        "PASS" if finite_difference_verified
        else "INCONCLUSIVE"
    )

    print("\\nFinite difference status:", fd_status)
    print("Best h:", best_row["h"])
    print("Best relative error:", best_row["relative_error"])

    # 9. INTEGRITY
    # --------------------------------------------------------

    after_digest = model_digest(model)

    model_unchanged = (
        before_digest == after_digest
    )

    if not model_unchanged:
        raise RuntimeError("Model changed unexpectedly")

    if any(p.grad is not None for p in params):
        raise RuntimeError("Unexpected parameter .grad")

    if not torch.isfinite(delta_grad).all():
        raise RuntimeError("Invalid delta gradient")

    # --------------------------------------------------------
    # 10. REPORT
    # --------------------------------------------------------

    report = {
        "experiment": "GM03A",
        "status": fd_status,

        "dataset": "PEMS03",
        "model": "FEDformer",
        "seed": SEED,
        "checkpoint_epoch": 65,
        "checkpoint_sha256": checkpoint_hash,

        "sample_index": sample_index,
        "parameter_count": P,

        "input_shape": list(x.shape),
        "target_shape": list(target.shape),

        "target_indices": TARGETS,
        "target_indices_are_provisional": True,
        "initial_scale": INITIAL_SCALE,

        "clean_loss": float(clean_loss.detach()),
        "attack_loss": float(attack_loss.detach()),

        "poison_gradient_norm": float(poison_norm.detach()),
        "attack_gradient_norm": float(attack_norm.detach()),

        "gradient_cosine": float(cosine.detach()),
        "matching_objective": float(
            matching_objective.detach()
        ),

        "delta_requires_grad": delta.requires_grad,
        "delta_gradient_finite": bool(
            torch.isfinite(delta_grad).all()
        ),
        "delta_gradient_norm": delta_grad_norm,

        "autograd_directional_derivative":
            autodiff_directional,

        "finite_difference_steps": FD_STEPS,
        "finite_difference_verified": finite_difference_verified,
        "finite_difference_relative_tolerance": FD_REL_TOL,
        "objective_repeat_spread": repeat_spread,
        "objective_repeat_tolerance": FD_REPEAT_TOL,
        "best_finite_difference_relative_error":
            best_row["relative_error"],
        "best_finite_difference_h": best_row["h"],
        "finite_difference_results": fd_rows,

        "model_unchanged": model_unchanged,
        "victim_training": False,
        "victim_optimizer_step": False,
        "delta_optimizer_step": False,

        "zero_trigger_placeholder": True,
        "delta_initialized_zero": True,
        "perturbation_budget_enforced": False,

        "scope": (
            "Single-window Equation (2) delta-gradient "
            "preflight with zero-trigger placeholder. "
            "No perturbation optimization."
        )
    }

    OUTPUT.mkdir(parents=True)

    with open(OUTPUT / "report.json", "w") as f:
        json.dump(report, f, indent=2)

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

    with open(OUTPUT / "parameter_manifest.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["parameter_name", "numel"])

        for name, p in named_params:
            writer.writerow([name, p.numel()])

    print("\n" + "=" * 76)
    print("GM-03A REPORT")
    print("=" * 76)
    print(json.dumps(report, indent=2))
    print("\nOUTPUT:", OUTPUT)
    print("GM-03A COMPLETE")


if __name__ == "__main__":
    main()
