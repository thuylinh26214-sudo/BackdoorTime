import os
import sys
import json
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


SEED = 2026
EXPECTED_PARAMS = 13_906_278

EXPECTED_CHECKPOINT_HASH = (
    "b4f4085e1baf3f271a657b7333b0afd"
    "5683d5a8feb3127fcdc4e005626c6481c"
)

TARGETS = [0, 17, 100, 357]
INITIAL_SCALE = 1.3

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
    "paper_a_gm02a_sensitivity_diagnostic_v1"
)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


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


def check_finite(value, name):
    if not torch.isfinite(value).all():
        raise RuntimeError(f"Non-finite: {name}")


def predict_raw(model, x, x_mark, x_dec, train_set):
    output = model(x, x_mark, x_dec, None)
    return train_set.denormalize(output)


def main():

    print("=" * 76)
    print("GM-02A-INT REAL DATA INTEGRATION")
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

    # --------------------------------------------------
    # 1. CONFIGURATION AND DATA
    # --------------------------------------------------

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

    assert 0 <= sample_index < len(train_set)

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

    # --------------------------------------------------
    # 2. CHECKPOINT
    # --------------------------------------------------

    checkpoint_hash = sha256_file(CHECKPOINT)

    if checkpoint_hash != EXPECTED_CHECKPOINT_HASH:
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

    # --------------------------------------------------
    # 3. FUNCTIONAL TARGET
    # --------------------------------------------------

    operator = ScaleTargetOperator(
        num_variables=358,
        target_indices=TARGETS,
        initial_scale=INITIAL_SCALE
    ).to(DEVICE)

    target_atk = operator(target)

    torch.testing.assert_close(
        target_atk[..., TARGETS],
        INITIAL_SCALE * target[..., TARGETS]
    )

    mask = ~operator.target_mask

    torch.testing.assert_close(
        target_atk[..., mask],
        target[..., mask]
    )

    assert torch.equal(
        target,
        clean_y.to(DEVICE).permute(0, 2, 1)
    )

    # --------------------------------------------------
    # 4. RAW SPACE LOSSES
    # --------------------------------------------------

    zero_delta = torch.zeros_like(x)
    zero_trigger = torch.zeros_like(x)

    # Explicitly zero perturbation for this diagnostic.
    x_poison = x + zero_delta

    # Trigger generator is not implemented yet.
    x_attack = x + zero_trigger

    pred_clean = predict_raw(
        model, x_poison, x_mark, x_dec, train_set
    )

    clean_loss = F.smooth_l1_loss(
        pred_clean,
        target,
        reduction="mean",
        beta=1.0
    )

    pred_attack = predict_raw(
        model, x_attack, x_mark, x_dec, train_set
    )

    attack_loss = F.smooth_l1_loss(
        pred_attack,
        target_atk,
        reduction="mean",
        beta=1.0
    )

    check_finite(clean_loss, "clean loss")
    check_finite(attack_loss, "attack loss")

    # --------------------------------------------------
    # 5. SMOOTH L1 SENSITIVITY DIAGNOSTIC
    # --------------------------------------------------

    residual_clean = (
        pred_attack.detach() - target.detach()
    ).abs()[..., TARGETS]

    residual_attack = (
        pred_attack.detach() - target_atk.detach()
    ).abs()[..., TARGETS]

    signed_clean_residual = (
        pred_clean.detach() - target.detach()
    )[..., TARGETS]

    signed_attack_residual = (
        pred_attack.detach() - target_atk.detach()
    )[..., TARGETS]

    sign_flip_mask = (
        torch.sign(signed_clean_residual)
        != torch.sign(signed_attack_residual)
    )

    sign_flip_fraction = (
        sign_flip_mask.float().mean().item()
    )

    clean_positive_fraction = (
        (signed_clean_residual > 0).float().mean().item()
    )

    attack_positive_fraction = (
        (signed_attack_residual > 0).float().mean().item()
    )

    print("Residual sign flip fraction:", sign_flip_fraction)

    inside_clean = (
        residual_clean < 1.0
    ).float().mean().item()

    inside_attack = (
        residual_attack < 1.0
    ).float().mean().item()

    print("\nSMOOTH L1 DIAGNOSTIC")
    print("Clean residual inside beta:", inside_clean)
    print("Attack residual inside beta:", inside_attack)

    # --------------------------------------------------
    # 6. DIRECT OPERATOR GRADIENT
    # --------------------------------------------------

    direct_psi_grad = torch.autograd.grad(
        attack_loss,
        operator.log_scale,
        retain_graph=True,
        allow_unused=True
    )[0]

    # --------------------------------------------------
    # 7. FULL PARAMETER GRADIENTS
    # --------------------------------------------------

    poison_grads = torch.autograd.grad(
        clean_loss,
        params,
        allow_unused=True,
        create_graph=False
    )

    attack_grads = torch.autograd.grad(
        attack_loss,
        params,
        allow_unused=True,
        create_graph=True
    )

    poison_active = sum(
        g is not None for g in poison_grads
    )

    attack_active = sum(
        g is not None for g in attack_grads
    )

    # --------------------------------------------------
    # 8. FULL GRADIENT COSINE
    # --------------------------------------------------

    dot = torch.zeros((), device=DEVICE)
    poison_norm_sq = torch.zeros((), device=DEVICE)
    attack_norm_sq = torch.zeros((), device=DEVICE)

    for param, gp, ga in zip(
        params, poison_grads, attack_grads
    ):

        if gp is None:
            gp = torch.zeros_like(param)
        else:
            gp = gp.detach()

        if ga is None:
            ga = torch.zeros_like(param)

        dot = dot + torch.sum(gp * ga)

        poison_norm_sq += gp.square().sum()
        attack_norm_sq += ga.square().sum()

    poison_norm = torch.sqrt(poison_norm_sq)
    attack_norm = torch.sqrt(attack_norm_sq)

    gradient_diff_sq = torch.zeros(
        (), device=DEVICE, dtype=torch.float64
    )

    for param, gp, ga in zip(
        params, poison_grads, attack_grads
    ):

        gp0 = (
            torch.zeros_like(param)
            if gp is None else gp.detach()
        )

        ga0 = (
            torch.zeros_like(param)
            if ga is None else ga.detach()
        )

        gradient_diff_sq += (
            ga0 - gp0
        ).double().square().sum()

    gradient_diff_norm = torch.sqrt(
        gradient_diff_sq
    ).item()

    relative_gradient_diff = (
        gradient_diff_norm /
        (poison_norm.detach().item() + 1e-12)
    )

    cosine = dot / (
        poison_norm * attack_norm + 1e-12
    )

    check_finite(cosine, "gradient cosine")

    # --------------------------------------------------
    # 9. MIXED SECOND-ORDER DERIVATIVE
    # --------------------------------------------------

    mixed_grad = torch.autograd.grad(
        cosine,
        operator.log_scale,
        allow_unused=True
    )[0]

    if mixed_grad is None:
        mixed_norm = 0.0
        mixed_finite = True
    else:
        check_finite(mixed_grad, "mixed derivative")
        mixed_norm = torch.linalg.vector_norm(
            mixed_grad
        ).item()
        mixed_finite = True

    if direct_psi_grad is None:
        direct_psi_norm = 0.0
    else:
        check_finite(direct_psi_grad, "direct psi gradient")
        direct_psi_norm = torch.linalg.vector_norm(
            direct_psi_grad
        ).item()

    # --------------------------------------------------
    # 10. INTEGRITY
    # --------------------------------------------------

    after_digest = model_digest(model)

    model_unchanged = (
        before_digest == after_digest
    )

    if not model_unchanged:
        raise RuntimeError("Model changed unexpectedly")

    if any(p.grad is not None for p in params):
        raise RuntimeError("Unexpected .grad accumulation")

    # --------------------------------------------------
    # 11. REPORT
    # --------------------------------------------------

    mixed_nonzero = mixed_norm > 1e-12

    status = (
        "PASS"
        if mixed_finite and mixed_nonzero
        else "BLOCKED_SMOOTH_L1_GRADIENT_SENSITIVITY"
    )

    report = {
        "experiment": "GM02A_INT",
        "status": status,

        "dataset": "PEMS03",
        "model": "FEDformer",
        "checkpoint_epoch": 65,
        "checkpoint_sha256": checkpoint_hash,

        "sample_index": sample_index,
        "parameter_count": P,

        "input_shape": list(x.shape),
        "target_shape": list(target.shape),

        "operator": "ScaleTargetOperator",
        "target_indices": TARGETS,
        "target_indices_are_provisional": True,
        "initial_scale": INITIAL_SCALE,

        "clean_loss": float(clean_loss.detach()),
        "attack_loss": float(attack_loss.detach()),

        "smooth_l1_beta": 1.0,
        "clean_inside_beta_fraction": inside_clean,
        "attack_inside_beta_fraction": inside_attack,

        "poison_active_tensors": poison_active,
        "attack_active_tensors": attack_active,

        "poison_gradient_norm": float(poison_norm.detach()),
        "attack_gradient_norm": float(attack_norm.detach()),

        "full_gradient_cosine": float(cosine.detach()),

        "residual_sign_flip_fraction": sign_flip_fraction,
        "clean_positive_residual_fraction": clean_positive_fraction,
        "attack_positive_residual_fraction": attack_positive_fraction,

        "gradient_difference_norm": gradient_diff_norm,
        "relative_gradient_difference": relative_gradient_diff,

        "direct_psi_gradient_norm": direct_psi_norm,
        "mixed_gradient_psi_norm": mixed_norm,
        "mixed_gradient_finite": mixed_finite,
        "mixed_gradient_nonzero": mixed_nonzero,

        "model_unchanged": model_unchanged,
        "optimizer_step": False,
        "victim_training": False,

        "zero_delta_placeholder": True,
        "zero_trigger_placeholder": True,

        "scope": (
            "Real-data functional-target integration diagnostic; "
            "not full Equation (2) optimization"
        )
    }

    OUTPUT.mkdir(parents=True)

    with open(OUTPUT / "report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 76)
    print("GM-02A-INT REPORT")
    print("=" * 76)

    print(json.dumps(report, indent=2))

    print("\nOutput:", OUTPUT)
    print("GM-02A-INT:", status)


if __name__ == "__main__":
    main()
