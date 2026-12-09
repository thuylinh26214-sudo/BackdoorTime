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


SEED = 2026
EXPECTED_PARAMS = 13_906_278

CHECKPOINT = (
    ROOT / "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

INDEX_PATH = (
    ROOT / "experiments/clean_gradient_subspace_v2/"
    "sample_indices.npy"
)

OUTPUT = (
    ROOT / "experiments/"
    "paper_a_gm01_preflight_v1"
)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)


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


def check_finite(tensor, name):
    if not torch.isfinite(tensor).all():
        raise RuntimeError(
            f"Non-finite tensor: {name}"
        )


def main():

    print("=" * 72)
    print("PAPER A — GM-01 DIFFERENTIABLE GRADIENT PREFLIGHT")
    print("=" * 72)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUTPUT}"
        )

    for path in [CHECKPOINT, INDEX_PATH]:
        if not path.is_file():
            raise FileNotFoundError(path)

    config = parser_args()

    assert config.dataset == "PEMS03"
    assert config.model_name == "FEDformer"

    print("Dataset:", config.dataset)
    print("Model:", config.model_name)
    print("Device:", DEVICE)

    # --------------------------------------------------
    # 1. LOAD DATA — SAME PREPROCESSING AS V2
    # --------------------------------------------------

    raw_data = np.load(
        config.Dataset.data_filename
    )["data"]

    train_end = int(0.6 * len(raw_data))
    train_raw = raw_data[:train_end]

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

    if len(indices) != 320:
        raise RuntimeError("Unexpected V2 index count")

    sample_index = int(indices[0])

    batch = default_collate([
        train_set[sample_index]
    ])

    x_raw, y_raw, clean_y_raw, returned_indices = batch

    if not torch.equal(y_raw, clean_y_raw):
        raise RuntimeError(
            "Clean-label equality check failed"
        )

    x = (
        x_raw.squeeze(2)
        .to(DEVICE)
        .permute(0, 2, 1)
        .contiguous()
    )

    target = (
        clean_y_raw.to(DEVICE)
        .permute(0, 2, 1)
        .contiguous()
    )

    x_mark = torch.zeros(
        x.shape[0],
        x.shape[1],
        4,
        device=DEVICE
    )

    x_dec = torch.zeros_like(target)

    print("Sample index:", sample_index)
    print("Input shape:", tuple(x.shape))
    print("Target shape:", tuple(target.shape))

    # --------------------------------------------------
    # 2. LOAD OFFICIAL CHECKPOINT
    # --------------------------------------------------

    checkpoint_hash = sha256_file(CHECKPOINT)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    if checkpoint["seed"] != SEED:
        raise RuntimeError("Checkpoint seed mismatch")

    if checkpoint["epoch"] != 65:
        raise RuntimeError("Checkpoint epoch mismatch")

    model = FEDformer(config.Model).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    named_params = [
        (name, param)
        for name, param in model.named_parameters()
        if param.requires_grad
    ]

    names = [name for name, _ in named_params]
    params = [param for _, param in named_params]

    parameter_count = sum(
        p.numel() for p in params
    )

    if parameter_count != EXPECTED_PARAMS:
        raise RuntimeError(
            f"Unexpected parameter count: {parameter_count}"
        )

    before_digest = model_digest(model)

    print("Checkpoint SHA256:", checkpoint_hash)
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Trainable parameters:", parameter_count)

    # --------------------------------------------------
    # 3. COMMON CLEAN LOSS
    # --------------------------------------------------

    def clean_loss(input_x):

        outputs = model(
            input_x,
            x_mark,
            x_dec,
            None
        )

        outputs = train_set.denormalize(outputs)

        if outputs.shape != target.shape:
            raise RuntimeError(
                f"Output shape {outputs.shape} "
                f"!= target shape {target.shape}"
            )

        loss = F.smooth_l1_loss(
            outputs,
            target,
            reduction="sum"
        ) / target.numel()

        check_finite(loss, "clean loss")

        return loss

    # --------------------------------------------------
    # 4. FIRST-ORDER GRADIENT TEST
    # --------------------------------------------------

    loss = clean_loss(x)

    gradients = torch.autograd.grad(
        loss,
        params,
        allow_unused=True,
        create_graph=False
    )

    active = []
    unused = 0
    total_sq = torch.zeros(
        (), device=DEVICE, dtype=torch.float64
    )

    for i, grad in enumerate(gradients):

        if grad is None:
            unused += 1
            continue

        check_finite(grad, names[i])

        norm = torch.linalg.vector_norm(
            grad.detach()
        )

        if norm.item() > 0:
            active.append(i)

        total_sq += grad.detach().double().square().sum()

    gradient_norm = torch.sqrt(total_sq).item()

    if not np.isfinite(gradient_norm) or gradient_norm <= 0:
        raise RuntimeError("Invalid full gradient norm")

    print("Clean loss:", float(loss.item()))
    print("Active parameter tensors:", len(active))
    print("Unused parameter tensors:", unused)
    print("Full gradient norm:", gradient_norm)

    # --------------------------------------------------
    # 5. INPUT DIFFERENTIABILITY TEST
    # --------------------------------------------------

    x_probe = x.detach().clone().requires_grad_(True)

    input_loss = clean_loss(x_probe)

    input_grad = torch.autograd.grad(
        input_loss,
        x_probe
    )[0]

    check_finite(input_grad, "input gradient")

    input_grad_norm = torch.linalg.vector_norm(
        input_grad
    ).item()

    print("Input gradient norm:", input_grad_norm)

    # --------------------------------------------------
    # 6. SECOND-ORDER GRADIENT MATCHING SMOKE TEST
    # --------------------------------------------------

    candidates = [
        i for i in active
        if params[i].numel() >= 2
    ]

    if not candidates:
        raise RuntimeError(
            "No suitable parameter tensor for second-order probe"
        )

    # Smallest active tensor limits diagnostic memory.
    probe_idx = min(
        candidates,
        key=lambda i: params[i].numel()
    )

    probe_param = params[probe_idx]

    reference_loss = clean_loss(x.detach())

    g_reference = torch.autograd.grad(
        reference_loss,
        probe_param,
        create_graph=False
    )[0].detach()

    delta = torch.full_like(
        x.detach(),
        1e-3,
        requires_grad=True
    )

    poison_loss = clean_loss(
        x.detach() + delta
    )

    g_poison = torch.autograd.grad(
        poison_loss,
        probe_param,
        create_graph=True
    )[0]

    cosine = F.cosine_similarity(
        g_poison.reshape(1, -1),
        g_reference.reshape(1, -1),
        dim=1,
        eps=1e-12
    ).mean()

    check_finite(cosine, "gradient cosine")

    second_order_status = "PASS"
    outer_norm = 0.0

    if cosine.requires_grad:

        outer_grad = torch.autograd.grad(
            1.0 - cosine,
            delta,
            allow_unused=True
        )[0]

        if outer_grad is not None:
            check_finite(
                outer_grad,
                "outer gradient"
            )

            outer_norm = torch.linalg.vector_norm(
                outer_grad
            ).item()

            if outer_norm <= 1e-12:
                second_order_status = (
                    "WARN_ZERO_OUTER_GRAD"
                )
        else:
            second_order_status = (
                "WARN_MISSING_OUTER_GRAD"
            )

    else:
        second_order_status = (
            "WARN_NO_SECOND_ORDER_GRAPH"
        )

    print("Probe parameter:", names[probe_idx])
    print("Probe parameter elements:", probe_param.numel())
    print("Gradient cosine:", float(cosine.item()))
    print("Outer gradient norm:", outer_norm)
    print("Second-order status:", second_order_status)

    # --------------------------------------------------
    # 7. MODEL INTEGRITY
    # --------------------------------------------------

    after_digest = model_digest(model)

    if before_digest != after_digest:
        raise RuntimeError(
            "Model parameters or buffers changed"
        )

    if any(p.grad is not None for p in params):
        raise RuntimeError(
            "Unexpected parameter .grad accumulation"
        )

    print("Model integrity: PASS")
    print("No optimizer step performed")

    # --------------------------------------------------
    # 8. SAVE REPORT
    # --------------------------------------------------

    report = {
        "experiment": "GM01",
        "dataset": "PEMS03",
        "model": "FEDformer",
        "seed": SEED,
        "checkpoint_epoch": 65,
        "checkpoint_sha256": checkpoint_hash,
        "parameter_count": parameter_count,
        "sample_index": sample_index,
        "input_shape": list(x.shape),
        "target_shape": list(target.shape),
        "clean_loss": float(loss.item()),
        "full_gradient_norm": gradient_norm,
        "input_gradient_norm": input_grad_norm,
        "active_parameter_tensors": len(active),
        "unused_parameter_tensors": unused,
        "probe_parameter": names[probe_idx],
        "gradient_cosine": float(cosine.item()),
        "outer_gradient_norm": outer_norm,
        "second_order_status": second_order_status,
        "model_unchanged": before_digest == after_digest,
        "scope": (
            "Full first-order gradient; "
            "single-parameter-tensor second-order smoke test"
        )
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)

    with open(
        OUTPUT / "preflight_report.json",
        "w"
    ) as f:
        json.dump(report, f, indent=2)

    print("=" * 72)
    print("GM-01 REPORT")
    print(json.dumps(report, indent=2))
    print("Output:", OUTPUT)
    print("=" * 72)


if __name__ == "__main__":
    main()
