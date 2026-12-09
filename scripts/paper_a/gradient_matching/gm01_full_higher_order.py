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
    "paper_a_gm01_full_higher_order_v1"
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


def check_finite(tensor, name):
    if not torch.isfinite(tensor).all():
        raise RuntimeError(
            f"Non-finite value: {name}"
        )


def main():

    print("=" * 76)
    print("GM-01B FULL-PARAMETER SECOND-ORDER VALIDATION")
    print("=" * 76)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUTPUT}"
        )

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    if not INDEX_PATH.is_file():
        raise FileNotFoundError(INDEX_PATH)

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

        free_bytes, total_bytes = torch.cuda.mem_get_info()

        print("GPU free GiB:", free_bytes / 1024**3)
        print("GPU total GiB:", total_bytes / 1024**3)

    # --------------------------------------------------
    # 1. DATASET
    # --------------------------------------------------

    config = parser_args()

    assert config.dataset == "PEMS03"
    assert config.model_name == "FEDformer"

    raw_data = np.load(
        config.Dataset.data_filename
    )["data"]

    train_raw = raw_data[
        :int(0.6 * len(raw_data))
    ]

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

    if indices.shape != (320,):
        raise RuntimeError("Invalid V2 sample indices")

    sample_index = int(indices[0])

    batch = default_collate([
        train_set[sample_index]
    ])

    x_raw, y_raw, clean_y, _ = batch

    if not torch.equal(y_raw, clean_y):
        raise RuntimeError("Clean-label mismatch")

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

    x_mark = torch.zeros(
        x.shape[0],
        x.shape[1],
        4,
        device=DEVICE
    )

    x_dec = torch.zeros_like(target)

    # --------------------------------------------------
    # 2. CHECKPOINT
    # --------------------------------------------------

    checkpoint_hash = sha256_file(CHECKPOINT)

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

    if P != EXPECTED_PARAMS:
        raise RuntimeError(
            f"Unexpected parameter count: {P}"
        )

    before_digest = model_digest(model)

    print("Checkpoint SHA256:", checkpoint_hash)
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Parameter tensors:", len(params))
    print("Parameter elements:", P)
    print("Sample:", sample_index)

    # --------------------------------------------------
    # 3. CLEAN LOSS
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
            raise RuntimeError("Output shape mismatch")

        loss = F.smooth_l1_loss(
            outputs,
            target,
            reduction="sum"
        ) / target.numel()

        check_finite(loss, "loss")

        return loss

    # --------------------------------------------------
    # 4. REFERENCE FULL GRADIENT
    # --------------------------------------------------

    print("\nComputing reference gradient...")

    reference_loss = clean_loss(x)

    reference_grads = torch.autograd.grad(
        reference_loss,
        params,
        allow_unused=True,
        create_graph=False
    )

    reference_grads_cpu = []
    reference_norm_sq = 0.0
    reference_active = 0

    for name, param, grad in zip(
        names, params, reference_grads
    ):

        if grad is None:
            reference_grads_cpu.append(None)
            continue

        check_finite(grad, name)

        reference_active += 1

        grad_cpu = grad.detach().cpu()
        reference_grads_cpu.append(grad_cpu)

        reference_norm_sq += (
            grad_cpu.double().square().sum().item()
        )

    del reference_grads
    del reference_loss

    reference_norm = reference_norm_sq ** 0.5

    if not np.isfinite(reference_norm) or reference_norm <= 0:
        raise RuntimeError("Invalid reference gradient norm")

    print("Reference active tensors:", reference_active)
    print("Reference gradient norm:", reference_norm)

    # --------------------------------------------------
    # 5. POISON GRADIENT — FULL PARAMETER SPACE
    # --------------------------------------------------

    print("\nComputing differentiable poison gradient...")

    delta = torch.full_like(
        x,
        1e-3,
        requires_grad=True
    )

    poison_loss = clean_loss(x + delta)

    poison_grads = torch.autograd.grad(
        poison_loss,
        params,
        allow_unused=True,
        create_graph=True
    )

    poison_active = sum(
        g is not None for g in poison_grads
    )

    print("Poison active tensors:", poison_active)

    # --------------------------------------------------
    # 6. FULL GRADIENT COSINE
    # --------------------------------------------------

    dot = torch.zeros((), device=DEVICE)
    poison_norm_sq = torch.zeros((), device=DEVICE)

    for i, (param, gp, gr_cpu) in enumerate(
        zip(params, poison_grads, reference_grads_cpu)
    ):

        if gp is None and gr_cpu is None:
            continue

        if gp is None:
            gp = torch.zeros_like(param)

        if gr_cpu is None:
            gr = torch.zeros_like(param)
        else:
            gr = gr_cpu.to(
                device=DEVICE,
                dtype=param.dtype
            )

        check_finite(gp, names[i])

        dot = dot + torch.sum(gp * gr)
        poison_norm_sq = (
            poison_norm_sq + torch.sum(gp.square())
        )

    poison_norm = torch.sqrt(poison_norm_sq)

    cosine = dot / (
        poison_norm * reference_norm + 1e-12
    )

    check_finite(cosine, "full gradient cosine")

    print("Poison gradient norm:", poison_norm.item())
    print("Full gradient cosine:", cosine.item())

    # --------------------------------------------------
    # 7. FULL SECOND-ORDER DERIVATIVE
    # --------------------------------------------------

    print("\nComputing outer gradient through ALL parameters...")

    outer_grad = torch.autograd.grad(
        1.0 - cosine,
        delta,
        allow_unused=True
    )[0]

    if outer_grad is None:
        raise RuntimeError(
            "Full second-order gradient is missing"
        )

    check_finite(outer_grad, "full outer gradient")

    outer_norm = torch.linalg.vector_norm(
        outer_grad
    ).item()

    if not np.isfinite(outer_norm) or outer_norm <= 1e-12:
        raise RuntimeError(
            "Invalid full outer gradient norm"
        )

    print("Full outer gradient norm:", outer_norm)

    # --------------------------------------------------
    # 8. MODEL INTEGRITY
    # --------------------------------------------------

    after_digest = model_digest(model)

    if before_digest != after_digest:
        raise RuntimeError("Model was unexpectedly modified")

    if any(p.grad is not None for p in params):
        raise RuntimeError("Unexpected .grad accumulation")

    print("Model integrity: PASS")

    # --------------------------------------------------
    # 9. GPU MEMORY
    # --------------------------------------------------

    peak_memory = None

    if DEVICE.type == "cuda":
        peak_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        print("Peak GPU allocated GiB:", peak_memory)

    # --------------------------------------------------
    # 10. REPORT
    # --------------------------------------------------

    report = {
        "experiment": "GM01B",
        "status": "PASS",
        "dataset": "PEMS03",
        "model": "FEDformer",
        "seed": SEED,
        "checkpoint_epoch": 65,
        "checkpoint_sha256": checkpoint_hash,
        "sample_index": sample_index,
        "parameter_count": P,
        "parameter_tensors": len(params),
        "reference_active_tensors": reference_active,
        "poison_active_tensors": poison_active,
        "reference_gradient_norm": reference_norm,
        "poison_gradient_norm": float(poison_norm.item()),
        "full_gradient_cosine": float(cosine.item()),
        "full_outer_gradient_norm": outer_norm,
        "peak_gpu_allocated_gib": peak_memory,
        "model_unchanged": True,
        "optimizer_step": False
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)

    with open(
        OUTPUT / "gm01_full_higher_order_report.json",
        "w"
    ) as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 76)
    print("GM-01B REPORT")
    print(json.dumps(report, indent=2))
    print("Output:", OUTPUT)
    print("=" * 76)


if __name__ == "__main__":
    main()
