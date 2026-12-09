import os
import sys
import csv
import json
import math
import hashlib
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

TARGET_INDICES = [0, 17, 100, 357]
TARGET_SCALE = 1.3

# TEST FIXTURE ONLY — NOT RESEARCH SUPPORT SELECTION
FIXTURE_SENSORS = [2, 5]

HISTORY = 12
FUTURE = 12
NUM_SENSORS = 358

BASE_SCRIPT = ROOT / (
    "scripts/paper_a/gradient_matching/"
    "gm03b01r_raw_delta_optimization.py"
)

OUTPUT = ROOT / (
    "experiments/"
    "paper_a_gm03b04_real_dataset_sparse_delta_v1"
)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# UTILITIES
# ============================================================

def load_base():
    if not BASE_SCRIPT.is_file():
        raise FileNotFoundError(BASE_SCRIPT)

    spec = importlib.util.spec_from_file_location(
        "gm03b01r_base",
        BASE_SCRIPT
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def digest_array(array):
    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes()
    ).hexdigest()


def check_finite(value, name):
    if not torch.isfinite(value).all():
        raise RuntimeError(
            f"Non-finite tensor: {name}"
        )


def check_close(a, b, name):
    try:
        torch.testing.assert_close(
            a, b, rtol=1e-5, atol=1e-6
        )
    except AssertionError as exc:
        raise RuntimeError(
            f"Validation failed: {name}"
        ) from exc


# ============================================================
# MAIN
# ============================================================

def main():

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUTPUT}"
        )

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    base = load_base()
    config = base.load_default_config()

    print("=" * 76)
    print("PAPER A — GM-03B-04")
    print("REAL PEMS03 MULTI-WINDOW SPARSE DELTA PREFLIGHT")
    print("=" * 76)

    print("Device:", DEVICE)

    # --------------------------------------------------------
    # 1. DATASET AND NORMALIZATION
    # --------------------------------------------------------

    if config.Dataset.dataset_name != "PEMS03":
        raise RuntimeError("Dataset must be PEMS03.")

    if getattr(config, "model_name", None) not in (
        None, "FEDformer"
    ):
        raise RuntimeError("Model must be FEDformer.")

    raw = np.load(
        config.Dataset.data_filename
    )["data"]

    train_raw = raw[:int(0.6 * len(raw))]

    mean_array = np.mean(
        train_raw, axis=(0, 1)
    )

    std_array = np.std(
        train_raw, axis=(0, 1)
    )

    mean = float(
        np.asarray(mean_array).reshape(-1)[0]
    )

    train_std = float(
        np.asarray(std_array).reshape(-1)[0]
    )

    if not math.isfinite(train_std) or train_std <= 0:
        raise RuntimeError("Invalid normalization std.")

    if tuple(raw.shape) != (26208, 358, 1):
        raise RuntimeError(
            f"Unexpected raw data shape: {raw.shape}"
        )

    train_set = base.TimeDataset(
        train_raw,
        mean,
        train_std,
        DEVICE,
        num_for_hist=HISTORY,
        num_for_futr=FUTURE,
    )

    if len(train_set) != 15701:
        raise RuntimeError(
            f"Unexpected window count: {len(train_set)}"
        )

    # --------------------------------------------------------
    # 2. WINDOW FIXTURE
    # --------------------------------------------------------

    indices = np.load(
        base.INDEX_PATH
    ).astype(np.int64)

    if indices.ndim != 1 or len(indices) == 0:
        raise RuntimeError(
            "Invalid GM-03A sample index file."
        )

    sample_index = int(indices[0])

    window_ids = [
        sample_index,
        sample_index + 1
    ]

    if (
        window_ids[0] < 0
        or window_ids[-1] >= len(train_set)
    ):
        raise IndexError(
            f"Invalid fixture windows: {window_ids}"
        )

    if len(set(window_ids)) != len(window_ids):
        raise RuntimeError("Duplicate window indices.")

    print("\nWINDOW FIXTURE")
    print("Sample index:", sample_index)
    print("Window IDs:", window_ids)
    print("Sensors:", FIXTURE_SENSORS)

    # --------------------------------------------------------
    # 3. LOAD REAL WINDOWS
    # --------------------------------------------------------

    batch = base.default_collate([
        train_set[i] for i in window_ids
    ])

    (
        x_item,
        training_target,
        clean_target,
        returned_indices
    ) = batch

    returned_indices = returned_indices.cpu().tolist()

    if returned_indices != window_ids:
        raise RuntimeError(
            "Dataset window indexing mismatch."
        )

    if not torch.equal(
        training_target,
        clean_target
    ):
        raise RuntimeError(
            "Clean-label invariant failed."
        )

    # [B, 12, 358]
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

    if tuple(x_norm.shape) != (
        B, HISTORY, NUM_SENSORS
    ):
        raise RuntimeError(
            f"Unexpected input shape: {x_norm.shape}"
        )

    if tuple(target_raw.shape) != (
        B, FUTURE, NUM_SENSORS
    ):
        raise RuntimeError(
            f"Unexpected target shape: {target_raw.shape}"
        )

    check_finite(x_norm, "normalized input")
    check_finite(target_raw, "raw target")

    x_original = x_norm.detach().clone()
    target_original = target_raw.detach().clone()

    # Adjacent windows share 11 historical timestamps.
    check_close(
        x_norm[0, 1:, :],
        x_norm[1, :-1, :],
        "adjacent input overlap"
    )

    # Their future labels also overlap by 11 timestamps.
    check_close(
        target_raw[0, 1:, :],
        target_raw[1, :-1, :],
        "adjacent target overlap"
    )

    # --------------------------------------------------------
    # 4. LOAD FROZEN FEDFORMER
    # --------------------------------------------------------

    checkpoint_hash = base.sha256_file(
        base.CHECKPOINT
    )

    if checkpoint_hash != EXPECTED_CHECKPOINT_HASH:
        raise RuntimeError(
            "Checkpoint SHA256 mismatch."
        )

    checkpoint = torch.load(
        base.CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    if (
        checkpoint.get("seed") != SEED
        or checkpoint.get("epoch") != 65
    ):
        raise RuntimeError(
            "Checkpoint seed/epoch mismatch."
        )

    model = base.FEDformer(
        config.Model
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    named_params = [
        (name, p)
        for name, p in model.named_parameters()
        if p.requires_grad
    ]

    params = [
        p for _, p in named_params
    ]

    parameter_count = sum(
        p.numel() for p in params
    )

    if parameter_count != EXPECTED_PARAMS:
        raise RuntimeError(
            f"Parameter count mismatch: {parameter_count}"
        )

    model_before = base.model_digest(model)

    # --------------------------------------------------------
    # 5. SPARSE RAW DELTA
    # --------------------------------------------------------

    K_T = len(window_ids)
    K_S = len(FIXTURE_SENSORS)

    # [K_T, K_S, 1, 12]
    delta_sparse = torch.zeros(
        K_T,
        K_S,
        1,
        HISTORY,
        device=DEVICE,
        dtype=torch.float32,
        requires_grad=True
    )

    delta_full_raw = torch.zeros_like(x_norm)

    support_mask = torch.zeros_like(
        x_norm,
        dtype=torch.bool
    )

    # Scatter sparse delta into real batch positions.
    for k in range(K_T):
        for s, sensor in enumerate(FIXTURE_SENSORS):

            delta_full_raw[k, :, sensor] = (
                delta_sparse[k, s, 0, :]
            )

            support_mask[k, :, sensor] = True

    delta_norm = delta_full_raw / train_std

    x_poison_norm = x_norm + delta_norm

    # Initial delta must be exactly zero.
    check_close(
        x_poison_norm,
        x_norm,
        "zero delta input identity"
    )

    if torch.count_nonzero(
        delta_full_raw[~support_mask]
    ).item() != 0:
        raise RuntimeError(
            "Nonzero delta outside support."
        )

    # Verify sparse-to-dense mapping.
    for k in range(K_T):
        for s, sensor in enumerate(FIXTURE_SENSORS):

            check_close(
                delta_full_raw[k, :, sensor],
                delta_sparse[k, s, 0, :],
                "sparse scatter"
            )

    # --------------------------------------------------------
    # 6. FIXED ATTACK GRADIENT
    # --------------------------------------------------------

    operator = base.ScaleTargetOperator(
        num_variables=NUM_SENSORS,
        target_indices=TARGET_INDICES,
        initial_scale=TARGET_SCALE
    ).to(DEVICE)

    target_attack_raw = operator(
        target_raw
    ).detach()

    x_mark = torch.zeros(
        B, HISTORY, 4,
        device=DEVICE
    )

    x_dec = torch.zeros_like(target_raw)

    attack_prediction_raw = base.predict_raw(
        model,
        x_norm,
        x_mark,
        x_dec,
        train_set
    )

    attack_loss = F.smooth_l1_loss(
        attack_prediction_raw,
        target_attack_raw,
        reduction="mean",
        beta=base.SMOOTH_L1_BETA
    )

    check_finite(attack_loss, "attack loss")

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

    attack_active = sum(
        g is not None for g in attack_grads
    )

    if attack_active == 0:
        raise RuntimeError(
            "No active attack parameter gradients."
        )

    # --------------------------------------------------------
    # 7. MULTI-WINDOW POISON GRADIENT
    # --------------------------------------------------------

    poison_prediction_raw = base.predict_raw(
        model,
        x_poison_norm,
        x_mark,
        x_dec,
        train_set
    )

    poison_loss = F.smooth_l1_loss(
        poison_prediction_raw,
        target_raw,
        reduction="mean",
        beta=base.SMOOTH_L1_BETA
    )

    check_finite(poison_loss, "poison loss")

    poison_grads = torch.autograd.grad(
        poison_loss,
        params,
        allow_unused=True,
        create_graph=True
    )

    # --------------------------------------------------------
    # 8. EQUATION (2) OBJECTIVE AND DELTA GRADIENT
    # --------------------------------------------------------

    cosine, poison_norm, attack_norm = (
        base.gradient_cosine(
            poison_grads,
            attack_grads,
            params
        )
    )

    objective = 1.0 - cosine

    check_finite(
        objective,
        "gradient matching objective"
    )

    delta_gradient = torch.autograd.grad(
        objective,
        delta_sparse,
        allow_unused=False,
        create_graph=False
    )[0]

    check_finite(
        delta_gradient,
        "sparse delta gradient"
    )

    delta_gradient_norm = torch.linalg.vector_norm(
        delta_gradient
    ).item()

    delta_gradient_nonzero = (
        delta_gradient_norm > 0.0
    )

    # --------------------------------------------------------
    # 9. INTEGRITY CHECKS
    # --------------------------------------------------------

    model_after = base.model_digest(model)

    model_unchanged = (
        model_before == model_after
    )

    parameter_grads_empty = all(
        p.grad is None for p in params
    )

    input_unchanged = torch.equal(
        x_norm.detach(),
        x_original
    )

    target_unchanged = torch.equal(
        target_raw.detach(),
        target_original
    )

    checks = {
        "dataset_dimensions": True,
        "training_window_count": len(train_set) == 15701,
        "window_indexing": returned_indices == window_ids,
        "clean_target_invariance": True,
        "input_overlap_consistency": True,
        "target_overlap_consistency": True,
        "zero_delta_initialization": (
            torch.count_nonzero(delta_sparse).item() == 0
        ),
        "sparse_scatter": True,
        "outside_support_zero": (
            torch.count_nonzero(
                delta_full_raw[~support_mask]
            ).item() == 0
        ),
        "raw_to_normalized_conversion": torch.allclose(
            delta_norm,
            delta_full_raw / train_std
        ),
        "gradient_finite": bool(
            torch.isfinite(delta_gradient).all()
        ),
        "gradient_nonzero": delta_gradient_nonzero,
        "model_unchanged": model_unchanged,
        "input_unchanged": input_unchanged,
        "target_unchanged": target_unchanged,
        "victim_parameter_grads_empty": parameter_grads_empty,
    }

    # --------------------------------------------------------
    # 10. REPORT
    # --------------------------------------------------------

    status = (
        "PASS"
        if all(checks.values())
        else "BLOCKED_VALIDATION"
    )

    report = {
        "experiment": "GM03B04",
        "status": status,
        "dataset": "PEMS03",
        "model": "FEDformer",
        "seed": SEED,
        "checkpoint_epoch": 65,
        "checkpoint_sha256": checkpoint_hash,
        "parameter_count": parameter_count,
        "device": str(DEVICE),

        "raw_shape": list(raw.shape),
        "training_shape": list(train_raw.shape),
        "training_windows": len(train_set),

        "training_mean_raw": mean,
        "training_std_raw": train_std,

        "window_ids": window_ids,
        "window_indices_are_fixture": True,
        "adjacent_windows": True,
        "batch_size": B,

        "input_shape": list(x_norm.shape),
        "target_shape": list(target_raw.shape),

        "support": {
            "selected_windows": window_ids,
            "selected_sensors": FIXTURE_SENSORS,
            "selected_windows_are_research_selection": False,
            "selected_sensors_are_research_selection": False,
            "sparse_shape": list(delta_sparse.shape),
            "dense_shape": list(delta_full_raw.shape),
            "supported_elements": int(
                support_mask.sum().item()
            ),
        },

        "delta_parameterization": "raw_space",
        "delta_initialized_zero": True,
        "delta_budget_selected": False,
        "delta_budget_raw": None,
        "delta_budget_normalized": None,

        "target_indices": TARGET_INDICES,
        "target_indices_are_provisional": True,
        "target_scale": TARGET_SCALE,
        "target_scale_is_provisional": True,

        "attack_loss_raw": float(
            attack_loss.detach().item()
        ),
        "poison_loss_raw": float(
            poison_loss.detach().item()
        ),

        "attack_active_parameter_tensors": attack_active,
        "poison_gradient_norm": float(
            poison_norm.detach().item()
        ),
        "attack_gradient_norm": float(
            attack_norm.detach().item()
        ),

        "gradient_cosine": float(
            cosine.detach().item()
        ),
        "matching_objective": float(
            objective.detach().item()
        ),

        "delta_gradient_norm": delta_gradient_norm,
        "delta_gradient_finite": bool(
            torch.isfinite(delta_gradient).all()
        ),
        "delta_gradient_nonzero": delta_gradient_nonzero,

        "checks": checks,

        "model_digest_before": model_before,
        "model_digest_after": model_after,

        "model_unchanged": model_unchanged,
        "victim_training": False,
        "victim_optimizer_created": False,
        "victim_optimizer_step": False,
        "delta_optimizer_created": False,
        "delta_optimizer_step": False,

        "scope": (
            "Real PEMS03 multi-window sparse raw-delta gradient "
            "preflight. Window and sensor support are test fixtures, "
            "not research selections. Delta is initialized at zero. "
            "No budget selection, delta optimization, or victim "
            "training is performed. Target operator remains provisional."
        )
    }

    # --------------------------------------------------------
    # 11. SAVE ARTIFACTS
    # --------------------------------------------------------

    OUTPUT.mkdir(parents=True, exist_ok=False)

    np.save(
        OUTPUT / "delta_sparse_zero.npy",
        delta_sparse.detach().cpu().numpy()
    )

    np.save(
        OUTPUT / "delta_sparse_gradient.npy",
        delta_gradient.detach().cpu().numpy()
    )

    np.save(
        OUTPUT / "delta_dense_zero.npy",
        delta_full_raw.detach().cpu().numpy()
    )

    with open(
        OUTPUT / "window_manifest.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "batch_position",
            "window_index",
            "role"
        ])

        for position, window_id in enumerate(window_ids):
            writer.writerow([
                position,
                window_id,
                "fixture_only"
            ])

    with open(
        OUTPUT / "support_manifest.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "window_index",
            "sensor_index",
            "support_role"
        ])

        for window_id in window_ids:
            for sensor in FIXTURE_SENSORS:
                writer.writerow([
                    window_id,
                    sensor,
                    "fixture_only"
                ])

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
    print("GM-03B-04 REPORT")
    print(json.dumps(report, indent=2))
    print("OUTPUT:", OUTPUT)
    print("GM-03B-04:", status)
    print("=" * 76)

    if status != "PASS":
        raise RuntimeError(
            "GM-03B-04 validation did not pass."
        )


if __name__ == "__main__":
    main()
