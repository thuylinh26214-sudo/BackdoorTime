#!/usr/bin/env python3
"""Paper A — GM-03B-10 trigger-aware Equation (2) verification.

This is a NEW, read-only diagnostic experiment. It does not modify GM-03B-04,
GM-03B-05, GM-03B-08, the attacker, the victim FEDformer, or any checkpoint.

Gradient-matching construction:
  * fixed attack gradient: actual GM-03B-08 Attacker trigger injected into the
    final trigger_len positions of the history, with the existing provisional
    ScaleTargetOperator functional target;
  * poison gradient: sparse raw-space delta applied to clean history, with the
    original clean future labels;
  * Equation (2): J(delta) = 1 - cosine(g_poison(delta), g_attack);
  * derivative: higher-order autodiff dJ/d(delta) at delta=0;
  * verification: five-point central finite difference along the autodiff
    direction.

The sparse support [2, 5], target indices [0, 17, 100, 357], and target scale
1.3 are inherited as TEST-FIXTURE / PROVISIONAL settings from GM-03B-04. They
are not asserted to be final research selections.
"""

import csv
import hashlib
import importlib.util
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
from torch.utils.data import default_collate

from attack import Attacker, fft_compress
from dataset import AttackEvaluateSet


# ---------------------------------------------------------------------------
# Fixed provenance and experiment configuration
# ---------------------------------------------------------------------------
SEED = 2026
HISTORY = 12
FUTURE = 12
NUM_SENSORS = 358
EXPECTED_PARAMS = 13_906_278

FEDFORMER_CHECKPOINT = ROOT / (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)
EXPECTED_FEDFORMER_SHA256 = (
    "b4f4085e1baf3f271a657b7333b0afd"
    "5683d5a8feb3127fcdc4e005626c6481c"
)

ATTACKER_CHECKPOINT = ROOT / "checkpoints/attacker_PEMS03.pth"
EXPECTED_ATTACKER_SHA256 = (
    "165c4c3eca9775e6a91c42dc50f4cc92"
    "a7d7ae802c977af8f2d5072ca55e1df8"
)

GM08_REPORT = ROOT / (
    "experiments/paper_a_gm03b08_attacker_trigger_parity_v1/report.json"
)

BASE_SCRIPT = ROOT / (
    "scripts/paper_a/gradient_matching/"
    "gm03b01r_raw_delta_optimization.py"
)

OUTPUT = ROOT / (
    "experiments/paper_a_gm03b10_trigger_aware_equation2_v2"
)

# Provisional functional-target settings inherited from GM-03B-04.
TARGET_INDICES = [0, 17, 100, 357]
TARGET_SCALE = 1.3

# Test fixture only — not research support selection.
FIXTURE_SENSORS = [2, 5]

# GM-03B-05 finite-difference protocol.
FD_STEPS = [0.2, 0.1, 0.05, 0.02, 0.01]
FD_REL_TOL = 0.1
FD_REPEAT_TOL = 1e-8

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def load_base():
    if not BASE_SCRIPT.is_file():
        raise FileNotFoundError(BASE_SCRIPT)
    spec = importlib.util.spec_from_file_location(
        "gm03b01r_base", BASE_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import base module: {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def tensor_digest(tensor):
    return sha256_array(
        tensor.detach().cpu().contiguous().numpy()
    )


def module_digest(module):
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        digest.update(name.encode())
        digest.update(
            tensor.detach().cpu().contiguous().numpy().tobytes()
        )
    return digest.hexdigest()


def nested_digest(obj):
    # Stable digest for nested optimizer/scheduler state dictionaries.
    digest = hashlib.sha256()

    def update(value):
        if torch.is_tensor(value):
            tensor = value.detach().cpu().contiguous()
            digest.update(b"TENSOR")
            digest.update(str(tensor.dtype).encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            digest.update(b"ARRAY")
            digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
        elif isinstance(value, dict):
            digest.update(b"DICT")
            for key in sorted(value, key=str):
                update(key)
                update(value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(type(value).__name__.encode())
            for item in value:
                update(item)
        else:
            digest.update(repr(value).encode())

    update(obj)
    return digest.hexdigest()


def check_finite(value, name):
    if not torch.isfinite(value).all():
        raise RuntimeError(f"Non-finite tensor/value: {name}")


def check_close(a, b, name, rtol=1e-5, atol=1e-6):
    try:
        torch.testing.assert_close(a, b, rtol=rtol, atol=atol)
    except AssertionError as exc:
        raise RuntimeError(f"Validation failed: {name}") from exc


def scalar(value):
    return float(value.detach().cpu().item())


def gradient_norm(grads, params):
    total = torch.zeros((), dtype=torch.float64, device=DEVICE)
    active = 0
    for parameter, grad in zip(params, grads):
        if grad is None:
            continue
        active += 1
        total = total + grad.detach().to(torch.float64).square().sum()
    return torch.sqrt(total), active


def save_json(path, payload):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing experiment output: {OUTPUT}"
        )

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.reset_peak_memory_stats()

    base = load_base()
    config = base.load_default_config()

    print("=" * 78)
    print("PAPER A — GM-03B-10 TRIGGER-AWARE EQUATION (2) VERIFICATION")
    print("=" * 78)
    print("Device:", DEVICE)

    # ------------------------------------------------------------------
    # 1. Verify the GM-03B-08 prerequisite and checkpoint provenance.
    # ------------------------------------------------------------------
    for path in [FEDFORMER_CHECKPOINT, ATTACKER_CHECKPOINT, GM08_REPORT]:
        if not path.is_file():
            raise FileNotFoundError(path)

    with open(GM08_REPORT, "r", encoding="utf-8") as handle:
        gm08_report = json.load(handle)

    if gm08_report.get("status") != "PASS":
        raise RuntimeError(
            "GM-03B-08 prerequisite report is not PASS; refusing to proceed."
        )
    if gm08_report.get("checkpoint_sha256") != EXPECTED_ATTACKER_SHA256:
        raise RuntimeError("GM-03B-08 report attacker hash mismatch.")

    attacker_checkpoint_hash = sha256_file(ATTACKER_CHECKPOINT)
    if attacker_checkpoint_hash != EXPECTED_ATTACKER_SHA256:
        raise RuntimeError("Attacker checkpoint SHA256 mismatch.")

    fedformer_checkpoint_hash = sha256_file(FEDFORMER_CHECKPOINT)
    if fedformer_checkpoint_hash != EXPECTED_FEDFORMER_SHA256:
        raise RuntimeError("FEDformer checkpoint SHA256 mismatch.")

    if getattr(config.Dataset, "dataset_name", None) != "PEMS03":
        raise RuntimeError("Dataset must be PEMS03.")
    if getattr(config, "model_name", None) not in (None, "FEDformer"):
        raise RuntimeError("Victim model must be FEDformer.")

    # ------------------------------------------------------------------
    # 2. Reconstruct the exact PEMS03 train split and clean windows.
    # ------------------------------------------------------------------
    with np.load(config.Dataset.data_filename) as archive:
        raw = archive["data"]

    if tuple(raw.shape) != (26208, NUM_SENSORS, 1):
        raise RuntimeError(f"Unexpected PEMS03 raw shape: {raw.shape}")

    train_raw = raw[: int(0.6 * len(raw))]
    if tuple(train_raw.shape) != (15724, NUM_SENSORS, 1):
        raise RuntimeError(f"Unexpected train split shape: {train_raw.shape}")

    mean_array = np.mean(train_raw, axis=(0, 1))
    std_array = np.std(train_raw, axis=(0, 1))
    train_mean = float(np.asarray(mean_array).reshape(-1)[0])
    train_std = float(np.asarray(std_array).reshape(-1)[0])
    if not math.isfinite(train_std) or train_std <= 0:
        raise RuntimeError(f"Invalid training std: {train_std}")

    train_set = base.TimeDataset(
        train_raw,
        train_mean,
        train_std,
        DEVICE,
        num_for_hist=HISTORY,
        num_for_futr=FUTURE,
    )

    if len(train_set) != 15701:
        raise RuntimeError(f"Unexpected train window count: {len(train_set)}")

    if not base.INDEX_PATH.is_file():
        raise FileNotFoundError(base.INDEX_PATH)
    sample_indices = np.load(base.INDEX_PATH).astype(np.int64)
    if sample_indices.ndim != 1 or sample_indices.size == 0:
        raise RuntimeError("Invalid GM-03A sample index file.")

    sample_index = int(sample_indices[0])
    window_ids = [sample_index, sample_index + 1]
    if window_ids[0] < 0 or window_ids[-1] >= len(train_set):
        raise IndexError(f"Invalid adjacent-window fixture: {window_ids}")
    if len(set(window_ids)) != len(window_ids):
        raise RuntimeError("Duplicate window IDs.")

    batch = default_collate([train_set[index] for index in window_ids])
    x_item, training_target, clean_target, batch_indices = batch

    # The training labels and clean labels must be exactly identical.
    check_close(
        training_target,
        clean_target,
        "clean-label invariant",
        rtol=0.0,
        atol=0.0,
    )

    # TimeDataset: x_item [B,N,1,H], clean_target [B,N,F].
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
    batch_size = len(window_ids)

    if tuple(x_norm.shape) != (batch_size, HISTORY, NUM_SENSORS):
        raise RuntimeError(f"Unexpected normalized input shape: {x_norm.shape}")
    if tuple(target_raw.shape) != (batch_size, FUTURE, NUM_SENSORS):
        raise RuntimeError(f"Unexpected clean target shape: {target_raw.shape}")

    check_finite(x_norm, "clean normalized history")
    check_finite(target_raw, "clean raw future")

    # GM-03B-04's adjacent-window consistency checks.
    check_close(x_norm[0, 1:, :], x_norm[1, :-1, :], "history overlap")
    check_close(target_raw[0, 1:, :], target_raw[1, :-1, :], "future overlap")

    # ------------------------------------------------------------------
    # 3. Reconstruct the actual Attacker from the GM-03B-08 checkpoint.
    # ------------------------------------------------------------------
    attacker_state = torch.load(
        ATTACKER_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    if "atk_vars" not in attacker_state or "target_pattern" not in attacker_state:
        raise RuntimeError("Attacker checkpoint lacks atk_vars/target_pattern.")

    atk_vars_np = (
        torch.as_tensor(attacker_state["atk_vars"])
        .detach()
        .cpu()
        .numpy()
        .astype(np.int64)
        .reshape(-1)
    )
    if len(atk_vars_np) != 107 or len(np.unique(atk_vars_np)) != 107:
        raise RuntimeError(f"Unexpected attacked-variable set: {atk_vars_np.shape}")
    if np.any(atk_vars_np < 0) or np.any(atk_vars_np >= NUM_SENSORS):
        raise RuntimeError("Attacked variable index out of range.")

    atk_vars_tensor = torch.as_tensor(
        atk_vars_np, dtype=torch.long, device=DEVICE
    )
    target_pattern = torch.as_tensor(
        attacker_state["target_pattern"],
        dtype=torch.float32,
        device=DEVICE,
    )

    # Use the original repository FFT function and actual repository class.
    channel_features = fft_compress(train_raw, n_components=200)
    if tuple(channel_features.shape) != (NUM_SENSORS, 600):
        raise RuntimeError(
            f"Unexpected FFT feature shape: {channel_features.shape}"
        )
    if not np.isfinite(channel_features).all():
        raise RuntimeError("Non-finite FFT channel features.")

    attacker = Attacker(
        dataset=train_set,
        channel_features=channel_features,
        atk_vars=atk_vars_tensor,
        config=config,
        target_pattern=target_pattern,
        device=DEVICE,
    )
    attacker.load_state_dict(attacker_state)
    attacker.eval()

    if attacker.trigger_len != 4:
        raise RuntimeError(f"Unexpected trigger length: {attacker.trigger_len}")
    if attacker.pattern_len != 7:
        raise RuntimeError(f"Unexpected pattern length: {attacker.pattern_len}")
    if attacker.bef_tgr_len != 6:
        raise RuntimeError(f"Unexpected trigger context length: {attacker.bef_tgr_len}")
    if not np.array_equal(
        attacker.atk_vars.detach().cpu().numpy(), atk_vars_np
    ):
        raise RuntimeError("Attacker attacked-variable order changed on load.")
    if attacker.trigger_generator.training:
        raise RuntimeError("Trigger generator must be in eval mode.")

    selected_features = channel_features[atk_vars_np].astype(np.float32)
    reconstructed_features = (
        attacker.trigger_generator.sim_feats.detach().cpu().numpy()
    )
    if tuple(reconstructed_features.shape) != tuple(selected_features.shape):
        raise RuntimeError("Attacker sim_feats shape mismatch.")
    np.testing.assert_allclose(
        reconstructed_features,
        selected_features,
        rtol=1e-7,
        atol=1e-8,
        err_msg="Attacker FFT feature provenance mismatch.",
    )

    attacker_before = module_digest(attacker.trigger_generator)

    # GM-03B-13B production integrity snapshots. Read-only; no optimizer step.
    if not hasattr(attacker, "attack_optim"):
        raise RuntimeError("Attacker is missing attack_optim.")
    if not hasattr(attacker, "atk_scheduler"):
        raise RuntimeError("Attacker is missing atk_scheduler.")

    attacker_optimizer_before = nested_digest(
        attacker.attack_optim.state_dict()
    )
    attacker_scheduler_before = nested_digest(
        attacker.atk_scheduler.state_dict()
    )
    attacker_checkpoint_before_run = sha256_file(ATTACKER_CHECKPOINT)
    fedformer_checkpoint_before_run = sha256_file(FEDFORMER_CHECKPOINT)

    if attacker_checkpoint_before_run != attacker_checkpoint_hash:
        raise RuntimeError(
            "Attacker checkpoint changed between initial provenance check "
            "and integrity snapshot."
        )
    if fedformer_checkpoint_before_run != fedformer_checkpoint_hash:
        raise RuntimeError(
            "FEDformer checkpoint changed between initial provenance check "
            "and integrity snapshot."
        )

    # ------------------------------------------------------------------
    # 4. Generate actual triggers from RAW history context and inject them.
    # ------------------------------------------------------------------
    # x_norm [B,H,N] -> x_raw [B,N,H]. predict_trigger expects raw units.
    x_raw = train_set.denormalize(x_norm.permute(0, 2, 1).contiguous())
    trigger_start = HISTORY - attacker.trigger_len
    context_start = trigger_start - attacker.bef_tgr_len
    context_end = trigger_start

    if context_start < 0 or context_end - context_start != attacker.bef_tgr_len:
        raise RuntimeError("Invalid trigger context slice.")

    data_before_trigger_raw = x_raw[
        :, attacker.atk_vars, context_start:context_end
    ].contiguous()
    if tuple(data_before_trigger_raw.shape) != (
        batch_size, len(atk_vars_np), attacker.bef_tgr_len
    ):
        raise RuntimeError(
            f"Unexpected trigger context shape: {data_before_trigger_raw.shape}"
        )

    # The Attacker method normalizes internally. Do not pre-normalize.
    with torch.no_grad():
        trigger_raw, residual_normalized = attacker.predict_trigger(
            data_before_trigger_raw
        )

    expected_trigger_shape = (
        batch_size, len(atk_vars_np), attacker.trigger_len
    )
    if tuple(trigger_raw.shape) != expected_trigger_shape:
        raise RuntimeError(f"Unexpected trigger output shape: {trigger_raw.shape}")
    check_finite(trigger_raw, "actual raw trigger")
    check_finite(residual_normalized, "trigger residual")

    trigger_normalized = train_set.normalize(trigger_raw)
    x_attack_raw = x_raw.detach().clone()
    x_attack_raw[:, attacker.atk_vars, -attacker.trigger_len:] = trigger_raw
    x_attack_norm = (
        train_set.normalize(x_attack_raw)
        .permute(0, 2, 1)
        .contiguous()
    )

    # Confirm that only the final trigger interval of attacked sensors changed.
    untouched_mask = torch.ones(
        NUM_SENSORS, dtype=torch.bool, device=DEVICE
    )
    untouched_mask[attacker.atk_vars] = False
    check_close(
        x_attack_raw[:, untouched_mask, :],
        x_raw[:, untouched_mask, :],
        "unattacked sensors unchanged",
    )
    check_close(
        x_attack_raw[:, attacker.atk_vars, :context_end],
        x_raw[:, attacker.atk_vars, :context_end],
        "attacked sensors before trigger unchanged",
    )
    check_close(
        x_attack_raw[:, attacker.atk_vars, -attacker.trigger_len:],
        trigger_raw,
        "trigger inserted at history tail",
    )

    # Independent parity check against the repository's AttackEvaluateSet.
    # Its returned modified target is intentionally ignored; clean_target is
    # retained for the poison branch and the functional target is built below.
    attack_eval_set = AttackEvaluateSet(
        attacker,
        train_raw,
        train_mean,
        train_std,
        DEVICE,
        num_for_hist=HISTORY,
        num_for_futr=FUTURE,
    )
    with torch.no_grad():
        eval_batch = attack_eval_set.collate_fn(
            [attack_eval_set[index] for index in window_ids]
        )
    eval_features_norm, _modified_eval_target, eval_clean_target, eval_indices = eval_batch
    eval_input_norm = (
        eval_features_norm.squeeze(2)
        .permute(0, 2, 1)
        .contiguous()
    )
    check_close(
        eval_input_norm,
        x_attack_norm,
        "manual trigger injection vs AttackEvaluateSet parity",
    )
    check_close(
        eval_clean_target,
        target_raw.permute(0, 2, 1).contiguous(),
        "AttackEvaluateSet clean labels preserved",
    )

    # ------------------------------------------------------------------
    # 5. Load the frozen FEDformer victim checkpoint.
    # ------------------------------------------------------------------
    victim_checkpoint = torch.load(
        FEDFORMER_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )
    if victim_checkpoint.get("seed") != SEED or victim_checkpoint.get("epoch") != 65:
        raise RuntimeError("FEDformer checkpoint seed/epoch mismatch.")

    model = base.FEDformer(config.Model).to(DEVICE)
    model.load_state_dict(victim_checkpoint["model_state_dict"])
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
            f"FEDformer parameter count mismatch: {parameter_count}"
        )

    model_before = base.model_digest(model)
    x_mark = torch.zeros(batch_size, HISTORY, 4, device=DEVICE)
    x_dec = torch.zeros_like(target_raw)

    # ------------------------------------------------------------------
    # 6. Fixed attack gradient: REAL trigger input + functional target.
    # ------------------------------------------------------------------
    operator = base.ScaleTargetOperator(
        num_variables=NUM_SENSORS,
        target_indices=TARGET_INDICES,
        initial_scale=TARGET_SCALE,
    ).to(DEVICE)

    target_attack_raw = operator(target_raw).detach()
    target_mask = operator.target_mask
    check_close(
        target_attack_raw[..., TARGET_INDICES],
        TARGET_SCALE * target_raw[..., TARGET_INDICES],
        "functional target selected indices",
    )
    check_close(
        target_attack_raw[..., ~target_mask],
        target_raw[..., ~target_mask],
        "functional target unselected indices",
    )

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
    check_finite(attack_loss, "fixed attack loss")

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
    attack_grad_norm, attack_active_tensors = gradient_norm(
        attack_grads, params
    )
    if scalar(attack_grad_norm) <= 0:
        raise RuntimeError("Fixed attack gradient has zero norm.")
    attack_loss_value = scalar(attack_loss)
    del attack_prediction_raw, attack_loss, attack_grads_raw

    # ------------------------------------------------------------------
    # 7. Sparse raw delta and Equation (2) objective.
    # ------------------------------------------------------------------
    sensors = list(FIXTURE_SENSORS)
    if len(set(sensors)) != len(sensors):
        raise RuntimeError("Duplicate sparse fixture sensors.")
    if any(sensor < 0 or sensor >= NUM_SENSORS for sensor in sensors):
        raise RuntimeError("Sparse fixture sensor index out of range.")

    kt = batch_size
    ks = len(sensors)

    def scatter_delta(delta_sparse):
        # delta_sparse [B, K_S, 1, H] in raw PEMS03 units.
        if tuple(delta_sparse.shape) != (kt, ks, 1, HISTORY):
            raise RuntimeError(
                f"Unexpected sparse delta shape: {delta_sparse.shape}"
            )
        dense = torch.zeros_like(x_norm)
        for k in range(kt):
            for s, sensor in enumerate(sensors):
                dense[k, :, sensor] = delta_sparse[k, s, 0, :]
        return dense

    support_mask = torch.zeros_like(x_norm, dtype=torch.bool)
    for k in range(kt):
        for sensor in sensors:
            support_mask[k, :, sensor] = True

    def evaluate_objective(delta_sparse, create_graph):
        delta_dense_raw = scatter_delta(delta_sparse)
        delta_normalized = delta_dense_raw / train_std
        x_poison_norm = x_norm + delta_normalized

        # Poison branch always uses the ORIGINAL clean future labels.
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
        check_finite(poison_loss, "clean-label poison loss")

        poison_grads = torch.autograd.grad(
            poison_loss,
            params,
            allow_unused=True,
            create_graph=create_graph,
        )
        cosine, poison_norm, fixed_attack_norm = base.gradient_cosine(
            poison_grads,
            attack_grads,
            params,
        )
        objective = 1.0 - cosine
        check_finite(objective, "Equation (2) objective")
        return objective, cosine, poison_loss, poison_norm, fixed_attack_norm

    delta_zero = torch.zeros(
        kt,
        ks,
        1,
        HISTORY,
        dtype=torch.float32,
        device=DEVICE,
        requires_grad=True,
    )

    delta_dense_zero = scatter_delta(delta_zero)
    if torch.count_nonzero(delta_dense_zero).item() != 0:
        raise RuntimeError("Initial sparse delta is not exactly zero.")
    if torch.count_nonzero(delta_dense_zero[~support_mask]).item() != 0:
        raise RuntimeError("Initial delta has nonzero values outside support.")

    objective_zero, cosine_zero, poison_loss_zero, poison_norm_zero, attack_norm_check = (
        evaluate_objective(delta_zero, create_graph=True)
    )
    delta_gradient = torch.autograd.grad(
        objective_zero,
        delta_zero,
        allow_unused=False,
        create_graph=False,
    )[0]
    check_finite(delta_gradient, "higher-order sparse delta gradient")

    objective_zero_value = scalar(objective_zero)
    cosine_zero_value = scalar(cosine_zero)
    poison_loss_zero_value = scalar(poison_loss_zero)
    poison_norm_zero_value = scalar(poison_norm_zero)
    attack_norm_check_value = scalar(attack_norm_check)

    gradient_norm_value = scalar(torch.linalg.vector_norm(delta_gradient))
    if gradient_norm_value <= 0:
        raise RuntimeError("Higher-order sparse delta gradient is zero.")

    # Release the higher-order graph before the repeated finite-difference forwards.
    del objective_zero, cosine_zero, poison_loss_zero, poison_norm_zero, attack_norm_check

    direction = delta_gradient.detach() / torch.linalg.vector_norm(
        delta_gradient.detach()
    )
    analytic_directional = scalar(
        (delta_gradient.detach() * direction).sum()
    )

    # ------------------------------------------------------------------
    # 8. Repeatability and five-point central finite-difference audit.
    # ------------------------------------------------------------------
    delta_constant = torch.zeros_like(delta_zero.detach())
    repeat_a = scalar(
        evaluate_objective(delta_constant, create_graph=False)[0]
    )
    repeat_b = scalar(
        evaluate_objective(delta_constant, create_graph=False)[0]
    )
    repeat_spread = abs(repeat_a - repeat_b)

    def objective_scalar(delta_value):
        result = evaluate_objective(delta_value, create_graph=False)[0]
        value = scalar(result)
        del result
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        return value

    fd_rows = []
    for h in FD_STEPS:
        fm2 = objective_scalar(delta_constant - 2.0 * h * direction)
        fm1 = objective_scalar(delta_constant - h * direction)
        fp1 = objective_scalar(delta_constant + h * direction)
        fp2 = objective_scalar(delta_constant + 2.0 * h * direction)

        fd5 = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h)
        fd2 = (fp1 - fm1) / (2.0 * h)
        absolute_error = abs(fd5 - analytic_directional)
        relative_error = absolute_error / max(
            abs(fd5), abs(analytic_directional), 1e-12
        )
        sign_agreement = (
            (fd5 == 0.0 and analytic_directional == 0.0)
            or (fd5 * analytic_directional > 0.0)
        )
        fd_rows.append({
            "h": h,
            "f_minus_2h": fm2,
            "f_minus_h": fm1,
            "f_plus_h": fp1,
            "f_plus_2h": fp2,
            "autograd_directional": analytic_directional,
            "finite_difference_5point": fd5,
            "finite_difference_2point": fd2,
            "absolute_error": absolute_error,
            "relative_error": relative_error,
            "sign_agreement": bool(sign_agreement),
        })

    best_row = min(fd_rows, key=lambda row: row["relative_error"])
    finite_difference_verified = bool(
        best_row["relative_error"] <= FD_REL_TOL
        and best_row["sign_agreement"]
        and repeat_spread <= FD_REPEAT_TOL
    )

    # ------------------------------------------------------------------
    # 9. Integrity checks: no optimizer, no training, no parameter changes.
    # ------------------------------------------------------------------
    model_after = base.model_digest(model)
    attacker_after = module_digest(attacker.trigger_generator)
    attacker_optimizer_after = nested_digest(
        attacker.attack_optim.state_dict()
    )
    attacker_scheduler_after = nested_digest(
        attacker.atk_scheduler.state_dict()
    )
    attacker_checkpoint_after_run = sha256_file(ATTACKER_CHECKPOINT)
    fedformer_checkpoint_after_run = sha256_file(FEDFORMER_CHECKPOINT)

    model_unchanged = model_before == model_after
    attacker_unchanged = attacker_before == attacker_after
    attacker_optimizer_unchanged = (
        attacker_optimizer_before == attacker_optimizer_after
    )
    attacker_scheduler_unchanged = (
        attacker_scheduler_before == attacker_scheduler_after
    )
    attacker_checkpoint_unchanged = (
        attacker_checkpoint_before_run == attacker_checkpoint_after_run
    )
    fedformer_checkpoint_unchanged = (
        fedformer_checkpoint_before_run == fedformer_checkpoint_after_run
    )
    victim_parameter_grads_empty = all(
        parameter.grad is None for parameter in params
    )

    if not model_unchanged:
        raise RuntimeError("Victim FEDformer changed during GM-03B-10.")
    if not attacker_unchanged:
        raise RuntimeError("Attacker trigger generator changed during GM-03B-10.")
    if not attacker_optimizer_unchanged:
        raise RuntimeError("Attacker optimizer state changed during GM-03B-10.")
    if not attacker_scheduler_unchanged:
        raise RuntimeError("Attacker scheduler state changed during GM-03B-10.")
    if not attacker_checkpoint_unchanged:
        raise RuntimeError("Attacker checkpoint file changed during GM-03B-10.")
    if not fedformer_checkpoint_unchanged:
        raise RuntimeError("FEDformer checkpoint file changed during GM-03B-10.")
    if not victim_parameter_grads_empty:
        raise RuntimeError("Unexpected victim .grad accumulation detected.")

    # The GM-03B-04/05 gradient is intentionally NOT used as a reproduction
    # target: its attack branch had a zero-trigger input, while GM-03B-10 uses
    # the actual trigger. A changed gradient is expected and must be validated
    # against this run's own finite differences instead.

    # ------------------------------------------------------------------
    # 10. Write a new, immutable artifact directory.
    # ------------------------------------------------------------------
    report = {
        "experiment": "GM03B10",
        "status": "PASS" if finite_difference_verified else "FAIL",
        "dataset": "PEMS03",
        "victim_model": "FEDformer",
        "device": str(DEVICE),
        "seed": SEED,
        "window_ids": window_ids,
        "sample_index_source": str(Path(base.INDEX_PATH).resolve().relative_to(ROOT)),
        "batch_size": batch_size,
        "input_shape": list(x_norm.shape),
        "target_shape": list(target_raw.shape),
        "parameter_count": parameter_count,
        "training_mean_raw": train_mean,
        "training_std_raw": train_std,
        "fedformer_checkpoint": str(FEDFORMER_CHECKPOINT.relative_to(ROOT)),
        "fedformer_checkpoint_sha256": fedformer_checkpoint_hash,
        "attacker_checkpoint": str(ATTACKER_CHECKPOINT.relative_to(ROOT)),
        "attacker_checkpoint_sha256": attacker_checkpoint_hash,
        "gm03b08_prerequisite_status": gm08_report.get("status"),
        "attacked_sensor_count": int(len(atk_vars_np)),
        "attacked_sensor_order": atk_vars_np.tolist(),
        "trigger_length": int(attacker.trigger_len),
        "trigger_context_length": int(attacker.bef_tgr_len),
        "trigger_raw_shape": list(trigger_raw.shape),
        "trigger_normalized_shape": list(trigger_normalized.shape),
        "trigger_raw_sha256": tensor_digest(trigger_raw),
        "trigger_normalized_sha256": tensor_digest(trigger_normalized),
        "trigger_input_context_raw_sha256": tensor_digest(data_before_trigger_raw),
        "trigger_injection_position": "last 4 history positions; attacked sensors only",
        "trigger_injection_parity_with_attack_evaluate_set": True,
        "trigger_input_is_raw_before_predict_trigger": True,
        "predict_trigger_internal_normalization_used": True,
        "functional_target_operator": "ScaleTargetOperator",
        "target_indices": TARGET_INDICES,
        "target_scale": TARGET_SCALE,
        "target_operator_settings_are_provisional": True,
        "sparse_delta_fixture_sensors": sensors,
        "sparse_delta_fixture_is_research_support_selection": False,
        "sparse_delta_shape": list(delta_zero.shape),
        "delta_initialized_zero": True,
        "delta_optimizer_step": False,
        "victim_optimizer_step": False,
        "attacker_optimizer_step": False,
        "victim_training": False,
        "attacker_training": False,
        "poison_branch_target": "original clean future labels",
        "attack_branch_input": "actual Attacker trigger injected into history",
        "attack_branch_target": "provisional ScaleTargetOperator(clean future)",
        "attack_loss_raw": attack_loss_value,
        "poison_loss_raw_at_zero_delta": poison_loss_zero_value,
        "gradient_cosine_at_zero_delta": cosine_zero_value,
        "equation2_objective_at_zero_delta": objective_zero_value,
        "poison_gradient_norm_at_zero_delta": poison_norm_zero_value,
        "attack_gradient_norm": scalar(attack_grad_norm),
        "fixed_attack_gradient_norm_rechecked": attack_norm_check_value,
        "attack_active_parameter_tensors": int(attack_active_tensors),
        "delta_gradient_finite": bool(torch.isfinite(delta_gradient).all()),
        "delta_gradient_norm": gradient_norm_value,
        "autograd_directional_derivative": analytic_directional,
        "finite_difference_steps": FD_STEPS,
        "finite_difference_verified": finite_difference_verified,
        "finite_difference_relative_tolerance": FD_REL_TOL,
        "objective_repeat_spread": repeat_spread,
        "objective_repeat_tolerance": FD_REPEAT_TOL,
        "best_finite_difference_relative_error": best_row["relative_error"],
        "best_finite_difference_h": best_row["h"],
        "finite_difference_results": fd_rows,
        "gm03b04_gradient_reproduction_performed": False,
        "gm03b04_gradient_reproduction_reason": (
            "GM-03B-04/05 used a zero-trigger attack input; GM-03B-10 uses "
            "the actual GM-03B-08 trigger, so their delta gradients are not "
            "expected to match."
        ),
        "model_unchanged": model_unchanged,
        "attacker_unchanged": attacker_unchanged,
        "attacker_optimizer_state_unchanged": attacker_optimizer_unchanged,
        "attacker_scheduler_state_unchanged": attacker_scheduler_unchanged,
        "attacker_checkpoint_unchanged": attacker_checkpoint_unchanged,
        "fedformer_checkpoint_unchanged": fedformer_checkpoint_unchanged,
        "attacker_optimizer_state_digest_before": attacker_optimizer_before,
        "attacker_optimizer_state_digest_after": attacker_optimizer_after,
        "attacker_scheduler_state_digest_before": attacker_scheduler_before,
        "attacker_scheduler_state_digest_after": attacker_scheduler_after,
        "attacker_checkpoint_sha256_before": attacker_checkpoint_before_run,
        "attacker_checkpoint_sha256_after": attacker_checkpoint_after_run,
        "fedformer_checkpoint_sha256_before": fedformer_checkpoint_before_run,
        "fedformer_checkpoint_sha256_after": fedformer_checkpoint_after_run,
        "victim_parameter_grads_empty": victim_parameter_grads_empty,
        "target_pattern_from_attacker_checkpoint_loaded": True,
        "attack_evaluate_set_modified_target_discarded": True,
        "clean_label_invariant": True,
        "perturbation_budget_enforced": False,
        "scope": (
            "Trigger-aware Equation (2) derivative verification on the "
            "GM-03B-04 adjacent-window fixture. The actual GM-03B-08 Attacker "
            "generates the history trigger. The attack gradient uses the "
            "existing provisional ScaleTargetOperator target; the poison "
            "gradient uses clean future labels and a zero-initialized sparse "
            "raw-space delta. No delta optimization or model training occurs."
        ),
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)
    np.save(OUTPUT / "window_ids.npy", np.asarray(window_ids, dtype=np.int64))
    np.save(OUTPUT / "atk_vars.npy", atk_vars_np)
    np.save(OUTPUT / "trigger_raw_units.npy", trigger_raw.detach().cpu().numpy())
    np.save(OUTPUT / "trigger_normalized.npy", trigger_normalized.detach().cpu().numpy())
    np.save(OUTPUT / "trigger_context_raw.npy", data_before_trigger_raw.detach().cpu().numpy())
    np.save(OUTPUT / "x_clean_normalized.npy", x_norm.detach().cpu().numpy())
    np.save(OUTPUT / "x_attack_normalized.npy", x_attack_norm.detach().cpu().numpy())
    np.save(OUTPUT / "target_clean_raw.npy", target_raw.detach().cpu().numpy())
    np.save(OUTPUT / "target_functional_raw.npy", target_attack_raw.detach().cpu().numpy())
    np.save(OUTPUT / "delta_gradient_sparse.npy", delta_gradient.detach().cpu().numpy())

    with open(OUTPUT / "finite_difference_audit.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fd_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fd_rows)

    with open(OUTPUT / "parameter_manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["parameter_name", "numel"])
        for name, parameter in named_params:
            writer.writerow([name, parameter.numel()])

    source_paths = [
        ROOT / "run.py",
        ROOT / "attack.py",
        ROOT / "trigger.py",
        ROOT / "dataset.py",
        ROOT / "scripts/paper_a/gradient_matching/gm02_functional_targets.py",
        BASE_SCRIPT,
        Path(__file__).resolve(),
    ]
    source_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in source_paths
        if path.is_file()
    }
    report["source_sha256"] = source_hashes
    report["raw_dataset_sha256"] = sha256_file(config.Dataset.data_filename)
    report["fft_features_sha256"] = sha256_array(channel_features)
    report["selected_fft_features_sha256"] = sha256_array(selected_features)

    save_json(OUTPUT / "report.json", report)
    with open(OUTPUT / "run_status.txt", "w", encoding="utf-8") as handle:
        handle.write(report["status"] + "\n")

    output_hashes = {
        path.name: sha256_file(path)
        for path in sorted(OUTPUT.iterdir())
        if path.is_file() and path.name != "sha256_manifest.json"
    }
    save_json(OUTPUT / "sha256_manifest.json", {
        "experiment": "GM03B10",
        "source_sha256": source_hashes,
        "input_checkpoint_sha256": {
            "fedformer": fedformer_checkpoint_hash,
            "attacker": attacker_checkpoint_hash,
        },
        "output_sha256": output_hashes,
    })

    print("\nGM-03B-10 REPORT")
    print(json.dumps(report, indent=2))
    print("OUTPUT:", OUTPUT)
    print("GM-03B-10", report["status"])

    if not finite_difference_verified:
        raise RuntimeError(
            "GM-03B-10 finite-difference verification failed; inspect report.json."
        )


if __name__ == "__main__":
    main()
