import os
import sys
import csv
import json
import hashlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from run import parser_args
from dataset import load_raw_data, TimeDataset
from attack import Attacker, fft_compress


CHECKPOINT = ROOT / "checkpoints/attacker_PEMS03.pth"

GM07 = ROOT / (
    "experiments/"
    "paper_a_gm03b07_tgrgcn_reconstruction_v1"
)

OUTPUT = ROOT / (
    "experiments/"
    "paper_a_gm03b08_attacker_trigger_parity_v1"
)

EXPECTED_CHECKPOINT_SHA256 = (
    "165c4c3eca9775e6a91c42dc50f4cc92"
    "a7d7ae802c977af8f2d5072ca55e1df8"
)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

# Numerical comparison tolerances only.
# These are NOT perturbation budgets or epsilon.
FEATURE_RTOL = 1e-7
FEATURE_ATOL = 1e-8

NORMALIZED_RTOL = 1e-5
NORMALIZED_ATOL = 1e-6

RAW_RTOL = 1e-5
RAW_ATOL = 1e-4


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


def sha256_array(array):
    array = np.ascontiguousarray(array)

    h = hashlib.sha256()
    h.update(str(array.dtype).encode())
    h.update(str(array.shape).encode())
    h.update(array.tobytes())

    return h.hexdigest()


def tensor_digest(tensor):
    return sha256_array(
        tensor.detach().cpu().contiguous().numpy()
    )


def module_digest(module):
    h = hashlib.sha256()

    for name, tensor in module.state_dict().items():
        h.update(name.encode())
        h.update(
            tensor.detach()
            .cpu()
            .contiguous()
            .numpy()
            .tobytes()
        )

    return h.hexdigest()


def nested_digest(obj):
    h = hashlib.sha256()

    def update(value):
        if torch.is_tensor(value):
            h.update(b"TENSOR")
            h.update(str(value.dtype).encode())
            h.update(str(tuple(value.shape)).encode())
            h.update(
                value.detach().cpu().contiguous()
                .numpy().tobytes()
            )

        elif isinstance(value, np.ndarray):
            h.update(b"ARRAY")
            h.update(sha256_array(value).encode())

        elif isinstance(value, dict):
            h.update(b"DICT")
            for key in sorted(value, key=str):
                update(key)
                update(value[key])

        elif isinstance(value, (list, tuple)):
            h.update(type(value).__name__.encode())
            for item in value:
                update(item)

        else:
            h.update(repr(value).encode())

    update(obj)
    return h.hexdigest()


def canonical_input(array, num_sensors, input_len):
    array = np.asarray(array, dtype=np.float32)

    if array.shape == (num_sensors, input_len):
        array = array[None, :, :]

    elif array.shape == (
        num_sensors, 1, input_len
    ):
        array = array[:, 0, :][None, :, :]

    if array.shape != (
        1, num_sensors, input_len
    ):
        raise RuntimeError(
            f"Unexpected probe shape: {array.shape}"
        )

    return np.ascontiguousarray(array)


def canonical_trigger(array, num_sensors, trigger_len):
    array = np.asarray(array, dtype=np.float32)

    if array.shape == (num_sensors, trigger_len):
        array = array[None, :, :]

    elif array.shape == (
        num_sensors, 1, trigger_len
    ):
        array = array[:, 0, :][None, :, :]

    if array.shape != (
        1, num_sensors, trigger_len
    ):
        raise RuntimeError(
            f"Unexpected trigger shape: {array.shape}"
        )

    return np.ascontiguousarray(array)


def comparison(a, b, rtol, atol):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if a.shape != b.shape:
        return {
            "shape_match": False,
            "max_abs_error": None,
            "relative_l2_error": None,
            "passed": False,
        }

    diff = a - b

    max_abs = float(np.max(np.abs(diff)))

    denominator = max(
        float(np.linalg.norm(b.ravel())),
        np.finfo(np.float64).tiny
    )

    relative_l2 = float(
        np.linalg.norm(diff.ravel()) / denominator
    )

    passed = bool(
        np.allclose(a, b, rtol=rtol, atol=atol)
    )

    return {
        "shape_match": True,
        "max_abs_error": max_abs,
        "relative_l2_error": relative_l2,
        "rtol": rtol,
        "atol": atol,
        "passed": passed,
    }


def print_check(name, passed):
    print(
        f"[{'PASS' if passed else 'FAIL'}] {name}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)
    print("PAPER A — GM-03B-08")
    print("INDEPENDENT ATTACKER TRIGGER PARITY VALIDATION")
    print("=" * 76)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUTPUT}"
        )

    for path in [
        CHECKPOINT,
        GM07 / "atk_vars.npy",
        GM07 / "sim_feats.npy",
        GM07 / "probe_input_normalized.npy",
        GM07 / "trigger_normalized.npy",
        GM07 / "trigger_raw_units.npy",
        GM07 / "residual_normalized.npy",
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    checkpoint_hash_before = sha256_file(CHECKPOINT)

    if checkpoint_hash_before != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("Attacker checkpoint SHA256 mismatch.")

    config = parser_args()

    if config.dataset != "PEMS03":
        raise RuntimeError("Expected PEMS03.")

    if config.model_name != "FEDformer":
        raise RuntimeError("Expected FEDformer.")

    # --------------------------------------------------------
    # 1. CONFIGURATION AND CHECKPOINT
    # --------------------------------------------------------

    state = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    assert state["trigger_len"] == 4
    assert state["pattern_len"] == 7
    assert state["bef_tgr_len"] == 6
    assert state["fct_input_len"] == 12
    assert state["fct_output_len"] == 12

    assert config.trigger_len == 4
    assert config.pattern_len == 7
    assert config.bef_tgr_len == 6
    assert config.hidden_dim == 64
    assert abs(float(config.epsilon) - 0.2) < 1e-12

    assert abs(float(config.alpha_s) - 0.3) < 1e-12
    assert abs(float(config.alpha_t) - 0.03) < 1e-12

    print("Device:", DEVICE)
    print("Checkpoint SHA256:", checkpoint_hash_before)
    print("Checkpoint metadata: PASS")

    # --------------------------------------------------------
    # 2. RECONSTRUCT THE ORIGINAL DATA PIPELINE
    # --------------------------------------------------------

    mean, std, train_raw, test_raw = load_raw_data(
        config.Dataset
    )

    mean = float(np.asarray(mean).reshape(-1)[0])
    std = float(np.asarray(std).reshape(-1)[0])

    assert train_raw.shape == (15724, 358, 1)
    assert np.isfinite(train_raw).all()
    assert std > 0

    print("\nDATA")
    print("Training shape:", train_raw.shape)
    print("Mean:", mean)
    print("Std:", std)

    train_set = TimeDataset(
        train_raw,
        mean,
        std,
        DEVICE,
        num_for_hist=12,
        num_for_futr=12
    )

    # Reuse the exact original repository FFT function.
    # Do not substitute a corrected FFT implementation here.
    channel_features = fft_compress(
        train_raw,
        n_components=200
    )

    assert channel_features.shape == (358, 600)
    assert np.isfinite(channel_features).all()

    # --------------------------------------------------------
    # 3. VERIFY GM-03B-07 SENSOR AND FEATURE PROVENANCE
    # --------------------------------------------------------

    atk_vars_np = np.load(
        GM07 / "atk_vars.npy"
    ).astype(np.int64).reshape(-1)

    saved_sim_feats = np.load(
        GM07 / "sim_feats.npy"
    )

    checkpoint_atk_vars = np.asarray(
        state["atk_vars"]
    ).astype(np.int64).reshape(-1)

    assert len(atk_vars_np) == 107
    assert len(np.unique(atk_vars_np)) == 107
    assert np.array_equal(
        atk_vars_np,
        checkpoint_atk_vars
    )

    selected_features = channel_features[atk_vars_np]

    if saved_sim_feats.shape == channel_features.shape:
        feature_reference = channel_features
    elif saved_sim_feats.shape == selected_features.shape:
        feature_reference = selected_features
    else:
        raise RuntimeError(
            "GM-03B-07 sim_feats shape mismatch: "
            f"{saved_sim_feats.shape}"
        )

    feature_audit = comparison(
        saved_sim_feats,
        feature_reference,
        FEATURE_RTOL,
        FEATURE_ATOL
    )

    print("\nFEATURE PROVENANCE")
    print("Full FFT features:", channel_features.shape)
    print("Selected features:", selected_features.shape)
    print("Saved features:", saved_sim_feats.shape)
    print("Feature max error:", feature_audit["max_abs_error"])

    if not feature_audit["passed"]:
        raise RuntimeError(
            "GM-03B-07 FFT feature reconstruction mismatch."
        )

    # --------------------------------------------------------
    # 4. LOAD THE ACTUAL ATTACKER CLASS
    # --------------------------------------------------------

    target_pattern = torch.as_tensor(
        state["target_pattern"],
        dtype=torch.float32,
        device=DEVICE
    )

    atk_vars_tensor = torch.as_tensor(
        atk_vars_np,
        dtype=torch.long,
        device=DEVICE
    )

    # Attacker.__init__ creates Adam and MultiStepLR.
    # They are needed for the actual repository object.
    # No optimizer step will be executed.

    attacker = Attacker(
        dataset=train_set,
        channel_features=channel_features,
        atk_vars=atk_vars_tensor,
        config=config,
        target_pattern=target_pattern,
        device=DEVICE
    )

    attacker.load_state_dict(state)
    attacker.eval()

    assert attacker.trigger_len == 4
    assert attacker.pattern_len == 7
    assert attacker.bef_tgr_len == 6

    assert np.array_equal(
        attacker.atk_vars.detach().cpu().numpy(),
        atk_vars_np
    )

    reconstructed_sim_feats = (
        attacker.trigger_generator.sim_feats
        .detach().cpu().numpy()
    )

    sim_feature_audit = comparison(
        reconstructed_sim_feats,
        selected_features.astype(np.float32),
        FEATURE_RTOL,
        FEATURE_ATOL
    )

    if not sim_feature_audit["passed"]:
        raise RuntimeError(
            "Attacker selected features mismatch."
        )

    assert not attacker.trigger_generator.training

    print("\nATTACKER")
    print("Attacker class:", type(attacker).__name__)
    print("Generator:", type(attacker.trigger_generator).__name__)
    print("Attacked sensors:", len(attacker.atk_vars))
    print("Trigger length:", attacker.trigger_len)
    print("Generator mode: EVAL")
    print("Actual Attacker checkpoint loading: PASS")

    # --------------------------------------------------------
    # 5. LOAD THE EXACT GM-03B-07 PROBE
    # --------------------------------------------------------

    probe_norm_np = canonical_input(
        np.load(GM07 / "probe_input_normalized.npy"),
        num_sensors=107,
        input_len=6
    )

    ref_trigger_norm = canonical_trigger(
        np.load(GM07 / "trigger_normalized.npy"),
        num_sensors=107,
        trigger_len=4
    )

    ref_trigger_raw = canonical_trigger(
        np.load(GM07 / "trigger_raw_units.npy"),
        num_sensors=107,
        trigger_len=4
    )

    ref_residual_norm = canonical_trigger(
        np.load(GM07 / "residual_normalized.npy"),
        num_sensors=107,
        trigger_len=4
    )

    probe_norm = torch.as_tensor(
        probe_norm_np,
        dtype=torch.float32,
        device=DEVICE
    )

    # predict_trigger expects RAW data.
    # Convert the exact normalized probe to raw units.
    probe_raw = train_set.denormalize(probe_norm)

    # Verify the normalization round-trip.
    probe_roundtrip = train_set.normalize(probe_raw)

    probe_audit = comparison(
        probe_roundtrip.detach().cpu().numpy(),
        probe_norm_np,
        NORMALIZED_RTOL,
        NORMALIZED_ATOL
    )

    # --------------------------------------------------------
    # 6. DIRECT GENERATOR INFERENCE
    # --------------------------------------------------------

    model_digest_before = module_digest(
        attacker.trigger_generator
    )

    dataset_digest_before = {
        "data": tensor_digest(train_set.data),
        "poisoned_data": tensor_digest(
            train_set.poisoned_data
        )
    }

    optimizer_digest_before = nested_digest(
        attacker.attack_optim.state_dict()
    )

    checkpoint_hash_before_inference = sha256_file(
        CHECKPOINT
    )

    with torch.no_grad():

        direct_trigger_norm, direct_residual_norm = (
            attacker.trigger_generator(
                probe_norm.reshape(-1, 6)
            )
        )

        # ----------------------------------------------------
        # 7. ORIGINAL ATTACKER.PREDICT_TRIGGER INFERENCE
        # ----------------------------------------------------

        attacker_trigger_raw, attacker_residual_norm = (
            attacker.predict_trigger(probe_raw)
        )

        attacker_trigger_norm = train_set.normalize(
            attacker_trigger_raw
        )

    # Direct inference converted to raw units.
    direct_trigger_raw = train_set.denormalize(
        direct_trigger_norm
    )

    # --------------------------------------------------------
    # 8. NUMERICAL PARITY AUDIT
    # --------------------------------------------------------

    metrics = {}

    metrics["probe_normalization_roundtrip"] = probe_audit

    metrics["direct_vs_gm07_normalized_trigger"] = comparison(
        direct_trigger_norm.cpu().numpy(),
        ref_trigger_norm,
        NORMALIZED_RTOL,
        NORMALIZED_ATOL
    )

    metrics["direct_vs_gm07_raw_trigger"] = comparison(
        direct_trigger_raw.cpu().numpy(),
        ref_trigger_raw,
        RAW_RTOL,
        RAW_ATOL
    )

    metrics["direct_vs_gm07_residual"] = comparison(
        direct_residual_norm.cpu().numpy(),
        ref_residual_norm,
        NORMALIZED_RTOL,
        NORMALIZED_ATOL
    )

    metrics["attacker_vs_direct_raw_trigger"] = comparison(
        attacker_trigger_raw.cpu().numpy(),
        direct_trigger_raw.cpu().numpy(),
        RAW_RTOL,
        RAW_ATOL
    )

    metrics["attacker_vs_direct_normalized_trigger"] = comparison(
        attacker_trigger_norm.cpu().numpy(),
        direct_trigger_norm.cpu().numpy(),
        NORMALIZED_RTOL,
        NORMALIZED_ATOL
    )

    metrics["attacker_vs_direct_residual"] = comparison(
        attacker_residual_norm.cpu().numpy(),
        direct_residual_norm.cpu().numpy(),
        NORMALIZED_RTOL,
        NORMALIZED_ATOL
    )

    print("\nNUMERICAL PARITY")

    for name, result in metrics.items():
        print(
            f"{name}: "
            f"max_abs={result['max_abs_error']} | "
            f"relative_l2={result['relative_l2_error']} | "
            f"PASS={result['passed']}"
        )

    # --------------------------------------------------------
    # 9. INTEGRITY AUDIT
    # --------------------------------------------------------

    model_digest_after = module_digest(
        attacker.trigger_generator
    )

    dataset_digest_after = {
        "data": tensor_digest(train_set.data),
        "poisoned_data": tensor_digest(
            train_set.poisoned_data
        )
    }

    optimizer_digest_after = nested_digest(
        attacker.attack_optim.state_dict()
    )

    checkpoint_hash_after = sha256_file(CHECKPOINT)

    parameter_grads_empty = all(
        parameter.grad is None
        for parameter in attacker.trigger_generator.parameters()
    )

    checks = {
        "checkpoint_hash": (
            checkpoint_hash_after == EXPECTED_CHECKPOINT_SHA256
        ),
        "checkpoint_unchanged": (
            checkpoint_hash_before_inference == checkpoint_hash_after
        ),
        "configuration_match": True,
        "sensor_order_match": True,
        "fft_feature_parity": feature_audit["passed"],
        "attacker_feature_parity": sim_feature_audit["passed"],
        "probe_normalization_roundtrip": (
            probe_audit["passed"]
        ),
        "direct_vs_gm07_normalized_trigger": (
            metrics["direct_vs_gm07_normalized_trigger"]["passed"]
        ),
        "direct_vs_gm07_raw_trigger": (
            metrics["direct_vs_gm07_raw_trigger"]["passed"]
        ),
        "direct_vs_gm07_residual": (
            metrics["direct_vs_gm07_residual"]["passed"]
        ),
        "attacker_vs_direct_raw_trigger": (
            metrics["attacker_vs_direct_raw_trigger"]["passed"]
        ),
        "attacker_vs_direct_normalized_trigger": (
            metrics["attacker_vs_direct_normalized_trigger"]["passed"]
        ),
        "attacker_vs_direct_residual": (
            metrics["attacker_vs_direct_residual"]["passed"]
        ),
        "model_unchanged": (
            model_digest_before == model_digest_after
        ),
        "dataset_unchanged": (
            dataset_digest_before == dataset_digest_after
        ),
        "optimizer_state_unchanged": (
            optimizer_digest_before == optimizer_digest_after
        ),
        "parameter_grads_empty": parameter_grads_empty,
        "generator_eval_mode": (
            not attacker.trigger_generator.training
        ),
        "finite_trigger": bool(
            torch.isfinite(attacker_trigger_raw).all()
        ),
        "finite_residual": bool(
            torch.isfinite(attacker_residual_norm).all()
        ),
    }

    print("\nINTEGRITY CHECKS")

    for name, passed in checks.items():
        print_check(name, passed)

    # --------------------------------------------------------
    # 10. SAVE INDEPENDENT ARTIFACTS
    # --------------------------------------------------------

    OUTPUT.mkdir(parents=True, exist_ok=False)

    np.save(
        OUTPUT / "probe_input_normalized.npy",
        probe_norm.cpu().numpy()
    )

    np.save(
        OUTPUT / "probe_input_raw.npy",
        probe_raw.cpu().numpy()
    )

    np.save(
        OUTPUT / "direct_trigger_normalized.npy",
        direct_trigger_norm.cpu().numpy()
    )

    np.save(
        OUTPUT / "direct_trigger_raw.npy",
        direct_trigger_raw.cpu().numpy()
    )

    np.save(
        OUTPUT / "attacker_trigger_normalized.npy",
        attacker_trigger_norm.cpu().numpy()
    )

    np.save(
        OUTPUT / "attacker_trigger_raw.npy",
        attacker_trigger_raw.cpu().numpy()
    )

    np.save(
        OUTPUT / "direct_residual_normalized.npy",
        direct_residual_norm.cpu().numpy()
    )

    np.save(
        OUTPUT / "attacker_residual_normalized.npy",
        attacker_residual_norm.cpu().numpy()
    )

    with open(
        OUTPUT / "parity_metrics.csv",
        "w",
        newline=""
    ) as f:

        fields = [
            "comparison",
            "shape_match",
            "max_abs_error",
            "relative_l2_error",
            "rtol",
            "atol",
            "passed"
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        for name, result in metrics.items():
            writer.writerow({
                "comparison": name,
                **result
            })

    status = (
        "PASS" if all(checks.values()) else "FAIL"
    )

    report = {
        "experiment": "GM03B08",
        "status": status,
        "dataset": "PEMS03",
        "model": "FEDformer",
        "device": str(DEVICE),
        "checkpoint_sha256": checkpoint_hash_after,
        "checkpoint_epoch": 65,
        "attacked_sensor_count": 107,
        "trigger_length": 4,
        "input_length": 6,
        "probe_shape": list(probe_norm.shape),
        "direct_trigger_shape": list(
            direct_trigger_norm.shape
        ),
        "attacker_trigger_shape": list(
            attacker_trigger_raw.shape
        ),
        "training_mean_raw": mean,
        "training_std_raw": std,
        "fft_feature_shape": list(channel_features.shape),
        "selected_feature_shape": list(selected_features.shape),
        "fft_feature_sha256": sha256_array(channel_features),
        "selected_feature_sha256": sha256_array(selected_features),
        "metrics": metrics,
        "checks": checks,
        "model_digest_before": model_digest_before,
        "model_digest_after": model_digest_after,
        "dataset_digest_before": dataset_digest_before,
        "dataset_digest_after": dataset_digest_after,
        "optimizer_digest_before": optimizer_digest_before,
        "optimizer_digest_after": optimizer_digest_after,
        "optimizer_created_by_attacker_constructor": True,
        "optimizer_step_executed": False,
        "victim_training": False,
        "checkpoint_modified": False,
        "source_data_modified": False,
        "delta_optimization": False,
        "delta_budget_selected": False,
        "trigger_budget_changed": False,
        "epsilon_changed": False,
        "source_hashes": {
            "attack.py": sha256_file(ROOT / "attack.py"),
            "trigger.py": sha256_file(ROOT / "trigger.py"),
            "dataset.py": sha256_file(ROOT / "dataset.py"),
        },
        "scope": (
            "Independent validation of the original Attacker "
            "predict_trigger path against GM-03B-07 direct "
            "TgrGCN inference using the same checkpoint, "
            "FFT features, sensor ordering and probe input. "
            "No optimizer step, victim training, delta "
            "optimization or budget selection."
        )
    }

    with open(OUTPUT / "report.json", "w") as f:
        json.dump(report, f, indent=2)

    with open(OUTPUT / "run_status.txt", "w") as f:
        f.write(status + "\n")

    print("\n" + "=" * 76)
    print("GM-03B-08 REPORT")
    print(json.dumps(report, indent=2))
    print("OUTPUT:", OUTPUT)
    print("GM-03B-08:", status)
    print("=" * 76)

    if status != "PASS":
        raise RuntimeError(
            "GM-03B-08 parity validation failed."
        )


if __name__ == "__main__":
    main()
