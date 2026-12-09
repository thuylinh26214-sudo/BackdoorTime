import os
import sys
import json
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from run import parser_args
from attack import fft_compress
from trigger import TgrGCN


SEED = 1
N_COMPONENTS = 200
PROBE_END = 100

CHECKPOINT = ROOT / "checkpoints/attacker_PEMS03.pth"
OUTPUT = ROOT / "experiments/paper_a_gm03b07_tgrgcn_reconstruction_v1"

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


def sha256_array(array):
    array = np.ascontiguousarray(array)
    h = hashlib.sha256()

    h.update(str(array.dtype).encode())
    h.update(
        np.asarray(array.shape, dtype=np.int64).tobytes()
    )
    h.update(array.tobytes())

    return h.hexdigest()


def tensor_digest(model):
    h = hashlib.sha256()

    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(
            tensor.detach().cpu().contiguous()
            .numpy().tobytes()
        )

    return h.hexdigest()


def check(condition, message):
    if not condition:
        raise RuntimeError("FAIL: " + message)

    print("[PASS]", message)


def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()

    return np.asarray(value)


def main():

    print("=" * 76)
    print("GM-03B-07 TgrGCN RECONSTRUCTION")
    print("=" * 76)

    check(not OUTPUT.exists(), "Output directory does not exist")
    check(CHECKPOINT.is_file(), "Attacker checkpoint exists")

    config = parser_args()

    check(config.dataset == "PEMS03", "Dataset is PEMS03")
    check(config.model_name == "FEDformer", "Model is FEDformer")

    expected_config = {
        "trigger_len": 4,
        "pattern_len": 7,
        "bef_tgr_len": 6,
        "hidden_dim": 64,
    }

    for key, expected in expected_config.items():
        actual = getattr(config, key)
        check(
            int(actual) == expected,
            f"Configuration {key} = {expected}"
        )

    check(
        abs(float(config.epsilon) - 0.2) < 1e-12,
        "epsilon = 0.2"
    )

    check(
        abs(float(config.alpha_s) - 0.3) < 1e-12,
        "alpha_s = 0.3"
    )

    # --------------------------------------------------
    # 1. RAW DATA
    # --------------------------------------------------

    data_path = Path(config.Dataset.data_filename)

    if not data_path.is_absolute():
        data_path = ROOT / data_path

    check(data_path.is_file(), "Raw PEMS03 file exists")

    raw_hash = sha256_file(data_path)

    with np.load(data_path) as archive:
        raw_data = archive["data"]

    check(
        raw_data.shape == (26208, 358, 1),
        "Raw dataset shape = (26208, 358, 1)"
    )

    check(
        np.isfinite(raw_data).all(),
        "Raw dataset contains finite values"
    )

    train_raw = raw_data[
        :int(0.6 * raw_data.shape[0])
    ]

    check(
        train_raw.shape == (15724, 358, 1),
        "Training split shape = (15724, 358, 1)"
    )

    mean_arr = np.mean(train_raw, axis=(0, 1))
    std_arr = np.std(train_raw, axis=(0, 1))

    if len(mean_arr.shape) == 1:
        mean = float(mean_arr[0])
        std = float(std_arr[0])
    else:
        mean = float(mean_arr)
        std = float(std_arr)

    check(std > 0, "Training standard deviation is positive")

    # --------------------------------------------------
    # 2. LOAD CHECKPOINT
    # --------------------------------------------------

    checkpoint_hash = sha256_file(CHECKPOINT)

    state = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False
    )

    required_keys = {
        "trigger_generator",
        "atk_vars",
        "target_pattern",
        "trigger_len",
        "pattern_len",
        "bef_tgr_len",
        "alpha_s",
        "alpha_t",
        "lam_norm",
        "attack_optim",
        "atk_scheduler",
    }

    check(
        required_keys.issubset(state.keys()),
        "Checkpoint contains required attacker fields"
    )

    check(
        int(state["trigger_len"]) == 4,
        "Checkpoint trigger_len = 4"
    )

    check(
        int(state["pattern_len"]) == 7,
        "Checkpoint pattern_len = 7"
    )

    check(
        int(state["bef_tgr_len"]) == 6,
        "Checkpoint bef_tgr_len = 6"
    )

    check(
        abs(float(state["alpha_s"]) - 0.3) < 1e-12,
        "Checkpoint alpha_s = 0.3"
    )

    saved_atk_vars = to_numpy(
        state["atk_vars"]
    ).astype(np.int64).reshape(-1)

    check(
        len(saved_atk_vars) == 107,
        "Checkpoint has 107 attacked sensors"
    )

    check(
        len(np.unique(saved_atk_vars)) == 107,
        "Checkpoint sensors are unique"
    )

    # --------------------------------------------------
    # 3. RECONSTRUCT SENSOR SELECTION
    # --------------------------------------------------

    np.random.seed(SEED)

    spatial_poison_num = max(
        int(round(train_raw.shape[1] * config.alpha_s)),
        1
    )

    reconstructed_atk_vars = np.random.choice(
        np.arange(train_raw.shape[1]),
        size=spatial_poison_num,
        replace=False
    )

    check(
        np.array_equal(
            reconstructed_atk_vars,
            saved_atk_vars
        ),
        "Seed-1 sensor order matches checkpoint exactly"
    )

    atk_vars = torch.as_tensor(
        saved_atk_vars,
        dtype=torch.long,
        device=DEVICE
    )

    # --------------------------------------------------
    # 4. RECONSTRUCT ORIGINAL FFT FEATURES
    # --------------------------------------------------

    sim_feats = fft_compress(
        train_raw,
        n_components=N_COMPONENTS
    )

    check(
        sim_feats.shape == (358, 600),
        "FFT feature shape = (358, 600)"
    )

    check(
        np.isfinite(sim_feats).all(),
        "FFT features are finite"
    )

    check(
        sim_feats.shape[1] == 3 * N_COMPONENTS,
        "FFT feature dimension = 3 x 200"
    )

    selected_features = sim_feats[saved_atk_vars]

    check(
        selected_features.shape == (107, 600),
        "Selected spatial features shape = (107, 600)"
    )

    # --------------------------------------------------
    # 5. VERIFY TARGET PATTERN
    # --------------------------------------------------

    expected_target = (
        np.asarray(config.Target_Pattern, dtype=np.float32)
        * std
    )

    saved_target = to_numpy(
        state["target_pattern"]
    )

    check(
        saved_target.shape == (7,),
        "Checkpoint target pattern has length 7"
    )

    check(
        np.allclose(
            saved_target,
            expected_target,
            rtol=1e-5,
            atol=1e-6
        ),
        "Target pattern matches historical config"
    )

    # --------------------------------------------------
    # 6. INITIALIZE AND LOAD TGRGCN
    # --------------------------------------------------

    model = TgrGCN(
        config,
        sim_feats=sim_feats,
        atk_vars=atk_vars,
        device=DEVICE
    ).to(DEVICE)

    check(
        tuple(model.sim_feats.shape) == (107, 600),
        "TgrGCN sim_feats shape = (107, 600)"
    )

    generator_state = state["trigger_generator"]

    check(
        not any(
            "sim_feats" in key
            for key in generator_state
        ),
        "sim_feats is reconstructed externally"
    )

    load_result = model.load_state_dict(
        generator_state,
        strict=True
    )

    check(
        len(load_result.missing_keys) == 0,
        "No missing checkpoint keys"
    )

    check(
        len(load_result.unexpected_keys) == 0,
        "No unexpected checkpoint keys"
    )

    model.eval()

    before_digest = tensor_digest(model)

    # --------------------------------------------------
    # 7. RECONSTRUCT ADJACENCY
    # --------------------------------------------------

    with torch.inference_mode():

        adjacency = model.cal_structure()

        check(
            torch.isfinite(adjacency).all().item(),
            "Adjacency is finite"
        )

        symmetry_error = (
            adjacency - adjacency.T
        ).abs().max().item()

        check(
            symmetry_error < 1e-6,
            "Adjacency is symmetric"
        )

        diagonal_error = (
            torch.diag(adjacency) - 1
        ).abs().max().item()

        check(
            diagonal_error < 1e-6,
            "Adjacency has unit self-loops"
        )

        check(
            adjacency.min().item() >= -1e-7,
            "Adjacency has no negative values"
        )

        degree = adjacency.sum(dim=1)

        check(
            (degree > 0).all().item(),
            "All adjacency degrees are positive"
        )

        D = torch.diag(
            torch.pow(degree, -0.5)
        )

        adjacency_normalized = (
            D @ adjacency @ D
        )

        normalized_symmetry_error = (
            adjacency_normalized
            - adjacency_normalized.T
        ).abs().max().item()

        check(
            normalized_symmetry_error < 1e-6,
            "Normalized adjacency is symmetric"
        )

    # --------------------------------------------------
    # 8. CREATE DETERMINISTIC PROBE INPUT
    # --------------------------------------------------

    input_dim = config.bef_tgr_len

    check(
        PROBE_END >= input_dim
        and PROBE_END <= len(train_raw),
        "Probe index is valid"
    )

    probe_window = train_raw[
        PROBE_END - input_dim:PROBE_END,
        saved_atk_vars,
        0
    ].T.copy()

    check(
        probe_window.shape == (107, 6),
        "Probe input shape = (107, 6)"
    )

    probe_normalized = (
        probe_window - mean
    ) / std

    x = torch.as_tensor(
        probe_normalized,
        dtype=torch.float32,
        device=DEVICE
    )

    # --------------------------------------------------
    # 9. TRIGGER INFERENCE
    # --------------------------------------------------

    with torch.inference_mode():

        trigger_normalized, residual_normalized = model(x)

        trigger_raw = (
            trigger_normalized * std + mean
        )

        trigger_raw_layout = trigger_raw.reshape(
            -1, 1, config.trigger_len
        )

        trigger_repeat, residual_repeat = model(x)

    check(
        tuple(trigger_normalized.shape) == (1, 107, 4),
        "Trigger generator output shape = (1, 107, 4)"
    )

    check(
        tuple(trigger_raw_layout.shape) == (107, 1, 4),
        "Attacker prediction layout = (107, 1, 4)"
    )

    check(
        torch.isfinite(trigger_raw).all().item(),
        "Trigger output is finite"
    )

    check(
        torch.isfinite(residual_normalized).all().item(),
        "Trigger residual is finite"
    )

    repeat_error = (
        trigger_normalized - trigger_repeat
    ).abs().max().item()

    check(
        repeat_error < 1e-7,
        "Repeated inference is deterministic"
    )

    check(
        torch.allclose(
            residual_normalized,
            residual_repeat,
            rtol=0,
            atol=1e-7
        ),
        "Repeated residual is deterministic"
    )

    # The sum of the two bounded components cannot exceed epsilon.
    residual_bound = (
        residual_normalized.abs().max().item()
    )

    check(
        residual_bound <= float(config.epsilon) + 1e-6,
        "Normalized residual respects epsilon bound"
    )

    after_digest = tensor_digest(model)

    check(
        before_digest == after_digest,
        "Model parameters unchanged during inference"
    )

    # --------------------------------------------------
    # 10. SAVE RECONSTRUCTION ARTIFACTS
    # --------------------------------------------------

    OUTPUT.mkdir(parents=True, exist_ok=False)

    np.save(
        OUTPUT / "atk_vars.npy",
        saved_atk_vars
    )

    np.save(
        OUTPUT / "sim_feats.npy",
        sim_feats
    )

    np.save(
        OUTPUT / "adjacency.npy",
        adjacency.cpu().numpy()
    )

    np.save(
        OUTPUT / "adjacency_normalized.npy",
        adjacency_normalized.cpu().numpy()
    )

    np.save(
        OUTPUT / "probe_input_normalized.npy",
        probe_normalized
    )

    np.save(
        OUTPUT / "trigger_normalized.npy",
        trigger_normalized.cpu().numpy()
    )

    np.save(
        OUTPUT / "trigger_raw_units.npy",
        trigger_raw_layout.cpu().numpy()
    )

    np.save(
        OUTPUT / "residual_normalized.npy",
        residual_normalized.cpu().numpy()
    )

    source_files = [
        "run.py",
        "attack.py",
        "trigger.py",
        "configs/train_config.yaml",
        "configs/default_config.yaml",
    ]

    source_hashes = {
        name: sha256_file(ROOT / name)
        for name in source_files
    }

    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True
        ).strip()

        git_status = subprocess.check_output(
            ["git", "status", "--short"],
            cwd=ROOT,
            text=True
        ).strip()

    except Exception:
        git_commit = None
        git_status = None

    metadata = {
        "experiment": "GM-03B-07",
        "status": "PASS",
        "dataset": "PEMS03",
        "model": "TgrGCN",

        "device": str(DEVICE),

        "seed": SEED,
        "n_components": N_COMPONENTS,

        "raw_dataset_sha256": raw_hash,
        "checkpoint_sha256": checkpoint_hash,
        "sim_feats_sha256": sha256_array(sim_feats),

        "source_hashes": source_hashes,
        "git_commit": git_commit,
        "git_status": git_status,

        "training_shape": list(train_raw.shape),
        "mean": mean,
        "std": std,

        "atk_vars_count": int(len(saved_atk_vars)),
        "atk_vars_order": saved_atk_vars.tolist(),

        "sim_feats_shape": list(sim_feats.shape),
        "selected_features_shape": list(selected_features.shape),

        "trigger_config": expected_config,
        "epsilon": float(config.epsilon),
        "alpha_s": float(config.alpha_s),
        "alpha_t": float(config.alpha_t),

        "target_pattern": saved_target.tolist(),

        "adjacency_shape": list(adjacency.shape),
        "adjacency_symmetry_error": symmetry_error,
        "normalized_adjacency_symmetry_error":
            normalized_symmetry_error,

        "probe_end": PROBE_END,
        "probe_input_shape": list(probe_window.shape),

        "trigger_generator_output_shape":
            list(trigger_normalized.shape),

        "trigger_raw_layout_shape":
            list(trigger_raw_layout.shape),

        "repeat_error": repeat_error,
        "residual_bound": residual_bound,

        "model_digest_before": before_digest,
        "model_digest_after": after_digest,

        "training_performed": False,
        "optimizer_step_performed": False,
        "checkpoint_modified": False,
        "raw_dataset_modified": False,
    }

    with open(
        OUTPUT / "metadata.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=2)

    print()
    print("=" * 76)
    print("GM-03B-07 COMPLETE")
    print("Output:", OUTPUT)
    print("Checkpoint SHA256:", checkpoint_hash)
    print("FFT SHA256:", metadata["sim_feats_sha256"])
    print("Adjacency shape:", tuple(adjacency.shape))
    print("Trigger shape:", tuple(trigger_raw_layout.shape))
    print("Repeat error:", repeat_error)
    print("=" * 76)


if __name__ == "__main__":
    main()
