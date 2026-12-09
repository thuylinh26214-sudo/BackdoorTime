import json
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]

GM07 = ROOT / "experiments/paper_a_gm03b07_tgrgcn_reconstruction_v1"
GM08 = ROOT / "experiments/paper_a_gm03b08_attacker_trigger_parity_v1"

CHECKPOINT = ROOT / "checkpoints/attacker_PEMS03.pth"
DATASET = ROOT / "data/PEMS03/PEMS03.npz"

OUTPUT = ROOT / "experiments/paper_a_gm03b09_provenance_reconciliation_v1"

checks = {}
comparisons = {}
review_items = []


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def array_digest(arr):
    arr = np.ascontiguousarray(arr)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def check(name, condition, detail=None):
    checks[name] = bool(condition)
    state = "PASS" if condition else "FAIL"
    print(f"[{state}] {name}")

    if detail is not None:
        print("      ", detail)


def compare(name, actual, reference, atol, rtol=1e-5):
    actual = np.asarray(actual)
    reference = np.asarray(reference)

    shape_match = actual.shape == reference.shape

    if shape_match:
        finite = (
            np.isfinite(actual).all()
            and np.isfinite(reference).all()
        )

        error = float(
            np.max(np.abs(actual - reference))
        ) if actual.size else 0.0

        passed = (
            finite
            and np.allclose(
                actual, reference,
                atol=atol, rtol=rtol
            )
        )
    else:
        finite = False
        error = None
        passed = False

    comparisons[name] = {
        "shape_match": bool(shape_match),
        "actual_shape": list(actual.shape),
        "reference_shape": list(reference.shape),
        "max_abs_error": error,
        "atol": atol,
        "rtol": rtol,
        "passed": bool(passed)
    }

    check(name, passed, f"max_abs_error={error}")
    return passed


def load_array(directory, filename):
    path = directory / filename
    if not path.is_file():
        raise FileNotFoundError(path)

    arr = np.load(path, allow_pickle=False)

    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite array: {path}")

    return arr


def main():

    print("=" * 76)
    print("PAPER A — GM-03B-09")
    print("PROVENANCE RECONCILIATION")
    print("=" * 76)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing overwrite: {OUTPUT}"
        )

    # --------------------------------------------------
    # 1. LOAD ORIGINAL REPORTS
    # --------------------------------------------------

    with open(GM07 / "metadata.json") as f:
        m07 = json.load(f)

    with open(GM08 / "report.json") as f:
        m08 = json.load(f)

    check("gm07_status", m07["status"] == "PASS")
    check("gm08_status", m08["status"] == "PASS")

    check(
        "gm08_all_integrity_checks",
        all(m08["checks"].values())
    )

    # --------------------------------------------------
    # 2. CHECK DATA AND CHECKPOINT PROVENANCE
    # --------------------------------------------------

    checkpoint_hash = sha256_file(CHECKPOINT)
    dataset_hash = sha256_file(DATASET)

    check(
        "checkpoint_hash",
        checkpoint_hash == m07["checkpoint_sha256"]
        == m08["checkpoint_sha256"]
    )

    check(
        "raw_dataset_hash",
        dataset_hash == m07["raw_dataset_sha256"]
    )

    with np.load(DATASET, allow_pickle=False) as data:
        raw = data["data"]

    check(
        "raw_dataset_shape",
        list(raw.shape) == [26208, 358, 1]
    )

    check(
        "raw_dataset_finite",
        bool(np.isfinite(raw).all())
    )

    # --------------------------------------------------
    # 3. CHECK CHECKPOINT SENSOR ORDER
    # --------------------------------------------------

    state = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False
    )

    checkpoint_sensors = np.asarray(
        state["atk_vars"]
    ).reshape(-1)

    saved_sensors = load_array(
        GM07, "atk_vars.npy"
    ).reshape(-1)

    metadata_sensors = np.asarray(
        m07["atk_vars_order"]
    )

    check(
        "metadata_sensor_order",
        np.array_equal(saved_sensors, metadata_sensors)
    )

    check(
        "checkpoint_sensor_order",
        np.array_equal(saved_sensors, checkpoint_sensors)
    )

    check(
        "sensor_uniqueness",
        len(np.unique(saved_sensors)) == 107
    )

    # --------------------------------------------------
    # 4. VERIFY SOURCE CODE PROVENANCE
    # --------------------------------------------------

    source_hashes = {}

    for name, expected in m07["source_hashes"].items():
        path = ROOT / name

        actual = (
            sha256_file(path)
            if path.is_file()
            else None
        )

        source_hashes[name] = actual

        check(
            f"gm07_source_{name.replace('/', '_')}",
            actual == expected
        )

    for name, expected in m08["source_hashes"].items():
        path = ROOT / name

        actual = (
            sha256_file(path)
            if path.is_file()
            else None
        )

        source_hashes[f"gm08:{name}"] = actual

        check(
            f"gm08_source_{name.replace('/', '_')}",
            actual == expected
        )

    # --------------------------------------------------
    # 5. VERIFY GIT COMMIT
    # --------------------------------------------------

    current_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True
    ).strip()

    check(
        "git_commit",
        current_commit == m07["git_commit"]
    )

    # --------------------------------------------------
    # 6. LOAD GM07 AND GM08 NUMERICAL ARTIFACTS
    # --------------------------------------------------

    atk_vars = saved_sensors

    sim_feats = load_array(GM07, "sim_feats.npy")

    trigger07_norm = load_array(
        GM07, "trigger_normalized.npy"
    )

    trigger07_raw = load_array(
        GM07, "trigger_raw_units.npy"
    )

    residual07 = load_array(
        GM07, "residual_normalized.npy"
    )

    probe07 = load_array(
        GM07, "probe_input_normalized.npy"
    )

    trigger08_direct_norm = load_array(
        GM08, "direct_trigger_normalized.npy"
    )

    trigger08_direct_raw = load_array(
        GM08, "direct_trigger_raw.npy"
    )

    trigger08_attacker_norm = load_array(
        GM08, "attacker_trigger_normalized.npy"
    )

    trigger08_attacker_raw = load_array(
        GM08, "attacker_trigger_raw.npy"
    )

    residual08_direct = load_array(
        GM08, "direct_residual_normalized.npy"
    )

    residual08_attacker = load_array(
        GM08, "attacker_residual_normalized.npy"
    )

    probe08 = load_array(
        GM08, "probe_input_normalized.npy"
    )

    # --------------------------------------------------
    # 7. SHAPE AND FINITE VALIDATION
    # --------------------------------------------------

    check(
        "sim_feats_shape",
        sim_feats.shape == (358, 600)
    )

    check(
        "selected_feature_shape",
        sim_feats[atk_vars].shape == (107, 600)
    )

    check(
        "gm07_trigger_shape",
        trigger07_norm.shape == (1, 107, 4)
    )

    check(
        "gm07_raw_trigger_shape",
        trigger07_raw.shape == (107, 1, 4)
    )

    check(
        "gm07_residual_shape",
        residual07.shape == (1, 107, 4)
    )

    check(
        "gm08_probe_shape",
        probe08.shape == (1, 107, 6)
    )

    # --------------------------------------------------
    # 8. GM07 -> GM08 DIRECT PARITY
    # --------------------------------------------------

    compare(
        "gm07_gm08_normalized_trigger",
        trigger07_norm,
        trigger08_direct_norm,
        atol=1e-6
    )

    compare(
        "gm07_gm08_raw_trigger",
        trigger07_raw.transpose(1, 0, 2),
        trigger08_direct_raw,
        atol=1e-4
    )

    compare(
        "gm07_gm08_residual",
        residual07,
        residual08_direct,
        atol=1e-6
    )

    compare(
        "gm07_gm08_probe",
        probe07[None, ...],
        probe08,
        atol=1e-6
    )

    # --------------------------------------------------
    # 9. GM08 DIRECT -> ORIGINAL ATTACKER PARITY
    # --------------------------------------------------

    compare(
        "direct_attacker_normalized_trigger",
        trigger08_direct_norm,
        trigger08_attacker_norm,
        atol=1e-6
    )

    compare(
        "direct_attacker_raw_trigger",
        trigger08_direct_raw,
        trigger08_attacker_raw,
        atol=1e-4
    )

    compare(
        "direct_attacker_residual",
        residual08_direct,
        residual08_attacker,
        atol=1e-6
    )

    # --------------------------------------------------
    # 10. TRIGGER BOUND
    # --------------------------------------------------

    epsilon = float(m07["epsilon"])
    residual_bound = float(m07["residual_bound"])

    check(
        "residual_epsilon_bound",
        residual_bound <= epsilon + 1e-6
    )

    # --------------------------------------------------
    # 11. FEATURE HASH RECONCILIATION
    # --------------------------------------------------

    feature_hash07 = m07["sim_feats_sha256"]
    feature_hash08 = m08["fft_feature_sha256"]

    feature_file_hash = sha256_file(
        GM07 / "sim_feats.npy"
    )

    feature_content_hash = array_digest(sim_feats)

    feature_hash_audit = {
        "gm07_declared_hash": feature_hash07,
        "gm08_declared_hash": feature_hash08,
        "gm07_npy_file_hash": feature_file_hash,
        "gm07_contiguous_array_hash": feature_content_hash,
        "gm07_array_dtype": str(sim_feats.dtype),
        "gm07_array_shape": list(sim_feats.shape),
        "declared_hashes_equal": (
            feature_hash07 == feature_hash08
        )
    }

    if feature_hash07 != feature_hash08:
        review_items.append(
            "GM07 sim_feats_sha256 differs from GM08 "
            "fft_feature_sha256. Inspect hash function, "
            "array dtype and canonicalization before "
            "declaring cross-stage feature provenance closed."
        )

    # --------------------------------------------------
    # 12. MODEL AND TRAINING INTEGRITY
    # --------------------------------------------------

    check(
        "gm07_model_digest",
        m07["model_digest_before"]
        == m07["model_digest_after"]
    )

    check(
        "gm08_model_digest",
        m08["model_digest_before"]
        == m08["model_digest_after"]
    )

    check(
        "gm07_no_training",
        m07["training_performed"] is False
    )

    check(
        "gm07_no_optimizer_step",
        m07["optimizer_step_performed"] is False
    )

    check(
        "gm08_no_optimizer_step",
        m08["optimizer_step_executed"] is False
    )

    check(
        "gm08_no_victim_training",
        m08["victim_training"] is False
    )

    check(
        "gm08_no_delta_optimization",
        m08["delta_optimization"] is False
    )

    check(
        "checkpoint_unchanged",
        m08["checkpoint_modified"] is False
    )

    check(
        "source_data_unchanged",
        m08["source_data_modified"] is False
    )

    # --------------------------------------------------
    # 13. FINAL REPORT
    # --------------------------------------------------

    failed = [
        name for name, passed in checks.items()
        if not passed
    ]

    status = (
        "FAIL" if failed
        else "PASS_WITH_REVIEW" if review_items
        else "PASS"
    )

    report = {
        "experiment": "GM03B09",
        "status": status,
        "dataset": "PEMS03",
        "gm07_status": m07["status"],
        "gm08_status": m08["status"],
        "git_commit": current_commit,
        "checkpoint_sha256": checkpoint_hash,
        "raw_dataset_sha256": dataset_hash,
        "sensor_count": int(len(atk_vars)),
        "feature_shape": list(sim_feats.shape),
        "feature_hash_audit": feature_hash_audit,
        "comparisons": comparisons,
        "checks": checks,
        "failed_checks": failed,
        "review_items": review_items,
        "optimizer_executed": False,
        "victim_training": False,
        "delta_optimization": False,
        "checkpoint_modified": False,
        "source_data_modified": False,
        "scope": (
            "Read-only provenance and numerical parity "
            "reconciliation between GM03B07 and GM03B08."
        )
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)

    with open(OUTPUT / "report.json", "w") as f:
        json.dump(report, f, indent=2)

    with open(OUTPUT / "run_status.txt", "w") as f:
        f.write(status + "\n")

    print("\n" + "=" * 76)
    print("GM-03B-09 FINAL REPORT")
    print("=" * 76)

    print(json.dumps(report, indent=2))

    print("\nOUTPUT:", OUTPUT)
    print("STATUS:", status)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
