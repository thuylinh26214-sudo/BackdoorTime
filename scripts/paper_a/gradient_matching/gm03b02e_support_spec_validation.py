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


# ============================================================
# GM-03B-02E — FORMAL SUPPORT SPECIFICATION
# Read-only validation. No budget selection or optimization.
# ============================================================

SEED = 2026

EXPECTED_TRAIN_TIMESTAMPS = 15724
EXPECTED_SENSORS = 358
EXPECTED_INPUT_LENGTH = 12
EXPECTED_FUTURE_LENGTH = 12
EXPECTED_WINDOWS = 15701

OUTPUT = Path(
    "experiments/paper_a_gm03b02e_support_spec_v1"
)

DEVICE = torch.device("cpu")


def tensor_digest(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def json_write(path, value):
    with open(path, "w") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def main():

    print("=" * 76)
    print("PAPER A — GM-03B-02E")
    print("FORMAL SUPPORT SPECIFICATION AND MASK VALIDATION")
    print("=" * 76)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUTPUT}"
        )

    # --------------------------------------------------------
    # 1. DATASET
    # --------------------------------------------------------

    config = parser_args()

    if config.Dataset.dataset_name != "PEMS03":
        raise RuntimeError("Expected PEMS03.")

    mean, std, train_raw, test_raw = load_raw_data(
        config.Dataset
    )

    mean = float(np.asarray(mean).item())
    std = float(np.asarray(std).item())

    if not np.isfinite(mean) or not np.isfinite(std):
        raise RuntimeError("Invalid normalization statistics.")

    if std <= 0:
        raise RuntimeError("Training std must be positive.")

    if train_raw.ndim != 3:
        raise RuntimeError(
            f"Unexpected training shape: {train_raw.shape}"
        )

    train_timestamps, sensors, channels = train_raw.shape

    if channels != 1:
        raise RuntimeError(
            "This specification assumes one feature channel."
        )

    H = EXPECTED_INPUT_LENGTH
    F = EXPECTED_FUTURE_LENGTH

    M = train_timestamps - H - F + 1

    if train_timestamps != EXPECTED_TRAIN_TIMESTAMPS:
        raise RuntimeError("Training timestamp count mismatch.")

    if sensors != EXPECTED_SENSORS:
        raise RuntimeError("Sensor count mismatch.")

    if M != EXPECTED_WINDOWS:
        raise RuntimeError("Training window count mismatch.")

    train_raw_hash = hashlib.sha256(
        np.ascontiguousarray(train_raw).tobytes()
    ).hexdigest()

    print("\nDATASET")
    print("Training timestamps:", train_timestamps)
    print("Sensors:", sensors)
    print("Input length:", H)
    print("Future length:", F)
    print("Training windows:", M)
    print("Mean:", mean)
    print("Std:", std)
    print("Device:", DEVICE)

    # --------------------------------------------------------
    # 2. ACTUAL TIMEDATASET
    # --------------------------------------------------------

    train_set = TimeDataset(
        raw_data=train_raw,
        mean=mean,
        std=std,
        device=DEVICE,
        num_for_hist=H,
        num_for_futr=F,
    )

    if len(train_set) != M:
        raise RuntimeError("TimeDataset length mismatch.")

    data_before = tensor_digest(train_set.data)
    poisoned_before = tensor_digest(train_set.poisoned_data)

    if data_before != poisoned_before:
        raise RuntimeError(
            "Initial poisoned_data differs from clean data."
        )

    print("\nTIMEDATASET")
    print("Dataset length:", len(train_set))
    print("Internal data shape:", list(train_set.data.shape))
    print("Initial poisoned copy:", "IDENTICAL")

    # --------------------------------------------------------
    # 3. WINDOW INDEXING
    # --------------------------------------------------------

    check_indices = sorted(set([
        0,
        M // 2,
        4708,
        M - 1,
    ]))

    sample_checks = []

    for j in check_indices:

        x_norm, training_target, clean_target, returned_idx = (
            train_set[j]
        )

        if int(returned_idx) != j:
            raise RuntimeError("Window index mismatch.")

        expected_input = (
            train_set.data[:, 0:1, j:j + H] - mean
        ) / std

        expected_target = train_set.data[
            :, 0,
            j + H:j + H + F
        ]

        torch.testing.assert_close(
            x_norm,
            expected_input,
            rtol=0,
            atol=0,
        )

        torch.testing.assert_close(
            training_target,
            expected_target,
            rtol=0,
            atol=0,
        )

        torch.testing.assert_close(
            clean_target,
            expected_target,
            rtol=0,
            atol=0,
        )

        sample_checks.append({
            "window_index": j,
            "input_start": j,
            "input_end_exclusive": j + H,
            "target_start": j + H,
            "target_end_exclusive": j + H + F,
            "input_shape": list(x_norm.shape),
            "target_shape": list(clean_target.shape),
            "input_normalization_correct": True,
            "training_target_clean": True,
            "clean_target_unchanged": True,
        })

    print("\nWINDOW INDEX VALIDATION")
    print("Checked windows:", check_indices)
    print("Input indexing: PASS")
    print("Target indexing: PASS")
    print("Normalization: PASS")
    print("Clean labels: PASS")

    # --------------------------------------------------------
    # 4. OVERLAPPING WINDOW VALIDATION
    # --------------------------------------------------------

    overlap_indices = [0, 100, 4708, M - 2]

    overlap_checks = []

    for j in overlap_indices:

        x_a = train_set[j][0]
        x_b = train_set[j + 1][0]

        torch.testing.assert_close(
            x_a[:, :, 1:],
            x_b[:, :, :-1],
            rtol=0,
            atol=0,
        )

        overlap_checks.append({
            "window_a": j,
            "window_b": j + 1,
            "overlap_timestamps": H - 1,
            "identical_clean_overlap": True,
        })

    print("\nOVERLAP VALIDATION")
    print("Adjacent windows checked:", len(overlap_checks))
    print("Shared input timestamps:", H - 1)
    print("Overlap consistency: PASS")

    # --------------------------------------------------------
    # 5. FORMAL SUPPORT DEFINITIONS
    # --------------------------------------------------------

    # Research fractions remain symbolic.
    # No values are selected here.

    support_spec = {
        "experiment": "GM03B02E",
        "status": "PASS",

        "dataset": "PEMS03",

        "dimensions": {
            "training_timestamps": train_timestamps,
            "sensors": sensors,
            "input_length": H,
            "future_length": F,
            "training_windows": M,
            "channels": channels,
        },

        "seed_variable_support": {
            "symbol": "S",
            "definition": "S subset of {0,...,N-1}",
            "fraction_symbol": "alpha_S",
            "cardinality_constraint":
                "|S| <= floor(alpha_S * N)",
            "selected": False,
            "selected_fraction": None,
        },

        "temporal_window_support": {
            "symbol": "W_ATK",
            "definition": "W_ATK subset of {0,...,M-1}",
            "fraction_symbol": "alpha_T",
            "cardinality_constraint":
                "|W_ATK| <= floor(alpha_T * M)",
            "selected": False,
            "selected_fraction": None,
            "denominator": M,
        },

        "delta_parameterization": {
            "space": "raw_data_space",
            "shape": [M, sensors, channels, H],
            "index_order": [
                "training_window",
                "sensor",
                "channel",
                "input_time",
            ],
            "support_constraint":
                "delta[j,i,0,h] = 0 if j not in W_ATK "
                "or i not in S",
            "independent_per_window": True,
        },

        "normalization": {
            "mean_raw": mean,
            "std_raw": std,
            "raw_to_normalized":
                "delta_norm = delta_raw / train_std",
            "normalized_to_raw":
                "delta_raw = delta_norm * train_std",
        },

        "budget": {
            "space": "raw_data_space",
            "constraint":
                "||delta_raw||_inf <= Delta_delta_raw",
            "normalized_constraint":
                "||delta_norm||_inf <= "
                "Delta_delta_raw / train_std",
            "budget_selected": False,
            "delta_budget_raw": None,
            "delta_budget_normalized": None,
        },

        "label_policy": {
            "future_targets": "clean",
            "training_labels_modified": False,
            "validation_labels_modified": False,
            "test_labels_modified": False,
        },

        "overlap_policy": {
            "adjacent_input_overlap": H - 1,
            "delta_parameterization":
                "independent per training window",
            "shared_poisoned_data_mutation": False,
        },
    }

    # --------------------------------------------------------
    # 6. MASK BROADCASTING TEST
    # --------------------------------------------------------

    # These are synthetic software-test fixtures only.
    # They do NOT represent research-selected fractions.

    fixture_window_ids = [0, M // 2, M - 1]

    fixture_window_mask = np.array(
        [True, False, True],
        dtype=bool,
    )

    fixture_sensor_mask = np.zeros(
        sensors,
        dtype=bool,
    )

    fixture_sensor_mask[[0, sensors - 1]] = True

    support_mask = (
        fixture_window_mask[:, None, None, None]
        &
        fixture_sensor_mask[None, :, None, None]
    )

    fixture_shape = (
        len(fixture_window_ids),
        sensors,
        channels,
        H,
    )

    support_mask = np.broadcast_to(
        support_mask,
        fixture_shape,
    )

    # Unit sentinel is used only to test mask broadcasting.
    # It is NOT a perturbation budget or epsilon.
    fixture_delta = np.zeros(
        fixture_shape,
        dtype=np.float32,
    )

    fixture_delta[support_mask] = 1.0

    outside_support_zero = bool(
        np.all(fixture_delta[~support_mask] == 0)
    )

    inside_support_count = int(
        np.count_nonzero(fixture_delta[support_mask])
    )

    expected_support_count = (
        2 * 2 * channels * H
    )

    if not outside_support_zero:
        raise RuntimeError("Nonzero delta outside support.")

    if inside_support_count != expected_support_count:
        raise RuntimeError("Support broadcasting mismatch.")

    mask_validation = {
        "fixture_only": True,
        "fixture_window_ids": fixture_window_ids,
        "fixture_selected_windows": 2,
        "fixture_selected_sensors": 2,
        "fixture_shape": list(fixture_shape),
        "support_shape": list(support_mask.shape),
        "expected_nonzero_count": expected_support_count,
        "actual_nonzero_count": inside_support_count,
        "outside_support_zero": outside_support_zero,
        "mask_broadcasting_correct": True,
        "unit_sentinel_is_budget": False,
    }

    print("\nSUPPORT MASK VALIDATION")
    print("Fixture shape:", fixture_shape)
    print("Selected fixture windows: 2")
    print("Selected fixture sensors: 2")
    print("Expected supported elements:", expected_support_count)
    print("Actual supported elements:", inside_support_count)
    print("Outside support zero: PASS")

    # --------------------------------------------------------
    # 7. WINDOW INDEX MANIFEST
    # --------------------------------------------------------

    # Manifest uses training-relative indices.
    # No actual poisoning or selection is performed.

    # --------------------------------------------------------
    # 8. INTEGRITY
    # --------------------------------------------------------

    data_after = tensor_digest(train_set.data)
    poisoned_after = tensor_digest(train_set.poisoned_data)

    if data_before != data_after:
        raise RuntimeError("Clean dataset changed.")

    if poisoned_before != poisoned_after:
        raise RuntimeError("Poisoned copy changed.")

    if data_before != poisoned_before:
        raise RuntimeError("Initial data integrity failure.")

    # --------------------------------------------------------
    # 9. OUTPUT ARTIFACTS
    # --------------------------------------------------------

    OUTPUT.mkdir(parents=True, exist_ok=False)

    json_write(
        OUTPUT / "support_spec.json",
        support_spec,
    )

    json_write(
        OUTPUT / "support_validation.json",
        {
            "experiment": "GM03B02E",
            "status": "PASS",
            "window_checks": sample_checks,
            "overlap_checks": overlap_checks,
            "mask_validation": mask_validation,
            "dataset_integrity": {
                "raw_training_sha256": train_raw_hash,
                "dataset_digest_before": data_before,
                "dataset_digest_after": data_after,
                "poisoned_digest_before": poisoned_before,
                "poisoned_digest_after": poisoned_after,
                "dataset_unchanged": True,
                "poisoned_data_unchanged": True,
            },
        },
    )

    with open(
        OUTPUT / "window_index_manifest.csv",
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "window_index",
                "input_start_inclusive",
                "input_end_exclusive",
                "target_start_inclusive",
                "target_end_exclusive",
                "previous_input_overlap",
                "next_input_overlap",
                "split",
                "selected_for_poisoning",
            ],
        )

        writer.writeheader()

        for j in range(M):
            writer.writerow({
                "window_index": j,
                "input_start_inclusive": j,
                "input_end_exclusive": j + H,
                "target_start_inclusive": j + H,
                "target_end_exclusive": j + H + F,
                "previous_input_overlap": (
                    H - 1 if j > 0 else 0
                ),
                "next_input_overlap": (
                    H - 1 if j < M - 1 else 0
                ),
                "split": "train",
                "selected_for_poisoning": "",
            })

    report = {
        "experiment": "GM03B02E",
        "status": "PASS",
        "dataset": "PEMS03",
        "training_windows": M,
        "input_length": H,
        "future_length": F,
        "sensors": sensors,
        "normalization_std": std,

        "checks": {
            "dataset_dimensions": True,
            "window_count": True,
            "window_indexing": True,
            "input_normalization": True,
            "clean_target_invariance": True,
            "overlap_consistency": True,
            "support_mask_broadcasting": True,
            "outside_support_zero": True,
            "dataset_unchanged": True,
            "poisoned_data_unchanged": True,
        },

        "research_decisions": {
            "alpha_S_selected": False,
            "alpha_T_selected": False,
            "delta_budget_selected": False,
            "delta_budget_raw": None,
            "delta_budget_normalized": None,
        },

        "optimizer_created": False,
        "optimizer_executed": False,
        "victim_training": False,
        "checkpoint_modified": False,
        "source_data_modified": False,

        "next_required_stage":
            "GM03B03_WINDOW_LEVEL_DELTA_IMPLEMENTATION",
    }

    json_write(OUTPUT / "report.json", report)

    with open(OUTPUT / "run_status.txt", "w") as f:
        f.write("PASS\n")

    print("\n" + "=" * 76)
    print("GM-03B-02E REPORT")
    print(json.dumps(report, indent=2))
    print("OUTPUT:", OUTPUT.resolve())
    print("GM-03B-02E: PASS")
    print("=" * 76)


if __name__ == "__main__":
    main()
