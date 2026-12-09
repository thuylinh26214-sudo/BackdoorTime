import json
from pathlib import Path

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[3]

OUTPUT = ROOT / (
    "experiments/"
    "paper_a_gm03b03_window_delta_parameterization_v1"
)

SEED = 2026

# Test-only normalization reference from verified PEMS03.
TRAIN_STD = 144.40621769174342


class WindowLevelDelta(nn.Module):
    """
    Sparse, independent raw-space delta for selected
    training windows and selected seed variables.

    Parameter:
        delta_raw: [K_T, K_S, 1, H]

    Input:
        x_norm:    [B, H, N]
        window_ids:[B]

    Output:
        x_poison_norm: [B, H, N]

    No window selection or seed selection is performed here.
    The caller must supply both index sets explicitly.
    """

    def __init__(
        self,
        num_windows,
        num_variables,
        input_length,
        selected_window_indices,
        seed_variable_indices,
        train_std,
    ):
        super().__init__()

        if train_std <= 0:
            raise ValueError("train_std must be positive.")

        if num_windows <= 0:
            raise ValueError("num_windows must be positive.")

        if num_variables <= 0 or input_length <= 0:
            raise ValueError("Invalid input dimensions.")

        windows = torch.as_tensor(
            selected_window_indices,
            dtype=torch.long,
        )

        sensors = torch.as_tensor(
            seed_variable_indices,
            dtype=torch.long,
        )

        if windows.ndim != 1 or windows.numel() == 0:
            raise ValueError("Selected windows must be nonempty.")

        if sensors.ndim != 1 or sensors.numel() == 0:
            raise ValueError("Seed variables must be nonempty.")

        if windows.unique().numel() != windows.numel():
            raise ValueError("Duplicate window indices.")

        if sensors.unique().numel() != sensors.numel():
            raise ValueError("Duplicate seed indices.")

        if windows.min() < 0 or windows.max() >= num_windows:
            raise ValueError("Window index out of range.")

        if sensors.min() < 0 or sensors.max() >= num_variables:
            raise ValueError("Sensor index out of range.")

        self.num_windows = int(num_windows)
        self.num_variables = int(num_variables)
        self.input_length = int(input_length)

        self.train_std = float(train_std)

        self.register_buffer(
            "window_indices",
            windows,
        )

        self.register_buffer(
            "seed_indices",
            sensors,
        )

        # Map global training window ID to sparse parameter row.
        mapping = torch.full(
            (num_windows,),
            -1,
            dtype=torch.long,
        )

        mapping[windows] = torch.arange(
            windows.numel(),
            dtype=torch.long,
        )

        self.register_buffer(
            "window_to_parameter_row",
            mapping,
        )

        # Only supported coordinates are trainable.
        self.delta_raw = nn.Parameter(
            torch.zeros(
                windows.numel(),
                sensors.numel(),
                1,
                input_length,
                dtype=torch.float32,
            )
        )

    def forward(self, x_norm, window_ids):

        if x_norm.ndim != 3:
            raise ValueError(
                "Expected x_norm shape [B,H,N]."
            )

        batch_size, horizon, variables = x_norm.shape

        if horizon != self.input_length:
            raise ValueError("Input horizon mismatch.")

        if variables != self.num_variables:
            raise ValueError("Variable count mismatch.")

        if x_norm.device != self.delta_raw.device:
            raise ValueError("Input and delta devices differ.")

        window_ids = torch.as_tensor(
            window_ids,
            dtype=torch.long,
            device=x_norm.device,
        )

        if window_ids.ndim != 1 or window_ids.numel() != batch_size:
            raise ValueError("window_ids must have shape [B].")

        if torch.any(window_ids < 0) or torch.any(
            window_ids >= self.num_windows
        ):
            raise ValueError("Window ID out of range.")

        rows = self.window_to_parameter_row[window_ids]

        # Clone preserves the original input.
        output = x_norm.clone()

        selected_batch = torch.nonzero(
            rows >= 0,
            as_tuple=False,
        ).flatten()

        if selected_batch.numel() == 0:
            return output

        parameter_rows = rows[selected_batch]

        # [B_selected, K_S, H]
        delta_normalized = (
            self.delta_raw[parameter_rows, :, 0, :]
            / self.train_std
        )

        batch_index = selected_batch

        time_index = torch.arange(
            self.input_length,
            device=x_norm.device,
        )

        sensor_index = self.seed_indices

        # Scatter only to selected windows and seed variables.
        output[
            batch_index[:, None, None],
            time_index[None, None, :],
            sensor_index[None, :, None],
        ] = (
            x_norm[
                batch_index[:, None, None],
                time_index[None, None, :],
                sensor_index[None, :, None],
            ]
            + delta_normalized
        )

        return output


def main():

    print("=" * 72)
    print("PAPER A — GM-03B-03")
    print("SPARSE WINDOW-LEVEL DELTA VALIDATION")
    print("=" * 72)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUTPUT}"
        )

    torch.manual_seed(SEED)

    # --------------------------------------------------
    # 1. SYNTHETIC SOFTWARE TEST FIXTURE
    # --------------------------------------------------

    M = 5
    N = 8
    H = 4
    F = 3
    B = 4

    fixture_windows = [1, 3]
    fixture_sensors = [2, 5]

    module = WindowLevelDelta(
        num_windows=M,
        num_variables=N,
        input_length=H,
        selected_window_indices=fixture_windows,
        seed_variable_indices=fixture_sensors,
        train_std=TRAIN_STD,
    )

    assert module.delta_raw.shape == (
        2, 2, 1, H
    )

    assert torch.count_nonzero(
        module.delta_raw
    ).item() == 0

    # --------------------------------------------------
    # 2. INPUT AND CLEAN TARGET
    # --------------------------------------------------

    x_norm = torch.randn(B, H, N)

    window_ids = torch.tensor(
        [0, 1, 2, 3],
        dtype=torch.long,
    )

    clean_target = torch.randn(B, F, N)

    x_before = x_norm.clone()
    target_before = clean_target.clone()

    # --------------------------------------------------
    # 3. FORWARD AND SUPPORT VALIDATION
    # --------------------------------------------------

    # Test-only sentinel. Not epsilon or a budget.
    with torch.no_grad():
        module.delta_raw.fill_(2.0)

    output = module(
        x_norm,
        window_ids,
    )

    assert output.shape == x_norm.shape

    torch.testing.assert_close(
        x_norm,
        x_before,
        rtol=0,
        atol=0,
    )

    torch.testing.assert_close(
        clean_target,
        target_before,
        rtol=0,
        atol=0,
    )

    delta_observed = output - x_norm

    support = torch.zeros_like(
        delta_observed,
        dtype=torch.bool,
    )

    for b, window_id in enumerate(window_ids.tolist()):
        if window_id in fixture_windows:
            support[
                b,
                :,
                fixture_sensors,
            ] = True

    assert torch.count_nonzero(
        delta_observed[~support]
    ).item() == 0

    expected = 2.0 / TRAIN_STD

    torch.testing.assert_close(
        delta_observed[support],
        torch.full_like(
            delta_observed[support],
            expected,
        ),
    )

    # --------------------------------------------------
    # 4. GRADIENT VALIDATION
    # --------------------------------------------------

    objective = output.square().mean()

    delta_gradient = torch.autograd.grad(
        objective,
        module.delta_raw,
        allow_unused=False,
    )[0]

    assert torch.isfinite(delta_gradient).all()

    assert torch.linalg.vector_norm(
        delta_gradient
    ).item() > 0

    # --------------------------------------------------
    # 5. REPORT
    # --------------------------------------------------

    report = {
        "experiment": "GM03B03",
        "status": "PASS",

        "parameterization": "sparse_window_level_raw_delta",

        "fixture_only": True,

        "fixture": {
            "num_windows": M,
            "num_variables": N,
            "input_length": H,
            "future_length": F,
            "batch_size": B,
            "selected_windows": fixture_windows,
            "selected_sensors": fixture_sensors,
        },

        "delta_raw_shape": list(
            module.delta_raw.shape
        ),

        "normalization": {
            "training_std": TRAIN_STD,
            "chain_rule":
                "delta_norm = delta_raw / training_std",
        },

        "checks": {
            "zero_initialization": True,
            "sparse_parameterization": True,
            "selected_window_scatter": True,
            "selected_sensor_scatter": True,
            "outside_support_zero": True,
            "raw_to_normalized_conversion": True,
            "input_unchanged": True,
            "clean_target_unchanged": True,
            "gradient_finite": True,
            "gradient_nonzero": True,
        },

        "research_decisions": {
            "alpha_S_selected": False,
            "alpha_T_selected": False,
            "seed_set_selected": False,
            "poison_window_set_selected": False,
            "temporal_denominator_resolved": False,
            "delta_budget_selected": False,
            "delta_budget_raw": None,
            "delta_budget_normalized": None,
        },

        "optimizer_created": False,
        "optimizer_executed": False,
        "victim_training": False,
        "checkpoint_modified": False,

        "scope": (
            "Synthetic parameterization validation only. "
            "No real research support selection, "
            "perturbation optimization or victim training."
        ),
    }

    OUTPUT.mkdir(parents=True)

    with open(OUTPUT / "report.json", "w") as f:
        json.dump(report, f, indent=2)

    with open(OUTPUT / "run_status.txt", "w") as f:
        f.write("PASS\n")

    print("\nGM-03B-03 REPORT")
    print(json.dumps(report, indent=2))
    print("\nOUTPUT:", OUTPUT)
    print("GM-03B-03: PASS")


if __name__ == "__main__":
    main()
