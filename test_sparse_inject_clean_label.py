
import torch
import torch.nn as nn
from types import SimpleNamespace

from attack import Attacker


class DummyDataset:
    """Dataset tối giản để kiểm tra riêng sparse_inject()."""

    def __init__(self):
        # Shape: (variables, channels, time)
        self.data = torch.arange(
            3 * 1 * 40, dtype=torch.float32
        ).reshape(3, 1, 40)

        self.poisoned_data = None

    def init_poison_data(self):
        self.poisoned_data = self.data.clone()

    def normalize(self, x):
        return x

    def denormalize(self, x):
        return x


class DummyTriggerGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_dim = 4
        self.output_dim = 3

    def forward(self, x):
        # Trigger có shape: (number of variables, output_dim)
        triggers = torch.ones(
            x.shape[0], self.output_dim,
            device=x.device
        ) * 999.0

        perturbations = torch.zeros_like(triggers)

        return triggers, perturbations


def main():
    dataset = DummyDataset()

    # Lưu bản sao dữ liệu sạch trước khi inject.
    clean_before = dataset.data.clone()

    # Tạo Attacker tối giản, không cần khởi tạo TgrGCN.
    attacker = Attacker.__new__(Attacker)

    attacker.dataset = dataset
    attacker.atk_vars = torch.tensor([0, 2])
    attacker.atk_ts = torch.tensor([10])

    attacker.trigger_generator = DummyTriggerGenerator()

    # Shape: (number of attacked variables, 1, pattern length)
    attacker.target_pattern = torch.ones(2, 1, 2) * 500.0

    # Chạy inject.
    attacker.sparse_inject()

    # Kiểm tra 1: dữ liệu sạch không bị thay đổi.
    assert torch.equal(dataset.data, clean_before), (
        "FAIL: dataset.data đã bị thay đổi!"
    )

    # Kiểm tra 2: poisoned_data đã được tạo.
    assert dataset.poisoned_data is not None

    # Kiểm tra 3: trigger đã được ghi vào poisoned_data.
    trigger_region = dataset.poisoned_data[
        attacker.atk_vars, 0, 10:13
    ]

    assert torch.all(trigger_region == 999.0), (
        "FAIL: trigger không được ghi đúng vị trí!"
    )

    # Kiểm tra 4: target pattern đã được ghi.
    pattern_region = dataset.poisoned_data[
        attacker.atk_vars, 0, 13:15
    ]

    expected_pattern = (
        attacker.target_pattern[:, 0, :]
        + clean_before[attacker.atk_vars, 0, 9:10]
    )

    assert torch.equal(pattern_region, expected_pattern), (
        f"FAIL: target pattern sai!\n"
        f"Expected:\n{expected_pattern}\n"
        f"Actual:\n{pattern_region}"
    )

    print("PASS: dataset.data remains unchanged.")
    print("PASS: poisoned_data contains the trigger.")
    print("PASS: poisoned_data contains the target pattern.")

    print("\nClean data:")
    print(dataset.data[0, 0, 8:16])

    print("\nPoisoned data:")
    print(dataset.poisoned_data[0, 0, 8:16])


if __name__ == "__main__":
    main()
