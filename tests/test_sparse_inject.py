import torch
import torch.nn as nn

from attack import Attacker
from dataset import TimeDataset


class DummyTriggerGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_dim = 4
        self.output_dim = 3

    def forward(self, x):
        triggers = torch.full(
            (x.shape[0], self.output_dim),
            999.0,
            device=x.device
        )
        return triggers, torch.zeros_like(triggers)


def test_sparse_inject_with_real_time_dataset():

    raw_data = torch.arange(
        40 * 3,
        dtype=torch.float32
    ).reshape(40, 3, 1).numpy()

    dataset = TimeDataset(
        raw_data=raw_data,
        mean=0.0,
        std=1.0,
        device=torch.device("cpu"),
        num_for_hist=6,
        num_for_futr=4
    )

    clean_before = dataset.data.clone()

    attacker = Attacker.__new__(Attacker)

    attacker.dataset = dataset
    attacker.atk_vars = torch.tensor([0, 2])
    attacker.atk_ts = torch.tensor([10])

    attacker.trigger_generator = DummyTriggerGenerator()

    attacker.target_pattern = (
        torch.ones(2, 1, 2) * 500.0
    )

    attacker.sparse_inject()

    # 1. Clean data must remain unchanged.
    assert torch.equal(dataset.data, clean_before)

    # 2. Trigger must be injected.
    assert torch.all(
        dataset.poisoned_data[
            attacker.atk_vars, 0, 10:13
        ] == 999.0
    )

    # 3. Target pattern must be injected.
    expected_pattern = (
        attacker.target_pattern[:, 0, :]
        + clean_before[
            attacker.atk_vars, 0, 9:10
        ]
    )

    assert torch.equal(
        dataset.poisoned_data[
            attacker.atk_vars, 0, 13:15
        ],
        expected_pattern
    )

    # 4. Retrieve a window containing the injected trigger.
    x, y, clean_y, idx = dataset[7]

    # Input window: timestamps 7-12.
    assert torch.all(x[0, 0, 3:6] == 999.0)
    assert torch.all(x[2, 0, 3:6] == 999.0)

    # 5. Training target must remain clean.
    assert torch.equal(y, clean_y)

    # 6. Clean target must match original clean data.
    expected_clean_target = clean_before[:, 0, 13:17]

    assert torch.equal(y, expected_clean_target)

    # 7. Poisoned future data must differ from clean data.
    assert not torch.equal(
        dataset.poisoned_data[:, 0, 13:17],
        clean_before[:, 0, 13:17]
    )

    print("PASS: TimeDataset preserves clean data.")
    print("PASS: Attacker injects trigger correctly.")
    print("PASS: Target pattern is injected correctly.")
    print("PASS: TimeDataset returns poisoned input.")
    print("PASS: Training target remains clean.")
    print("PASS: Clean target remains unchanged.")


if __name__ == "__main__":
    test_sparse_inject_with_real_time_dataset()
