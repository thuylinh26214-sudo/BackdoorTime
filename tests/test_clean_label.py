
import torch
from dataset import TimeDataset


def test_clean_label():
    torch.manual_seed(2026)

    # 30 time steps, 3 variables, 1 channel
    raw_data = torch.arange(
        30 * 3,
        dtype=torch.float32
    ).reshape(30, 3, 1).numpy()

    dataset = TimeDataset(
        raw_data=raw_data,
        mean=0.0,
        std=1.0,
        device=torch.device("cpu"),
        num_for_hist=6,
        num_for_futr=4
    )

    idx = 5

    # Get original sample
    input_before, label_before, clean_before, _ = dataset[idx]

    print("Input before:", input_before[0, 0])
    print("Label before:", label_before[0])

    # Poison input and future in poisoned_data
    with torch.no_grad():
        dataset.poisoned_data[:, :, 5:11] += 1000.0
        dataset.poisoned_data[:, :, 11:15] += 2000.0

    # Get sample again
    input_after, label_after, clean_after, _ = dataset[idx]

    print("Input after:", input_after[0, 0])
    print("Label after:", label_after[0])

    # Test 1: Input must change
    assert not torch.equal(
        input_before, input_after
    ), "Input did not change after poisoning!"

    # Test 2: Training label must remain unchanged
    assert torch.equal(
        label_before, label_after
    ), "Training labels changed after poisoning!"

    # Test 3: Training label must equal clean label
    assert torch.equal(
        label_after, clean_after
    ), "Training labels are not clean!"

    print("\nPASS: Input can be poisoned.")
    print("PASS: Training labels remain clean.")
    print("PASS: Training labels equal clean labels.")


if __name__ == "__main__":
    test_clean_label()
