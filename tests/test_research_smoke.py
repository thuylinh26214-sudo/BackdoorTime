"""Read the clean research inputs and run one prediction using the reference checkpoint."""

import numpy as np
import torch
from torch.utils.data import DataLoader
from types import SimpleNamespace
import yaml

from dataset import TimeDataset
from forecast_models import FEDformer
from paper_a.core.clean_baseline import MODEL_CONFIG, PROTOCOL, prepare_batch
from paper_a.evaluation.verify_clean_run import REFERENCE


def test_research_smoke():
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    config = yaml.safe_load(MODEL_CONFIG.read_text(encoding="utf-8"))
    dataset_config = config["Dataset"]
    default_dataset = protocol["dataset"]

    for name in ("PEMS03", "PEMS04", "PEMS08"):
        spec = dataset_config[name]
        with np.load(spec["data_filename"], allow_pickle=False) as archive:
            data = archive["data"]
        assert data.ndim == 3 and data.shape[1] == spec["num_of_vertices"], name
        if name == default_dataset:
            raw = data

    checkpoint_path = REFERENCE / "best_model.pth"
    # Legacy checkpoint metadata contains NumPy scalars. Keep the allowlist local.
    safe_types = [np.core.multiarray.scalar, np.dtype, type(np.dtype(np.float32)), type(np.dtype(np.float64))]
    with torch.serialization.safe_globals(safe_types):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] > 0
    assert checkpoint["seed"] == protocol["seed"]

    spec = dataset_config[default_dataset]
    nodes = spec["num_of_vertices"]
    model_config = dict(config["Model"][protocol["model"]], enc_in=nodes, dec_in=nodes, c_out=nodes)
    state = np.random.get_state()
    try:
        np.random.seed(checkpoint["seed"])
        with torch.random.fork_rng(devices=[]):
            model = FEDformer(SimpleNamespace(**model_config)).eval()
    finally:
        np.random.set_state(state)
    model.load_state_dict(checkpoint["model_state_dict"])

    device = torch.device("cpu")
    window = (spec["len_input"], spec["num_for_predict"])
    start = int(protocol["validation_end_fraction"] * len(raw))
    validation_window = raw[start:start + sum(window)]
    dataset = TimeDataset(validation_window, checkpoint["train_mean"], checkpoint["train_std"], device, *window)
    x, y, x_mark, x_dec = prepare_batch(next(iter(DataLoader(dataset, batch_size=1))), device)
    with torch.no_grad():
        prediction = model(x, x_mark, x_dec, None)
    assert prediction.shape == y.shape
    assert torch.isfinite(prediction).all()


if __name__ == "__main__":
    test_research_smoke()
    print("PASS: imports, model configuration, PEMS inputs, historical checkpoint and one-window prediction")
