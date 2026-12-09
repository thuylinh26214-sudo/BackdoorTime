"""Train a reproducible clean FEDformer baseline on a chronological PEMS split."""

import argparse
import csv
from itertools import islice
import math
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from dataset import TimeDataset
from forecast_models import FEDformer
from paper_a.core.provenance import ROOT, capture_environment, fingerprint, write_manifest

PROTOCOL = ROOT / "paper_a/configs/pems_fedformer.yaml"
MODEL_CONFIG = ROOT / "configs/default_config.yaml"
HISTORY_COLUMNS = ("epoch", "train_loss", "val_mae", "val_rmse")


def options(argv):
    settings = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("PEMS03", "PEMS04", "PEMS08"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--limit-batches", type=int, help="Limit each split for a smoke run.")
    parser.add_argument("--out", type=Path, help="New output directory. Existing paths are refused.")
    args = parser.parse_args(argv)
    for name in ("dataset", "seed", "epochs"):
        override = getattr(args, name)
        if override is not None:
            settings[name] = override
    if not 0 <= settings["seed"] < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    if settings["epochs"] < 1 or (args.limit_batches is not None and args.limit_batches < 1):
        parser.error("--epochs and --limit-batches must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    settings["device"] = (
        "cuda:0" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    settings["limit_batches"] = args.limit_batches
    run_name = f'{settings["dataset"]}_FEDformer_seed{settings["seed"]}'
    if args.limit_batches is not None:
        run_name += "_smoke"
    output = (args.out or ROOT / "runs/clean_baseline" / run_name).resolve()
    if output.exists():
        parser.error(f"output directory already exists: {output}")
    return settings, output


def prepare_batch(batch, device):
    x, y, _, _ = batch
    x = x.squeeze(2).to(device).permute(0, 2, 1)
    y = y.to(device).permute(0, 2, 1)
    x_mark = torch.zeros(x.shape[0], x.shape[1], 4, device=device)
    return x, y, x_mark, torch.zeros_like(y)


@torch.no_grad()
def evaluate(model, loader, device, limit):
    model.eval()
    absolute_sum = squared_sum = count = 0
    for batch in islice(loader, limit):
        x, y, x_mark, x_dec = prepare_batch(batch, device)
        prediction = loader.dataset.denormalize(model(x, x_mark, x_dec, None))
        if prediction.shape != y.shape:
            raise RuntimeError(f"Expected prediction shape {y.shape}, received {prediction.shape}")
        error = prediction - y
        absolute_sum += error.abs().sum().item()
        squared_sum += error.square().sum().item()
        count += error.numel()
    if not all(math.isfinite(v) for v in (absolute_sum, squared_sum)):
        raise RuntimeError("Non-finite evaluation metrics")
    return absolute_sum / count, math.sqrt(squared_sum / count)


def train_epoch(model, loader, optimizer, device, limit):
    model.train()
    loss_sum = count = 0
    for batch in islice(loader, limit):
        x, y, x_mark, x_dec = prepare_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        prediction = loader.dataset.denormalize(model(x, x_mark, x_dec, None))
        loss = F.smooth_l1_loss(prediction, y, reduction="sum") / y.numel()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * y.numel()
        count += y.numel()
    return loss_sum / count


def main(argv=None):
    settings, output = options(argv)
    seed, device, limit = settings["seed"], torch.device(settings["device"]), settings["limit_batches"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    config = yaml.safe_load(MODEL_CONFIG.read_text(encoding="utf-8"))
    dataset_config = config["Dataset"][settings["dataset"]]
    model_config = config["Model"][settings["model"]]
    nodes = dataset_config["num_of_vertices"]
    model_config.update(enc_in=nodes, dec_in=nodes, c_out=nodes)
    data_path = ROOT / dataset_config["data_filename"]
    with np.load(data_path, allow_pickle=False) as source:
        raw_data = source["data"]
    train_end = int(settings["train_fraction"] * len(raw_data))
    val_end = int(settings["validation_end_fraction"] * len(raw_data))
    splits = (raw_data[:train_end], raw_data[train_end:val_end], raw_data[val_end:])
    # The forecasting dataset models the first feature only.
    mean = float(np.mean(splits[0], axis=(0, 1)).flat[0])
    std = float(np.std(splits[0], axis=(0, 1)).flat[0])
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError("Invalid training normalization statistics")
    window = (dataset_config["len_input"], dataset_config["num_for_predict"])
    if window != (model_config["seq_len"], model_config["pred_len"]):
        raise ValueError("Model sequence lengths must match the dataset windows")
    if any(len(split) < sum(window) for split in splits):
        raise ValueError("Each chronological split needs at least one complete window")
    loaders = [
        DataLoader(
            TimeDataset(split, mean, std, device, *window),
            batch_size=settings["batch_size"],
            shuffle=index == 0,
        )
        for index, split in enumerate(splits)
    ]
    train, val, test = loaders
    model = FEDformer(SimpleNamespace(**model_config)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    manifest = {
        "schema_version": 1,
        "status": "running",
        "protocol": settings,
        "model_config": model_config,
        "split_bounds": {"train": [0, train_end], "validation": [train_end, val_end], "test": [val_end, len(raw_data)]},
        "normalization": {"mean": mean, "std": std},
        "environment": capture_environment(device),
        "inputs": [fingerprint(p) for p in (data_path, PROTOCOL, MODEL_CONFIG)],
    }
    output.mkdir(parents=True, exist_ok=False)
    write_manifest(output, manifest)

    history_path = output / "history.csv"
    checkpoint_path = output / "best_model.pth"
    best_rmse = math.inf
    with history_path.open("x", newline="", encoding="utf-8") as history:
        writer = csv.DictWriter(history, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        for epoch in range(1, settings["epochs"] + 1):
            train_loss = train_epoch(model, train, optimizer, device, limit)
            val_mae, val_rmse = evaluate(model, val, device, limit)
            writer.writerow(dict(epoch=epoch, train_loss=train_loss, val_mae=val_mae, val_rmse=val_rmse))
            history.flush()
            print(f"Epoch {epoch:03d} | Train Loss {train_loss:.6f} | Val MAE {val_mae:.6f} | Val RMSE {val_rmse:.6f}")
            if val_rmse < best_rmse:
                best_rmse = val_rmse
                pending = checkpoint_path.with_suffix(".tmp")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "seed": seed,
                    "train_mean": mean,
                    "train_std": std,
                    "best_val_rmse": best_rmse,
                }, pending)
                pending.replace(checkpoint_path)

    best = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    test_mae, test_rmse = evaluate(model, test, device, limit)
    metrics_path = output / "final_metrics.txt"
    metrics = {
        "Dataset": settings["dataset"], "Model": settings["model"], "Seed": seed,
        "Batch size": settings["batch_size"], "Best epoch": best["epoch"],
        "Validation RMSE": best_rmse, "Test MAE": test_mae, "Test RMSE": test_rmse,
    }
    metrics_path.write_text("".join(f"{name}: {value}\n" for name, value in metrics.items()), encoding="utf-8")
    manifest.update(
        status="complete",
        outputs=[fingerprint(p, base=output) for p in (history_path, metrics_path, checkpoint_path)],
    )
    write_manifest(output, manifest)
    print(f"Test MAE {test_mae:.6f} | Test RMSE {test_rmse:.6f}")
    print(f"Saved results in {output}")


if __name__ == "__main__":
    main()
