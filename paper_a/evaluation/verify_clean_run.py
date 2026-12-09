"""Verify clean baseline metrics and the checksum manifest when available."""

import argparse
import csv
import json
import math
from pathlib import Path

from paper_a.provenance import ROOT, fingerprint

REFERENCE = ROOT / "experiments/clean_baseline/PEMS03_FEDformer_seed2026"
OUTPUTS = {"history.csv", "final_metrics.txt", "best_model.pth"}


def verify(directory):
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file() and directory != REFERENCE:
        raise ValueError("manifest.json is missing from the new run")
    manifest = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["schema_version"] != 1 or manifest["status"] != "complete":
            raise ValueError("manifest does not describe a completed supported run")
        outputs = manifest["outputs"]
        if len(outputs) != len(OUTPUTS) or {row["path"] for row in outputs} != OUTPUTS:
            raise ValueError("manifest must list the three expected outputs")
        for row in outputs:
            if fingerprint(directory / row["path"], base=directory) != row:
                raise ValueError(f'output checksum mismatch: {row["path"]}')

    if (directory / "best_model.pth").stat().st_size == 0:
        raise ValueError("empty checkpoint")
    with (directory / "history.csv").open(encoding="utf-8", newline="") as history:
        rows = [
            (int(row["epoch"]), *(float(row[key]) for key in ("train_loss", "val_mae", "val_rmse")))
            for row in csv.DictReader(history)
        ]
    if not rows or [row[0] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("history epochs must be consecutive and start at one")
    if not all(math.isfinite(v) and v >= 0 for row in rows for v in row[1:]):
        raise ValueError("history contains invalid metrics")
    metrics = dict(
        line.split(": ", maxsplit=1)
        for line in (directory / "final_metrics.txt").read_text(encoding="utf-8").splitlines()
    )
    best = min(rows, key=lambda row: row[3])
    if int(metrics["Best epoch"]) != best[0] or not math.isclose(float(metrics["Validation RMSE"]), best[3]):
        raise ValueError("reported best epoch or validation RMSE disagrees with history")
    test_mae, test_rmse = (float(metrics[key]) for key in ("Test MAE", "Test RMSE"))
    if not all(math.isfinite(v) and v >= 0 for v in (test_mae, test_rmse)) or test_mae > test_rmse + 1e-6:
        raise ValueError("invalid test MAE/RMSE")
    if manifest is not None:
        protocol = manifest["protocol"]
        if (len(rows), metrics["Dataset"], metrics["Model"], int(metrics["Seed"]), int(metrics["Batch size"])) != (
            protocol["epochs"], protocol["dataset"], protocol["model"], protocol["seed"], protocol["batch_size"]
        ):
            raise ValueError("training history or metrics disagree with the protocol")
    return metrics, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=REFERENCE)
    args = parser.parse_args(argv)
    try:
        metrics, manifest = verify(args.directory.resolve())
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Verification failed: {error}\n")
    scope = "metrics and output checksums" if manifest else "historical metrics and checkpoint presence"
    print(f"PASS ({scope}): best epoch {metrics['Best epoch']}, test MAE {metrics['Test MAE']}, test RMSE {metrics['Test RMSE']}")
    if manifest and manifest["protocol"]["limit_batches"] is not None:
        print("This is a smoke run with limited batches.")


if __name__ == "__main__":
    main()
