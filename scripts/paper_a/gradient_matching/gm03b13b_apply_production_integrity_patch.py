#!/usr/bin/env python3
'''Apply the minimal GM03B10 production-integrity patch.

The patch is restricted to one exact, provenance-checked source version.
It backs up the original source, adds nested optimizer/scheduler state
digests, compares checkpoint hashes before/after the experiment, and records
the results in the existing report.

It does not execute GM03B10, load models/checkpoints, train models, or run an
optimizer step.
'''
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TARGET = ROOT / (
    "scripts/paper_a/gradient_matching/"
    "gm03b10_trigger_aware_equation2.py"
)
EXPECTED_SOURCE_SHA256 = (
    "93c660de2e9826d3a3ad6dd274ffe78e067f7564696a6a8debad7928d6659b27"
)
SNAPSHOT_DIR = ROOT / "RESEARCH_TRACKER/snapshots"
BACKUP = SNAPSHOT_DIR / (
    "gm03b10_pre_gm03b13b_integrity_patch_20261209.py"
)
MANIFEST = SNAPSHOT_DIR / (
    "gm03b10_pre_gm03b13b_integrity_patch_20261209.json"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one anchor for {label}; found {count}. "
            "No source changes were made."
        )
    return source.replace(old, new, 1)


def main() -> int:
    if not TARGET.is_file():
        raise FileNotFoundError(TARGET)
    if BACKUP.exists() or MANIFEST.exists():
        raise FileExistsError(
            "Backup or manifest already exists; refusing to overwrite: "
            f"{BACKUP} / {MANIFEST}"
        )

    original_bytes = TARGET.read_bytes()
    original_hash = sha256_bytes(original_bytes)
    if original_hash != EXPECTED_SOURCE_SHA256:
        raise RuntimeError(
            "GM03B10 source provenance mismatch. "
            f"Expected {EXPECTED_SOURCE_SHA256}, got {original_hash}. "
            "No source changes were made."
        )

    source = original_bytes.decode("utf-8")

    old_module_digest = '''def module_digest(module):
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        digest.update(name.encode())
        digest.update(
            tensor.detach().cpu().contiguous().numpy().tobytes()
        )
    return digest.hexdigest()
'''

    new_module_digest = old_module_digest + '''

def nested_digest(obj):
    # Stable digest for nested optimizer/scheduler state dictionaries.
    digest = hashlib.sha256()

    def update(value):
        if torch.is_tensor(value):
            tensor = value.detach().cpu().contiguous()
            digest.update(b"TENSOR")
            digest.update(str(tensor.dtype).encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            digest.update(b"ARRAY")
            digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
        elif isinstance(value, dict):
            digest.update(b"DICT")
            for key in sorted(value, key=str):
                update(key)
                update(value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(type(value).__name__.encode())
            for item in value:
                update(item)
        else:
            digest.update(repr(value).encode())

    update(obj)
    return digest.hexdigest()
'''

    source = replace_once(
        source, old_module_digest, new_module_digest, "nested_digest helper"
    )

    old_snapshot = '''    attacker_before = module_digest(attacker.trigger_generator)

    # ------------------------------------------------------------------
    # 4. Generate actual triggers from RAW history context and inject them.
'''
    new_snapshot = '''    attacker_before = module_digest(attacker.trigger_generator)

    # GM-03B-13B production integrity snapshots. Read-only; no optimizer step.
    if not hasattr(attacker, "attack_optim"):
        raise RuntimeError("Attacker is missing attack_optim.")
    if not hasattr(attacker, "atk_scheduler"):
        raise RuntimeError("Attacker is missing atk_scheduler.")

    attacker_optimizer_before = nested_digest(
        attacker.attack_optim.state_dict()
    )
    attacker_scheduler_before = nested_digest(
        attacker.atk_scheduler.state_dict()
    )
    attacker_checkpoint_before_run = sha256_file(ATTACKER_CHECKPOINT)
    fedformer_checkpoint_before_run = sha256_file(FEDFORMER_CHECKPOINT)

    if attacker_checkpoint_before_run != attacker_checkpoint_hash:
        raise RuntimeError(
            "Attacker checkpoint changed between initial provenance check "
            "and integrity snapshot."
        )
    if fedformer_checkpoint_before_run != fedformer_checkpoint_hash:
        raise RuntimeError(
            "FEDformer checkpoint changed between initial provenance check "
            "and integrity snapshot."
        )

    # ------------------------------------------------------------------
    # 4. Generate actual triggers from RAW history context and inject them.
'''
    source = replace_once(
        source, old_snapshot, new_snapshot, "attacker integrity snapshot"
    )

    old_final = '''    model_after = base.model_digest(model)
    attacker_after = module_digest(attacker.trigger_generator)
    model_unchanged = model_before == model_after
    attacker_unchanged = attacker_before == attacker_after
    victim_parameter_grads_empty = all(
        parameter.grad is None for parameter in params
    )

    if not model_unchanged:
        raise RuntimeError("Victim FEDformer changed during GM-03B-10.")
    if not attacker_unchanged:
        raise RuntimeError("Attacker trigger generator changed during GM-03B-10.")
    if not victim_parameter_grads_empty:
        raise RuntimeError("Unexpected victim .grad accumulation detected.")
'''
    new_final = '''    model_after = base.model_digest(model)
    attacker_after = module_digest(attacker.trigger_generator)
    attacker_optimizer_after = nested_digest(
        attacker.attack_optim.state_dict()
    )
    attacker_scheduler_after = nested_digest(
        attacker.atk_scheduler.state_dict()
    )
    attacker_checkpoint_after_run = sha256_file(ATTACKER_CHECKPOINT)
    fedformer_checkpoint_after_run = sha256_file(FEDFORMER_CHECKPOINT)

    model_unchanged = model_before == model_after
    attacker_unchanged = attacker_before == attacker_after
    attacker_optimizer_unchanged = (
        attacker_optimizer_before == attacker_optimizer_after
    )
    attacker_scheduler_unchanged = (
        attacker_scheduler_before == attacker_scheduler_after
    )
    attacker_checkpoint_unchanged = (
        attacker_checkpoint_before_run == attacker_checkpoint_after_run
    )
    fedformer_checkpoint_unchanged = (
        fedformer_checkpoint_before_run == fedformer_checkpoint_after_run
    )
    victim_parameter_grads_empty = all(
        parameter.grad is None for parameter in params
    )

    if not model_unchanged:
        raise RuntimeError("Victim FEDformer changed during GM-03B-10.")
    if not attacker_unchanged:
        raise RuntimeError("Attacker trigger generator changed during GM-03B-10.")
    if not attacker_optimizer_unchanged:
        raise RuntimeError("Attacker optimizer state changed during GM-03B-10.")
    if not attacker_scheduler_unchanged:
        raise RuntimeError("Attacker scheduler state changed during GM-03B-10.")
    if not attacker_checkpoint_unchanged:
        raise RuntimeError("Attacker checkpoint file changed during GM-03B-10.")
    if not fedformer_checkpoint_unchanged:
        raise RuntimeError("FEDformer checkpoint file changed during GM-03B-10.")
    if not victim_parameter_grads_empty:
        raise RuntimeError("Unexpected victim .grad accumulation detected.")
'''
    source = replace_once(
        source, old_final, new_final, "final production integrity checks"
    )

    old_report = '''        "model_unchanged": model_unchanged,
        "attacker_unchanged": attacker_unchanged,
        "victim_parameter_grads_empty": victim_parameter_grads_empty,
'''
    new_report = '''        "model_unchanged": model_unchanged,
        "attacker_unchanged": attacker_unchanged,
        "attacker_optimizer_state_unchanged": attacker_optimizer_unchanged,
        "attacker_scheduler_state_unchanged": attacker_scheduler_unchanged,
        "attacker_checkpoint_unchanged": attacker_checkpoint_unchanged,
        "fedformer_checkpoint_unchanged": fedformer_checkpoint_unchanged,
        "attacker_optimizer_state_digest_before": attacker_optimizer_before,
        "attacker_optimizer_state_digest_after": attacker_optimizer_after,
        "attacker_scheduler_state_digest_before": attacker_scheduler_before,
        "attacker_scheduler_state_digest_after": attacker_scheduler_after,
        "attacker_checkpoint_sha256_before": attacker_checkpoint_before_run,
        "attacker_checkpoint_sha256_after": attacker_checkpoint_after_run,
        "fedformer_checkpoint_sha256_before": fedformer_checkpoint_before_run,
        "fedformer_checkpoint_sha256_after": fedformer_checkpoint_after_run,
        "victim_parameter_grads_empty": victim_parameter_grads_empty,
'''
    source = replace_once(
        source, old_report, new_report, "report integrity fields"
    )

    compile(source, str(TARGET), "exec")

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TARGET, BACKUP)
    backup_hash = sha256_file(BACKUP)
    if backup_hash != EXPECTED_SOURCE_SHA256:
        raise RuntimeError("Backup verification failed; target not modified.")

    temp_path = TARGET.with_suffix(TARGET.suffix + ".tmp")
    if temp_path.exists():
        raise FileExistsError(temp_path)
    temp_path.write_text(source, encoding="utf-8")
    os.replace(temp_path, TARGET)

    patched_hash = sha256_file(TARGET)
    manifest = {
        "experiment": "GM03B13B_PRODUCTION_PATCH",
        "target": str(TARGET.relative_to(ROOT)),
        "original_sha256": original_hash,
        "backup": str(BACKUP.relative_to(ROOT)),
        "backup_sha256": backup_hash,
        "patched_sha256": patched_hash,
        "checks": {
            "source_provenance_matched": True,
            "all_patch_anchors_unique": True,
            "patched_source_compiles": True,
            "backup_matches_original": True,
        },
        "patch_scope": [
            "add nested_digest helper",
            "snapshot attacker optimizer state",
            "snapshot attacker scheduler state",
            "compare checkpoint SHA256 before/after",
            "record integrity results in GM03B10 report",
        ],
        "execution": {
            "gm03b10_executed": False,
            "model_loaded": False,
            "training_executed": False,
            "optimizer_step_executed": False,
            "checkpoint_modified": False,
        },
    }
    MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\\n",
        encoding="utf-8",
    )

    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("\\nPatch applied. GM03B10 was NOT executed.")
    print("Next: inspect git diff and py_compile.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
