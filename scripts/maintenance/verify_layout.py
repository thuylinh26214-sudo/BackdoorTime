"""Check code ownership and verify the paths and hashes of archived research files."""

import argparse
import ast
from collections import Counter
import csv
from importlib.util import find_spec
from pathlib import Path
import tomllib

from paper_a.core.provenance import ROOT, fingerprint

LAYOUT = ROOT / "paper_a/layout.toml"
SMALL_LIMIT = 16 * 1024 * 1024


def check_code(root, layout):
    assigned = {}
    for role, patterns in layout["code"].items():
        for pattern in patterns:
            matches = sorted(path for path in root.glob(pattern) if path.is_file())
            if not matches:
                raise ValueError(f"{role}: pattern matched no files: {pattern}")
            for path in matches:
                name = path.relative_to(root).as_posix()
                if name in assigned:
                    raise ValueError(f"{name}: assigned to {assigned[name]} and {role}")
                assigned[name] = role
    for pattern in ("*.py", "paper_a/**/*.py", "forecast_models/**/*.py", "scripts/**/*.py", "tests/**/*.py", "configs/*.yaml", "paper_a/configs/*.yaml"):
        for path in root.glob(pattern):
            name = path.relative_to(root).as_posix()
            if name not in assigned:
                raise ValueError(f"unclassified source: {name}")
            if path.suffix == ".py":
                ast.parse(path.read_bytes(), filename=name)
    for name, role in assigned.items():
        if role == "paper_a_maintained" and name.endswith(".py"):
            resolve_module(root, name)
    for module in layout["compatibility_modules"]:
        name = module.replace(".", "/") + ".py"
        if assigned.get(name) != "compatibility":
            raise ValueError(f"compatibility module is not registered: {module}")
        resolve_module(root, name)
    return assigned


def resolve_module(root, name):
    module = ".".join(Path(name).with_suffix("").parts)
    spec = find_spec(module)
    if spec is None or spec.origin is None or Path(spec.origin).resolve() != (root / name).resolve():
        raise ValueError(f"could not resolve {module} to {name}")


def check_archive(root, manifest, full):
    total = hashed = 0
    seen = set()
    with (root / manifest).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            name = row["path"]
            path = root / name
            if name in seen or not path.resolve().is_relative_to(root):
                raise ValueError(f"invalid archive path: {name}")
            seen.add(name)
            size = int(row["bytes"])
            if path.stat().st_size != size or not path.is_file():
                raise ValueError(f"archive file size or type changed: {name}")
            if full or size <= SMALL_LIMIT:
                if fingerprint(path, base=root)["sha256"] != row["sha256"]:
                    raise ValueError(f"archive hash changed: {name}")
                hashed += 1
            total += 1
    if not total:
        raise ValueError("empty archive manifest")
    return total, hashed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--code-only", action="store_true", help="Check sources without local archives.")
    mode.add_argument("--full", action="store_true", help="Recompute all archive hashes, including large files.")
    parser.add_argument("--list", action="store_true", help="List every classified source.")
    args = parser.parse_args(argv)
    try:
        with LAYOUT.open("rb") as stream:
            layout = tomllib.load(stream)
        assigned = check_code(ROOT, layout)
        if args.list:
            for name, role in sorted(assigned.items()):
                print(f"{role:24} {name}")
        for role, count in sorted(Counter(assigned.values()).items()):
            print(f"{role}: {count}")
        if not args.code_only:
            total, hashed = check_archive(ROOT, layout["archive"]["manifest"], args.full)
            print(f"Archive: {total} sizes checked, {hashed} SHA-256 digests checked")
    except (OSError, ValueError, KeyError, SyntaxError, ImportError) as error:
        parser.exit(1, f"Layout verification failed: {error}\n")
    print("PASS")


if __name__ == "__main__":
    main()
