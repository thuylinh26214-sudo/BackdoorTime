"""List source modules, static imports, and artifact path literals without executing scripts."""

import argparse
import ast
import csv
from importlib.util import resolve_name
from pathlib import Path
import sys
import tomllib

from scripts.maintenance.verify_layout import LAYOUT, ROOT, check_code

ARTIFACT_ROOTS = {"configs", "data", "checkpoints", "experiments", "runs", "logs"}
ARTIFACT_SUFFIXES = {".pth", ".npz", ".npy", ".csv", ".dat", ".yaml"}


def imports(tree, module, package_file):
    package = module if package_file else module.rpartition(".")[0]
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            name = node.module or ""
            if node.level:
                name = resolve_name("." * node.level + name, package)
            names.add(name)
            names.update(f"{name}.{alias.name}" for alias in node.names if alias.name != "*")
    return names


def local_module(name, modules):
    while name:
        if name in modules:
            return name
        name = name.rpartition(".")[0]
    return None


def artifact_literals(tree):
    strings = (
        node.value.strip().replace("\\", "/")
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    )
    return sorted({
        value for value in strings
        if value and "\n" not in value and "\t" not in value
        and (value.split("/", 1)[0] in ARTIFACT_ROOTS or Path(value).suffix in ARTIFACT_SUFFIXES)
    })


def inventory():
    with LAYOUT.open("rb") as source:
        assigned = check_code(ROOT, tomllib.load(source))
    files = {name: role for name, role in assigned.items() if name.endswith(".py")}
    modules = {}
    for name in files:
        path = Path(name)
        package = path.name == "__init__.py"
        module = ".".join((path.parent if package else path.with_suffix("")).parts)
        if module:
            modules[module] = name
    for module, name in sorted(modules.items(), key=lambda item: item[1]):
        path = ROOT / name
        tree = ast.parse(path.read_bytes(), filename=name)
        targets = imports(tree, module, path.name == "__init__.py")
        dependencies = {
            resolved for target in targets if (resolved := local_module(target, modules)) and resolved != module
        }
        root_imports = sorted(item for item in dependencies if "/" not in modules[item])
        package_imports = sorted(dependencies.difference(root_imports))
        yield (name, module, files[name], ", ".join(root_imports), ", ".join(package_imports),
               ", ".join(artifact_literals(tree)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write TSV to a new file.")
    args = parser.parse_args(argv)
    rows = list(inventory())
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            write_inventory(stream, rows)
    else:
        write_inventory(sys.stdout, rows)


def write_inventory(stream, rows):
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("path", "module", "role", "root_imports", "package_imports", "artifact_path_literals"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()
