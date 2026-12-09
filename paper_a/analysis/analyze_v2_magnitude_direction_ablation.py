"""Compatibility entry point for the V2 magnitude/direction ablation."""

import os
import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

TARGET = (
    ROOT
    / "scripts"
    / "paper_a"
    / "diagnostics"
    / "influence"
    / "analyze_v2_magnitude_direction_ablation.py"
)


def main():
    if not TARGET.is_file():
        raise FileNotFoundError(
            f"V2 magnitude/direction implementation not found: {TARGET}"
        )

    root_string = str(ROOT)

    if root_string not in sys.path:
        sys.path.insert(0, root_string)

    # Ensure repository-relative paths resolve correctly.
    os.chdir(ROOT)

    runpy.run_path(
        str(TARGET),
        run_name="__main__",
    )


if __name__ == "__main__":
    main()
