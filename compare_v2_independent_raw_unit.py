"""Compatibility entry point for the archived-CSV raw/unit comparison."""

from runpy import run_module


if __name__ == "__main__":
    run_module(
        "scripts.paper_a.gradient_geometry.geometry.compare_v2_independent_raw_unit",
        run_name="__main__",
        alter_sys=True,
    )
