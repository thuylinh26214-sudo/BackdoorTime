"""Resolve historical analysis module paths."""

from pathlib import Path

_root = Path(__file__).resolve().parents[2]
__path__.append(str(_root / "scripts/paper_a/gradient_geometry"))
__path__.append(str(_root / "scripts/paper_a/diagnostics"))
