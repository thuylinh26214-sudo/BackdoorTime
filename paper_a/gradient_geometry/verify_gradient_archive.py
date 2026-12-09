"""Validate the archived clean-gradient Gram matrices and eigensystems."""

import argparse
from pathlib import Path

import numpy as np

from paper_a.provenance import ROOT

ARCHIVES = {
    "v1": ("clean_gradient_subspace", 20),
    "v2": ("clean_gradient_subspace_v2", 80),
}


def audit_archive(path: Path, batches: int):
    indices = np.load(path / "sample_indices.npy", allow_pickle=False)
    if (
        indices.shape != (4 * batches,)
        or not np.issubdtype(indices.dtype, np.integer)
        or indices.min() < 0
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("invalid or repeated archived window indices")
    gram = np.load(path / "clean_gradient_gram.npy", allow_pickle=False)
    with np.load(path / "clean_gradient_eigensystem.npz", allow_pickle=False) as saved:
        values = saved["eigenvalues"]
        vectors = saved["eigenvectors"]
        fractions = saved["explained_variance"]
        cumulative = saved["cumulative_explained_variance"]

    for name, array, shape in (
        ("Gram matrix", gram, (batches, batches)),
        ("eigenvalues", values, (batches,)),
        ("eigenvectors", vectors, (batches, batches)),
        ("explained variance", fractions, (batches,)),
        ("cumulative variance", cumulative, (batches,)),
    ):
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"invalid {name}")

    scale = np.linalg.norm(gram, ord="fro")
    if scale <= 0 or np.linalg.norm(gram - gram.T, ord="fro") > 1e-10 * scale:
        raise ValueError("zero or asymmetric Gram matrix")
    if values[-1] < -1e-10 * scale or (np.diff(values) > 1e-10 * scale).any():
        raise ValueError("misordered or negative eigenvalues")
    if not np.allclose(vectors.T @ vectors, np.eye(batches), atol=1e-8, rtol=0):
        raise ValueError("eigenvectors are not orthonormal")
    residual = np.linalg.norm(gram @ vectors - vectors * values, ord="fro") / scale
    if residual > 1e-8:
        raise ValueError(f"Gram matrix and eigensystem disagree: residual={residual:.3e}")
    if not (
        np.allclose(fractions, values / values.sum(), atol=1e-8, rtol=0)
        and np.allclose(cumulative, np.cumsum(fractions), atol=1e-8, rtol=0)
    ):
        raise ValueError("variance summaries disagree with eigenvalues")
    return residual


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", choices=tuple(ARCHIVES))
    args = parser.parse_args(argv)
    for name in (args.archive,) if args.archive else ARCHIVES:
        location, batches = ARCHIVES[name]
        try:
            residual = audit_archive(ROOT / "experiments" / location, batches)
        except (OSError, ValueError, KeyError) as error:
            parser.exit(1, f"{name}: verification failed: {error}\n")
        print(f"{name}: PASS ({batches} batches, relative eigensystem residual {residual:.3e})")


if __name__ == "__main__":
    main()
