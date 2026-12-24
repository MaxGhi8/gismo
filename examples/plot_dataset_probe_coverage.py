#!/usr/bin/env python3
"""Visualize mode coverage and target gains of generated Schur probes."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FAMILY_NAMES = {0: "GRF", 1: "IID", 2: "canonical basis"}
FAMILY_COLORS = {0: "#D55E00", 1: "#009E73", 2: "#0072B2"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--patch", type=int, default=1, help="Patch used for covariance spectra")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    gains: dict[int, list[float]] = defaultdict(list)
    patch_vectors: dict[int, list[np.ndarray]] = defaultdict(list)
    with args.dataset.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        patch_column = header.index("patch_id")
        skeleton_column = header.index("n_skeleton")
        family_column = header.index("probe_family")
        rhs_columns = [i for i, name in enumerate(header) if name.startswith("dirichlet_")]
        output_columns = [i for i, name in enumerate(header) if name.startswith("output_")]

        for row in reader:
            family = int(float(row[family_column]))
            n_skeleton = int(float(row[skeleton_column]))
            rhs = np.fromiter(
                (float(row[index]) for index in rhs_columns[:n_skeleton]), dtype=float
            )
            target = np.fromiter(
                (float(row[index]) for index in output_columns[:n_skeleton]), dtype=float
            )
            gains[family].append(float(np.linalg.norm(target) / np.linalg.norm(rhs)))
            if int(float(row[patch_column])) == args.patch:
                patch_vectors[family].append(rhs)

    figure, axes = plt.subplots(1, 2, figsize=(10.3, 4.2))
    families = sorted(gains)
    box = axes[0].boxplot(
        [gains[family] for family in families],
        labels=[FAMILY_NAMES[family] for family in families],
        patch_artist=True,
        showfliers=False,
    )
    for patch, family in zip(box["boxes"], families, strict=True):
        patch.set_facecolor(FAMILY_COLORS[family])
        patch.set_alpha(0.8)
    axes[0].set_ylabel(r"operator gain $\|S_k v\|_2 / \|v\|_2$")
    axes[0].set_title("Target amplification by probe family")
    axes[0].grid(axis="y", alpha=0.25)

    all_vectors = []
    for family in families:
        matrix = np.stack(patch_vectors[family])
        all_vectors.append(matrix)
        covariance = matrix.T @ matrix / matrix.shape[0]
        eigenvalues = np.linalg.eigvalsh(covariance)[::-1]
        normalized = eigenvalues / eigenvalues[0]
        resolved = normalized > 1e-12
        axes[1].semilogy(
            np.arange(1, resolved.sum() + 1), normalized[resolved],
            label=FAMILY_NAMES[family], color=FAMILY_COLORS[family], linewidth=2,
        )
    combined = np.concatenate(all_vectors)
    eigenvalues = np.linalg.eigvalsh(combined.T @ combined / combined.shape[0])[::-1]
    normalized = eigenvalues / eigenvalues[0]
    resolved = normalized > 1e-12
    axes[1].semilogy(
        np.arange(1, resolved.sum() + 1), normalized[resolved],
        label="rich combined", color="#222222", linewidth=2.5, linestyle="--",
    )
    axes[1].set_xlabel("empirical covariance mode")
    axes[1].set_ylabel("normalized eigenvalue")
    axes[1].set_title(f"Probe-space coverage on patch {args.patch}")
    axes[1].grid(alpha=0.25, which="both")
    axes[1].legend(frameon=False, fontsize=9)

    figure.suptitle("Rich fine-grid dataset: basis identification + stochastic robustness")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Wrote {args.output.with_suffix('.png')} and PDF companion")


if __name__ == "__main__":
    main()
