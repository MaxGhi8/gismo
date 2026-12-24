#!/usr/bin/env python3
"""Plot active spectral training and global coarse-correction experiments."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "diverse": "#4C78A8",
    "teapot_fine400": "#F58518",
    "teapot_active1": "#54A24B",
    "teapot_active2": "#B279A2",
    "exact": "#1f1f1f",
    "none": "#9D9D9D",
    "ritz": "#E45756",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def neural(rows: list[dict[str, str]], label: str) -> dict[str, str]:
    return next(
        row for row in rows
        if row["benchmark_label"] == label and row["method"].startswith("neural")
    )


def save(fig: plt.Figure, figures: Path, stem: str) -> None:
    fig.savefig(figures / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(figures / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_teapot_rank(rows: list[dict[str, str]], figures: Path) -> None:
    models = (
        ("diverse", "diverse data"),
        ("teapot_fine400", "ordinary fine-tune"),
        ("teapot_active1", "active spectral data"),
    )
    ranks = np.array([0, 8, 16, 24, 32, 40, 48, 64])
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.45))
    for model, display in models:
        selected = [
            neural(rows, f"teapot__{model}__exact_r{rank}") for rank in ranks
        ]
        axes[0].plot(
            ranks, [int(row["iterations"]) for row in selected],
            marker="o", linewidth=2, label=display, color=COLORS[model],
        )
        axes[1].plot(
            ranks, [1e3 * float(row["solve_mean_s"]) for row in selected],
            marker="o", linewidth=2, color=COLORS[model],
        )
        axes[2].plot(
            ranks, [float(row["condition_estimate"]) for row in selected],
            marker="o", linewidth=2, color=COLORS[model],
        )
    baseline_label = "teapot__teapot_active1__exact_r0"
    exact = next(
        row for row in rows
        if row["benchmark_label"] == baseline_label
        and row["method"] == "scaled Dirichlet"
    )
    for axis, value in zip(
        axes,
        (
            int(exact["iterations"]),
            1e3 * float(exact["solve_mean_s"]),
            float(exact["condition_estimate"]),
        ),
    ):
        axis.axhline(
            value, color=COLORS["exact"], linestyle="--", linewidth=1.4,
            label="scaled Dirichlet" if axis is axes[0] else None,
        )
        axis.grid(True, alpha=0.25)
        axis.set_xlabel("global correction rank $q$")
    axes[0].set_ylabel("PCG iterations")
    axes[1].set_ylabel("total solve time [ms]")
    axes[2].set_ylabel(r"condition estimate $\widehat\kappa$")
    axes[2].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Teapot: local data and the global spectral coarse space", y=1.02)
    fig.tight_layout()
    save(fig, figures, "teapot_active_spectral_rank")


def load_convergence(run_dir: Path, label: str) -> list[dict[str, str]]:
    return read_rows(run_dir / f"{label}__convergence.csv")


def plot_ritz_convergence(run_dir: Path, figures: Path) -> None:
    curves = (
        ("teapot__teapot_active1__exact_r0", "neural", "active local only", "#54A24B"),
        ("teapot__teapot_active1__ritz_r32_q2", "neural", "Ritz $q=32$, 2 powers", "#F2CF5B"),
        ("teapot__teapot_active1__ritz_r32_q4", "neural", "Ritz $q=32$, 4 powers", "#E45756"),
        ("teapot__teapot_active1__ritz_r32_q6", "neural", "Ritz $q=32$, 6 powers", "#B279A2"),
        ("teapot__teapot_active1__exact_r32", "neural", "full-spectrum reference", "#4C78A8"),
        ("teapot__teapot_active1__exact_r0", "scaled Dirichlet", "scaled Dirichlet", "#1f1f1f"),
        ("teapot__teapot_active1__exact_r0", "none", "none", "#9D9D9D"),
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.15))
    for label, method_prefix, display, color in curves:
        data = load_convergence(run_dir, label)
        selected = [
            row for row in data
            if (row["method"].startswith("neural")
                if method_prefix == "neural" else row["method"] == method_prefix)
        ]
        residual = np.array([float(row["residual"]) for row in selected])
        residual /= residual[0]
        ax.semilogy(
            np.arange(len(residual)), residual, marker="o", markersize=3,
            linewidth=1.7, label=display, color=color,
        )
    ax.axhline(1e-8, color="black", linestyle=":", linewidth=1)
    ax.set_xlabel("PCG iteration")
    ax.set_ylabel("relative residual")
    ax.grid(True, which="both", alpha=0.24)
    ax.legend(frameon=False, fontsize=8.3, ncol=2)
    ax.set_title("Teapot convergence: increasingly accurate Ritz spaces")
    fig.tight_layout()
    save(fig, figures, "teapot_ritz_convergence")


def plot_finegrid(rows: list[dict[str, str]], figures: Path) -> None:
    exact_rows = [
        row for row in rows
        if row["benchmark_label"].startswith("finegrid__finegrid__exact_r")
        and row["method"].startswith("neural")
    ]
    exact_rows.sort(
        key=lambda row: int(re.search(r"_r(\d+)$", row["benchmark_label"])[1])
    )
    ranks = np.array([
        int(re.search(r"_r(\d+)$", row["benchmark_label"])[1])
        for row in exact_rows
    ])
    iterations = np.array([int(row["iterations"]) for row in exact_rows])
    times = np.array([1e3 * float(row["solve_mean_s"]) for row in exact_rows])
    base_label = "finegrid__finegrid__exact_r0"
    exact = next(
        row for row in rows
        if row["benchmark_label"] == base_label
        and row["method"] == "scaled Dirichlet"
    )
    ritz = [
        neural(rows, f"finegrid__finegrid__ritz_r96_q{power}")
        for power in (4, 6)
    ]

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6))
    axes[0].plot(ranks, iterations, marker="o", linewidth=2, label="full-spectrum construction")
    axes[1].plot(ranks, times, marker="o", linewidth=2, label="full-spectrum construction")
    for axis, values, exact_value in (
        (axes[0], [int(row["iterations"]) for row in ritz], int(exact["iterations"])),
        (axes[1], [1e3 * float(row["solve_mean_s"]) for row in ritz], 1e3 * float(exact["solve_mean_s"])),
    ):
        axis.scatter([96, 96], values, marker="D", s=55, color=["#E45756", "#B279A2"], zorder=4)
        axis.axhline(exact_value, color="#1f1f1f", linestyle="--", label="scaled Dirichlet")
        axis.grid(True, alpha=0.25)
        axis.set_xlabel("global correction rank $q$")
    axes[0].set_ylabel("PCG iterations")
    axes[1].set_ylabel("total solve time [ms]")
    axes[0].annotate("Ritz, 4/6 powers", xy=(96, min(int(row["iterations"]) for row in ritz)), xytext=(125, 20), arrowprops={"arrowstyle": "->"}, fontsize=8)
    axes[0].legend(frameon=False, fontsize=8.3)
    fig.suptitle(r"Refined Yeti, $p=2$, $r=3$: correction-rank convergence", y=1.02)
    fig.tight_layout()
    save(fig, figures, "finegrid_spectral_rank")


def plot_geometry(rows: list[dict[str, str]], figures: Path) -> None:
    labels = (
        ("yeti_k21", "Yeti\n$K=21$"),
        ("lake_k4", "lake\n$K=4$"),
        ("lake_k16", "lake\n$K=16$"),
        ("square_k4", "square\n$K=4$"),
        ("square_k16", "square\n$K=16$"),
        ("ldomain_k3_heldout", "L held out\n$K=3$"),
        ("ldomain_k12_heldout", "L held out\n$K=12$"),
        ("teapot_k32", "teapot\n$K=32$"),
    )
    methods = (
        ("none", "none", "#9D9D9D"),
        ("scaled Dirichlet", "scaled Dirichlet", "#1f1f1f"),
        ("neural", "diverse + rank 32", "#4C78A8"),
    )
    all_rows: list[list[dict[str, str]]] = []
    for key, _ in labels:
        case = f"geometry__{key}__diverse_exact_r32"
        case_rows = [row for row in rows if row["benchmark_label"] == case]
        all_rows.append(case_rows)

    x = np.arange(len(labels))
    width = 0.25
    fig, axes = plt.subplots(2, 1, figsize=(10.7, 6.2), sharex=True)
    for method_index, (method, display, color) in enumerate(methods):
        selected = []
        for case_rows in all_rows:
            if method == "neural":
                selected.append(next(row for row in case_rows if row["method"].startswith("neural")))
            else:
                selected.append(next(row for row in case_rows if row["method"] == method))
        offset = (method_index - 1) * width
        axes[0].bar(x + offset, [int(row["iterations"]) for row in selected], width, label=display, color=color)
        axes[1].bar(x + offset, [1e3 * float(row["solve_mean_s"]) for row in selected], width, color=color)
    axes[0].set_ylabel("PCG iterations")
    axes[1].set_ylabel("total solve time [ms]")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x, [display for _, display in labels])
    for axis in axes:
        axis.grid(True, axis="y", alpha=0.22)
    axes[0].legend(frameon=False, ncol=3, fontsize=8.7)
    axes[0].set_title("Geometry transfer with a rank-32 exact-mode diagnostic")
    fig.tight_layout()
    save(fig, figures, "geometry_spectral_comparison")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)
    rows = read_rows(run_dir / "benchmark.csv")
    plot_teapot_rank(rows, figures)
    plot_ritz_convergence(run_dir, figures)
    plot_finegrid(rows, figures)
    plot_geometry(rows, figures)
    print(f"Figures written to {figures}")


if __name__ == "__main__":
    main()
