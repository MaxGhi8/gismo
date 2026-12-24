#!/usr/bin/env python3
"""Plot geometry-transfer solver comparisons from reproducible benchmark CSVs."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CASE_ORDER = [
    "reference",
    "lake_split1",
    "lake_split2",
    "square_split1",
    "square_split2",
    "ldomain_heldout",
    "ldomain_split1_heldout",
    "teapot",
]
CASE_LABEL = {
    "reference": "Yeti",
    "lake_split1": "Lake\n$K=4$",
    "lake_split2": "Lake\n$K=16$",
    "square_split1": "Square\n$K=4$",
    "square_split2": "Square\n$K=16$",
    "ldomain_heldout": "L-domain\n$K=3$",
    "ldomain_split1_heldout": "L-domain\n$K=12$",
    "teapot": "Teapot\n$K=32$",
}
STRATEGY_LABEL = {
    "none": "None",
    "yeti": "Yeti-only NN",
    "diverse": "Geometry-diverse NN",
    "specialized": "Teapot-tuned NN",
    "scaled": "Scaled Dirichlet",
}
COLORS = {
    "none": "#8c8c8c",
    "yeti": "#d95f02",
    "diverse": "#1b9e77",
    "specialized": "#7570b3",
    "scaled": "#1f77b4",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--specialized-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def model_strategy(label: str) -> str:
    if "yeti_schur_fullrank" in label:
        return "yeti"
    if "geometry_diverse" in label:
        return "diverse"
    if "teapot_finetuned" in label:
        return "specialized"
    raise ValueError(f"Cannot identify model strategy from {label!r}")


def case_name(label: str) -> str:
    return label.split("__", 1)[1]


def load_benchmarks(paths: list[Path]) -> dict[tuple[str, str], dict[str, float]]:
    values: dict[tuple[str, str], dict[str, float]] = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                case = case_name(row["benchmark_label"])
                method = row["method"]
                if method.startswith("neural"):
                    strategy = model_strategy(row["benchmark_label"])
                elif method == "none":
                    strategy = "none"
                elif method == "scaled Dirichlet":
                    strategy = "scaled"
                else:
                    continue
                values[(case, strategy)] = {
                    "iterations": float(row["iterations"]),
                    "time_ms": 1.0e3 * float(row["solve_mean_s"]),
                }
    return values


def save_figure(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(figure)


def comparison_figure(values: dict[tuple[str, str], dict[str, float]], output: Path) -> None:
    strategies = ["none", "yeti", "diverse", "specialized", "scaled"]
    x = np.arange(len(CASE_ORDER), dtype=float)
    width = 0.16
    figure, axes = plt.subplots(1, 2, figsize=(14.0, 5.1), constrained_layout=True)
    for index, strategy in enumerate(strategies):
        offset = (index - (len(strategies) - 1) / 2) * width
        iterations = [values[(case, strategy)]["iterations"] for case in CASE_ORDER]
        times = [values[(case, strategy)]["time_ms"] for case in CASE_ORDER]
        axes[0].bar(x + offset, iterations, width, label=STRATEGY_LABEL[strategy],
                    color=COLORS[strategy])
        axes[1].bar(x + offset, times, width, color=COLORS[strategy])
    axes[0].set_ylabel("PCG iterations")
    axes[1].set_ylabel("Total solve time [ms]")
    for axis in axes:
        axis.set_xticks(x, [CASE_LABEL[case] for case in CASE_ORDER])
        axis.set_yscale("log")
        axis.grid(axis="y", which="both", alpha=0.25)
    axes[0].legend(ncol=2, frameon=False, fontsize=9)
    axes[0].set_title("Convergence")
    axes[1].set_title("Solve-only wall time")
    save_figure(figure, output / "geometry_solver_comparison")


def convergence_rows(run_dir: Path, case: str) -> dict[str, list[tuple[int, float]]]:
    curves: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for path in run_dir.glob(f"*__{case}__convergence.csv"):
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                method = row["method"]
                if method.startswith("neural"):
                    strategy = model_strategy(row["benchmark_label"])
                elif method == "none":
                    strategy = "none"
                elif method == "scaled Dirichlet":
                    strategy = "scaled"
                else:
                    continue
                curves[strategy].append((int(row["iteration"]), float(row["residual"])))
    return curves


def convergence_figure(comparison: Path, specialized: Path, output: Path) -> None:
    cases = ["ldomain_split1_heldout", "teapot"]
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)
    for axis, case in zip(axes, cases):
        curves = convergence_rows(comparison, case)
        curves.update(convergence_rows(specialized, case))
        for strategy in ["none", "yeti", "diverse", "specialized", "scaled"]:
            points = sorted(curves[strategy])
            iteration = np.asarray([point[0] for point in points])
            residual = np.asarray([point[1] for point in points])
            axis.semilogy(iteration, residual / residual[0], linewidth=2.0,
                          color=COLORS[strategy], label=STRATEGY_LABEL[strategy])
        axis.axhline(1.0e-8, color="black", linestyle="--", linewidth=1.0)
        axis.set_xlabel("PCG iteration")
        axis.set_ylabel(r"relative residual $\|r_j\|_2/\|r_0\|_2$")
        axis.set_title(CASE_LABEL[case].replace("\n", ", "))
        axis.grid(which="both", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    save_figure(figure, output / "geometry_convergence_histories")


def main() -> None:
    arguments = parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    values = load_benchmarks([
        arguments.comparison_dir / "benchmark.csv",
        arguments.specialized_dir / "benchmark.csv",
    ])
    comparison_figure(values, arguments.output)
    convergence_figure(arguments.comparison_dir, arguments.specialized_dir,
                       arguments.output)


if __name__ == "__main__":
    main()
