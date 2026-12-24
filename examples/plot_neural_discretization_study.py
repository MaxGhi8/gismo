#!/usr/bin/env python3
"""Plot degree/refinement and convergence results from a neural IETI study."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "neural": "#0072B2",
    "scaled Dirichlet": "#009E73",
    "none": "#777777",
    "epsilon": "#D55E00",
    "nearest": "#CC79A7",
    "idw": "#0072B2",
    "retrained": "#6A3D9A",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def neural_label(method: str) -> str:
    return "neural" if method.startswith("neural") else method


def case_key(row: dict[str, str]) -> tuple[int, int]:
    return int(row["degree"]), int(row["refinements"])


def save_figure(figure: plt.Figure, output: Path) -> None:
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def plot_iterations(rows: list[dict[str, str]], output: Path) -> None:
    preferred = {
        (2, 2): "reference",
        (2, 3): "p2_r3_idw",
        (2, 4): "p2_r4_idw",
        (3, 2): "p3_r2_idw",
        (3, 3): "p3_r3_idw",
        (4, 2): "p4_r2_idw",
    }
    selected = [
        row
        for row in rows
        if any(token in row["benchmark_label"] for token in [preferred.get(case_key(row), "")])
        and preferred.get(case_key(row), "")
    ]
    cases = sorted({case_key(row) for row in selected}, key=lambda item: (item[1], item[0]))
    labels = [f"p={degree}\nr={refinement}" for degree, refinement in cases]
    methods = ["neural", "scaled Dirichlet", "none"]
    width = 0.24

    figure, axis = plt.subplots(figsize=(9.4, 4.8))
    for method_index, method in enumerate(methods):
        values = []
        for case in cases:
            candidates = [
                row for row in selected
                if case_key(row) == case and neural_label(row["method"]) == method
            ]
            values.append(float(candidates[0]["iterations"]) if candidates else math.nan)
        positions = np.arange(len(cases)) + (method_index - 1) * width
        bars = axis.bar(
            positions, values, width, label=method,
            color=COLORS[method], edgecolor="white", linewidth=0.7,
        )
        axis.bar_label(bars, fmt="%.0f", padding=2, fontsize=8)

    axis.set_xticks(np.arange(len(cases)), labels)
    axis.set_ylabel("PCG iterations to $10^{-8}$")
    axis.set_title("Discretization transfer from one model trained at p=2, r=2")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=3, loc="upper left")
    save_figure(figure, output / "iterations_degree_refinement")


def plot_speedup_heatmap(rows: list[dict[str, str]], output: Path) -> None:
    by_label: dict[str, dict[str, float]] = defaultdict(dict)
    metadata: dict[str, tuple[int, int]] = {}
    for row in rows:
        label = row["benchmark_label"]
        if "_idw" not in label and "reference" not in label:
            continue
        by_label[label][neural_label(row["method"])] = float(row["iterations"])
        metadata[label] = case_key(row)

    degrees = sorted({value[0] for value in metadata.values()})
    refinements = sorted({value[1] for value in metadata.values()})
    values = np.full((len(degrees), len(refinements)), np.nan)
    for label, methods in by_label.items():
        if "neural" in methods and "none" in methods:
            degree, refinement = metadata[label]
            values[degrees.index(degree), refinements.index(refinement)] = (
                methods["none"] / methods["neural"]
            )

    figure, axis = plt.subplots(figsize=(6.1, 3.9))
    image = axis.imshow(values, cmap="YlGnBu", vmin=0.8, vmax=max(1.6, np.nanmax(values)))
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isfinite(values[i, j]):
                text_color = "white" if values[i, j] > 1.55 else "#222222"
                axis.text(
                    j, i, f"{values[i, j]:.2f}×", ha="center", va="center",
                    color=text_color,
                )
    axis.set_xticks(range(len(refinements)), [str(value) for value in refinements])
    axis.set_yticks(range(len(degrees)), [str(value) for value in degrees])
    axis.set_xlabel("refinement r")
    axis.set_ylabel("degree p")
    axis.set_title("Iteration gain: unpreconditioned / projected neural")
    figure.colorbar(image, ax=axis, label="gain")
    save_figure(figure, output / "projected_neural_gain_heatmap")


def plot_ablation(rows: list[dict[str, str]], output: Path) -> None:
    variants = [
        ("ε only", "p2_r3_epsilon", "epsilon"),
        ("nearest + Jacobi", "p2_r3_nearest", "nearest"),
        ("IDW + Jacobi", "p2_r3_idw", "idw"),
    ]
    values = []
    for _, token, _ in variants:
        candidate = next(
            row for row in rows
            if token in row["benchmark_label"] and row["method"].startswith("neural")
        )
        values.append(float(candidate["iterations"]))
    none = next(
        float(row["iterations"])
        for row in rows
        if "p2_r3_idw" in row["benchmark_label"] and row["method"] == "none"
    )

    figure, axis = plt.subplots(figsize=(6.6, 4.2))
    bars = axis.bar(
        [name for name, _, _ in variants], values,
        color=[COLORS[color] for _, _, color in variants], edgecolor="white",
    )
    axis.axhline(none, color=COLORS["none"], linestyle="--", label=f"none ({none:.0f})")
    axis.bar_label(bars, fmt="%.0f", padding=3)
    axis.set_ylabel("PCG iterations")
    axis.set_title("Transfer ablation at p=2, r=3")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    save_figure(figure, output / "transfer_ablation_p2_r3")


def plot_timings(rows: list[dict[str, str]], output: Path) -> None:
    preferred = {
        (2, 2): "reference",
        (2, 3): "p2_r3_idw",
        (2, 4): "p2_r4_idw",
        (3, 2): "p3_r2_idw",
        (3, 3): "p3_r3_idw",
        (4, 2): "p4_r2_idw",
    }
    selected = [
        row for row in rows
        if preferred.get(case_key(row), "") in row["benchmark_label"]
        and preferred.get(case_key(row), "")
    ]
    cases = sorted({case_key(row) for row in selected}, key=lambda item: (item[1], item[0]))
    labels = [f"p={degree}\nr={refinement}" for degree, refinement in cases]
    methods = ["neural", "scaled Dirichlet", "none"]
    width = 0.24
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    for method_index, method in enumerate(methods):
        solve_values, apply_values = [], []
        for case in cases:
            row = next(
                item for item in selected
                if case_key(item) == case and neural_label(item["method"]) == method
            )
            solve_values.append(float(row["solve_mean_s"]))
            apply_values.append(1e6 * float(row["apply_mean_s"]))
        positions = np.arange(len(cases)) + (method_index - 1) * width
        axes[0].bar(positions, solve_values, width, label=method, color=COLORS[method])
        axes[1].bar(positions, apply_values, width, label=method, color=COLORS[method])

    for axis, ylabel in zip(axes, ["solve mean [s]", "preconditioner apply [µs]"], strict=True):
        axis.set_yscale("log")
        axis.set_xticks(np.arange(len(cases)), labels)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25, which="both")
    axes[0].set_title("End-to-end PCG solve")
    axes[1].set_title("One preconditioner application")
    axes[0].legend(frameon=False, fontsize=9)
    figure.suptitle("Timing comparison (one CPU thread)")
    figure.tight_layout()
    save_figure(figure, output / "timing_degree_refinement")


def fine_sweep_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    preferred = {
        (2, 3): "fine_reference",
        (3, 3): "fine_p3_r3_idw",
        (4, 3): "fine_p4_r3_idw",
        (2, 4): "fine_p2_r4_idw",
        (3, 4): "fine_p3_r4_idw",
        (2, 5): "fine_p2_r5_idw",
    }
    return [
        row for row in rows
        if preferred.get(case_key(row), "")
        and preferred[case_key(row)] in row["benchmark_label"]
    ]


def plot_fine_iterations(rows: list[dict[str, str]], output: Path) -> None:
    selected = fine_sweep_rows(rows)
    cases = sorted({case_key(row) for row in selected}, key=lambda item: (item[1], item[0]))
    labels = [f"p={degree}\nr={refinement}" for degree, refinement in cases]
    methods = [("neural", "fine neural"), ("scaled Dirichlet", "scaled Dirichlet"),
               ("none", "none")]
    width = 0.24

    figure, axis = plt.subplots(figsize=(9.4, 4.8))
    for method_index, (method, legend) in enumerate(methods):
        values = []
        for case in cases:
            candidate = next(
                row for row in selected
                if case_key(row) == case and neural_label(row["method"]) == method
            )
            values.append(float(candidate["iterations"]))
        positions = np.arange(len(cases)) + (method_index - 1) * width
        bars = axis.bar(
            positions, values, width, label=legend,
            color=COLORS[method], edgecolor="white", linewidth=0.7,
        )
        axis.bar_label(bars, fmt="%.0f", padding=2, fontsize=8)

    axis.set_xticks(np.arange(len(cases)), labels)
    axis.set_ylabel("PCG iterations to $10^{-8}$")
    axis.set_title("Discretization transfer from one model trained at p=2, r=3")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=3, loc="upper left")
    save_figure(figure, output / "fine_iterations_degree_refinement")


def plot_fine_timings(rows: list[dict[str, str]], output: Path) -> None:
    selected = fine_sweep_rows(rows)
    cases = sorted({case_key(row) for row in selected}, key=lambda item: (item[1], item[0]))
    labels = [f"p={degree}\nr={refinement}" for degree, refinement in cases]
    methods = [("neural", "fine neural"), ("scaled Dirichlet", "scaled Dirichlet"),
               ("none", "none")]
    width = 0.24
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    for method_index, (method, legend) in enumerate(methods):
        solve_values, apply_values = [], []
        for case in cases:
            row = next(
                item for item in selected
                if case_key(item) == case and neural_label(item["method"]) == method
            )
            solve_values.append(float(row["solve_mean_s"]))
            apply_values.append(1e6 * float(row["apply_mean_s"]))
        positions = np.arange(len(cases)) + (method_index - 1) * width
        axes[0].bar(positions, solve_values, width, label=legend, color=COLORS[method])
        axes[1].bar(positions, apply_values, width, label=legend, color=COLORS[method])

    for axis, ylabel in zip(axes, ["solve mean [s]", "preconditioner apply [µs]"], strict=True):
        axis.set_yscale("log")
        axis.set_xticks(np.arange(len(cases)), labels)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25, which="both")
    axes[0].set_title("Total PCG solve (setup excluded)")
    axes[1].set_title("One preconditioner application")
    axes[0].legend(frameon=False, fontsize=9)
    figure.suptitle("Fine-model timing comparison (one CPU thread)")
    figure.tight_layout()
    save_figure(figure, output / "fine_timing_degree_refinement")


def write_fine_summary(rows: list[dict[str, str]], run_dir: Path) -> None:
    selected = fine_sweep_rows(rows)
    lines = [
        "# Fine-model degree/refinement transfer",
        "",
        "The neural checkpoint is trained at (p,r)=(2,3); all other neural rows use IDW projection with a stiffness-Jacobi complement.",
        "",
        "| p | r | method | solve [s] | iterations | condition estimate |",
        "|---:|---:|---|---:|---:|---:|",
    ]
    for row in selected:
        lines.append(
            f"| {int(row['degree'])} | {int(row['refinements'])} | {row['method']} "
            f"| {float(row['solve_mean_s']):.6g} | {int(float(row['iterations']))} "
            f"| {float(row['condition_estimate']):.5g} |"
        )
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_convergence(run_dir: Path, output: Path) -> None:
    tokens = ["reference", "p2_r3_idw", "p2_r4_idw", "p3_r3_idw"]
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 7.0), sharey=True)
    for axis, token in zip(axes.flat, tokens, strict=True):
        path = next(run_dir.glob(f"*__{token}__convergence.csv"))
        rows = read_csv(path)
        grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for row in rows:
            grouped[neural_label(row["method"])].append(
                (int(row["iteration"]), float(row["residual"]))
            )
        for method in ["neural", "scaled Dirichlet", "none"]:
            points = grouped[method]
            initial = max(points[0][1], np.finfo(float).tiny)
            axis.semilogy(
                [item[0] for item in points],
                [max(item[1] / initial, np.finfo(float).tiny) for item in points],
                label=method, color=COLORS[method], linewidth=2,
            )
        first = rows[0]
        axis.set_title(f"p={first['degree']}, r={first['refinements']}")
        axis.set_xlabel("iteration")
        axis.grid(alpha=0.25, which="both")
    axes[0, 0].set_ylabel("relative residual")
    axes[1, 0].set_ylabel("relative residual")
    axes[0, 0].legend(frameon=False)
    figure.suptitle("PCG convergence histories", y=1.01)
    figure.tight_layout()
    save_figure(figure, output / "convergence_histories")


def plot_retraining_comparison(run_dir: Path, output: Path) -> None:
    path = run_dir / "retraining_comparison.csv"
    if not path.exists():
        return
    rows = read_csv(path)
    labels = [row["label"] for row in rows]
    iterations = [float(row["iterations"]) for row in rows]
    colors = [COLORS.get(row["color"], COLORS["none"]) for row in rows]
    figure, axis = plt.subplots(figsize=(8.0, 4.4))
    bars = axis.bar(labels, iterations, color=colors, edgecolor="white")
    axis.bar_label(bars, fmt="%.0f", padding=3)
    axis.set_ylabel("PCG iterations")
    axis.set_title("Projection without retraining vs fine-grid retraining (p=2, r=3)")
    axis.grid(axis="y", alpha=0.25)
    axis.tick_params(axis="x", rotation=12)
    for tick in axis.get_xticklabels():
        tick.set_ha("right")
    save_figure(figure, output / "retraining_vs_projection_p2_r3")


def plot_retraining_convergence(run_dir: Path, output: Path) -> None:
    coarse_paths = list(run_dir.glob("*__p2_r3_idw__convergence.csv"))
    stage_paths = [
        run_dir / f"retrain_epoch{epochs}_convergence.csv"
        for epochs in (15, 65, 165)
    ]
    if not coarse_paths or not all(path.exists() for path in stage_paths):
        return

    coarse_rows = read_csv(coarse_paths[0])
    series = [
        ("unpreconditioned", coarse_rows, "none", COLORS["none"], ":"),
        ("coarse projector + Jacobi", coarse_rows, "neural projected idw",
         COLORS["idw"], "--"),
        ("fine retrain, 15 epochs", read_csv(stage_paths[0]), "neural native",
         "#E7A5C9", "-."),
        ("fine retrain, 65 epochs", read_csv(stage_paths[1]), "neural native",
         COLORS["nearest"], "-."),
        ("fine retrain, 165 epochs", read_csv(stage_paths[2]), "neural native",
         COLORS["retrained"], "-"),
        ("exact scaled Dirichlet", coarse_rows, "scaled Dirichlet",
         COLORS["scaled Dirichlet"], "-"),
    ]
    figure, axis = plt.subplots(figsize=(7.7, 4.8))
    for label, rows, method, color, linestyle in series:
        points = [row for row in rows if row["method"] == method]
        initial = max(float(points[0]["residual"]), np.finfo(float).tiny)
        axis.semilogy(
            [int(row["iteration"]) for row in points],
            [max(float(row["residual"]) / initial, np.finfo(float).tiny)
             for row in points],
            label=label, color=color, linestyle=linestyle, linewidth=2,
        )
    axis.set_xlabel("PCG iteration")
    axis.set_ylabel("relative residual")
    axis.set_title("Fine-grid learning curve in solver convergence (p=2, r=3)")
    axis.grid(alpha=0.25, which="both")
    axis.legend(frameon=False, fontsize=8.5, ncol=2)
    save_figure(figure, output / "retraining_convergence_p2_r3")


def plot_retraining_history(run_dir: Path, output: Path) -> None:
    path = run_dir / "retraining_history.csv"
    if not path.exists():
        return
    rows = read_csv(path)
    epochs = [int(row["cumulative_epochs"]) for row in rows]
    losses = [float(row["test_loss"]) for row in rows]
    iterations = [int(row["iterations"]) for row in rows]

    figure, loss_axis = plt.subplots(figsize=(7.0, 4.4))
    iteration_axis = loss_axis.twinx()
    loss_axis.semilogy(
        epochs, losses, marker="o", markersize=7, linewidth=2.5,
        color=COLORS["epsilon"], label="held-out probe loss",
    )
    iteration_axis.plot(
        epochs, iterations, marker="s", markersize=7, linewidth=2.5,
        color=COLORS["retrained"], label="PCG iterations",
    )
    for epoch, loss, count in zip(epochs, losses, iterations, strict=True):
        loss_axis.annotate(f"{loss:.3g}", (epoch, loss), xytext=(0, 8),
                           textcoords="offset points", ha="center", fontsize=8)
        iteration_axis.annotate(str(count), (epoch, count), xytext=(0, -16),
                                textcoords="offset points", ha="center", fontsize=9)
    loss_axis.set_xlabel("cumulative training epochs")
    loss_axis.set_ylabel("held-out relative operator loss", color=COLORS["epsilon"])
    iteration_axis.set_ylabel("PCG iterations", color=COLORS["retrained"])
    loss_axis.tick_params(axis="y", colors=COLORS["epsilon"])
    iteration_axis.tick_params(axis="y", colors=COLORS["retrained"])
    loss_axis.grid(alpha=0.25, which="both")
    loss_axis.set_title("Fine-grid retraining improves the p=2, r=3 solver")
    handles = loss_axis.get_lines() + iteration_axis.get_lines()
    loss_axis.legend(handles, [line.get_label() for line in handles],
                     frameon=False, loc="upper right")
    figure.tight_layout()
    save_figure(figure, output / "fine_retraining_learning_curve")


def plot_spectral_comparison(run_dir: Path, output: Path) -> None:
    coarse_path = run_dir / "projected_coarse_p2r3_spectral.csv"
    fine_path = run_dir / "retrain_epoch165_spectral.csv"
    if not coarse_path.exists() or not fine_path.exists():
        return
    coarse = read_csv(coarse_path)
    fine = read_csv(fine_path)
    figure, axes = plt.subplots(1, 2, figsize=(10.3, 4.2), sharex=True)
    configurations = [
        ("coarse projector + Jacobi", coarse, COLORS["idw"], "o"),
        ("fine retrain, 165 epochs", fine, COLORS["retrained"], "s"),
    ]
    for label, rows, color, marker in configurations:
        patches = [int(row["patch"]) for row in rows]
        axes[0].plot(
            patches, [float(row["relative_frobenius_error"]) for row in rows],
            label=label, color=color, marker=marker, linewidth=1.8, markersize=4,
        )
        axes[1].semilogy(
            patches, [float(row["equivalence_condition"]) for row in rows],
            label=label, color=color, marker=marker, linewidth=1.8, markersize=4,
        )
    skeleton96 = [
        int(row["patch"]) for row in coarse if int(row["skeleton_dofs"]) == 96
    ]
    for axis in axes:
        for patch in skeleton96:
            axis.axvspan(patch - 0.45, patch + 0.45, color="#BBBBBB", alpha=0.12)
        axis.set_xlabel("patch index")
        axis.set_xticks(range(0, len(coarse), 2))
        axis.grid(alpha=0.25, which="both")
    axes[0].set_ylabel("relative Frobenius error")
    axes[1].set_ylabel("spectral-equivalence condition")
    axes[0].set_title("Operator error")
    axes[1].set_title("Spectral distortion")
    axes[0].legend(frameon=False, fontsize=8.5)
    figure.suptitle("Patchwise neural Schur fidelity at p=2, r=3 (gray: 96 interface DOFs)")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    save_figure(figure, output / "spectral_projection_vs_retraining_p2_r3")


def write_summary(rows: list[dict[str, str]], run_dir: Path) -> None:
    lines = [
        "# Neural discretization-transfer study",
        "",
        "| case | method | iterations | solve [s] | apply [µs] |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["method"] == "scaled Dirichlet" and "_idw" not in row["benchmark_label"]:
            continue
        lines.append(
            f"| {row['benchmark_label']} | {row['method']} | {int(float(row['iterations']))} "
            f"| {float(row['solve_mean_s']):.4g} | {1e6 * float(row['apply_mean_s']):.4g} |"
        )
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = [item["case"] for item in manifest.get("failures", []) if item.get("expected")]
        if expected:
            lines.extend([
                "",
                "Expected fixed-capacity failures: " + ", ".join(expected) + ".",
            ])
    retraining_path = run_dir / "retraining_comparison.csv"
    if retraining_path.exists():
        lines.extend([
            "",
            "## Projection versus fine-grid retraining at p=2, r=3",
            "",
            "| strategy | iterations |",
            "|---|---:|",
        ])
        for row in read_csv(retraining_path):
            lines.append(f"| {row['label']} | {int(float(row['iterations']))} |")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    rows = read_csv(run_dir / "benchmark.csv")
    output = run_dir / "figures"
    output.mkdir(exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("profile") == "fine-discretization":
            plot_fine_iterations(rows, output)
            plot_fine_timings(rows, output)
            write_fine_summary(rows, run_dir)
            print(f"Wrote fine-model figures and summary to {run_dir}")
            return
    plot_iterations(rows, output)
    plot_speedup_heatmap(rows, output)
    plot_ablation(rows, output)
    plot_timings(rows, output)
    plot_convergence(run_dir, output)
    plot_retraining_comparison(run_dir, output)
    plot_retraining_convergence(run_dir, output)
    plot_retraining_history(run_dir, output)
    plot_spectral_comparison(run_dir, output)
    write_summary(rows, run_dir)
    print(f"Wrote figures and summary to {run_dir}")


if __name__ == "__main__":
    main()
