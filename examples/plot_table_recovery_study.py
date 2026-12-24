#!/usr/bin/env python3
"""Generate the audited Table 3/5 paper artifacts from summary CSV files."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[1]
RESULTS = (
    REPO
    / "latex_experiments/neural_results/table_recovery_20260723"
    / "final_auto_cuda_50"
)
TABLES = REPO / "latex_final/journal_results/tables"


def read_summary(directory: Path) -> list[dict[str, str]]:
    with (directory / "summary.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        return list(csv.DictReader(stream))


def plot_geometry_ratios(rows: list[dict[str, str]]) -> None:
    labels = (
        ("geometry_yeti_in", "Yeti"),
        ("geometry_teapot_in", "Teapot\n(held out)"),
        ("geometry_lake_k4_in", "Lake\n$K=4$"),
        ("geometry_square_k4_in", "Square\n$K=4$"),
        ("geometry_ldomain_k3_out", "L-domain\n$K=3$"),
        ("geometry_ldomain_k12_out", "L-domain\n$K=12$"),
    )
    methods = (
        ("neural", "Neural IETI-DP", "#CC79A7"),
        (
            "classical_same_correction",
            "IETI-DP + same correction",
            "#0072B2",
        ),
    )
    by_key = {
        (row["case"], row["method"]): row for row in rows
    }
    x = np.arange(len(labels), dtype=float)
    width = 0.36
    figure, axes = plt.subplots(
        1, 2, figsize=(11.0, 4.0), constrained_layout=True
    )
    for method_index, (method, name, color) in enumerate(methods):
        time_ratios = []
        iteration_ratios = []
        for case, _label in labels:
            standard = by_key[(case, "standard_ieti_dp")]
            candidate = by_key[(case, method)]
            time_ratios.append(
                float(candidate["solve_mean_s"])
                / float(standard["solve_mean_s"])
            )
            iteration_ratios.append(
                int(candidate["iterations"])
                / int(standard["iterations"])
            )
        offset = (method_index - 0.5) * width
        axes[0].bar(
            x + offset, time_ratios, width, label=name, color=color
        )
        axes[1].bar(
            x + offset, iteration_ratios, width, label=name, color=color
        )

    for axis, ylabel in zip(
        axes,
        (
            r"$T_{\rm solve}/T_{\rm IETI}$",
            r"iterations / IETI-DP iterations",
        ),
        strict=True,
    ):
        axis.axhline(1.0, color="#333333", linewidth=1.2)
        axis.set_xticks(x)
        axis.set_xticklabels([label for _case, label in labels])
        axis.set_ylabel(ylabel)
        axis.set_ylim(0.0, 1.08)
        axis.grid(True, axis="y", alpha=0.25)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        legend_labels,
        loc="outside lower center",
        ncol=2,
    )
    output = RESULTS / "figures"
    output.mkdir(parents=True, exist_ok=True)
    stem = output / "geometry_recovery_ratios"
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(
        stem.with_suffix(".png"), dpi=220, bbox_inches="tight"
    )
    plt.close(figure)


def solve_ms(row: dict[str, str]) -> float:
    return 1000.0 * float(row["solve_mean_s"])


def format_ms(value: float) -> str:
    return f"{value:.3f}" if value >= 0.1 else f"{value:.4f}"


def write_projection_table(rows: list[dict[str, str]]) -> None:
    labels = (
        ("projection_p2r3", "(2,3)"),
        ("projection_p3r2", "(3,2)"),
        ("projection_p4r2", "(4,2)"),
    )
    methods = (
        ("standard_ieti_dp", "IETI-DP"),
        ("neural", "neural IETI-DP, target-grid model"),
        (
            "classical_same_correction",
            "IETI-DP + same correction",
        ),
    )
    by_key = {(row["case"], row["method"]): row for row in rows}
    lines = [
        r"\begin{tabular}{clrr}",
        r"\toprule",
        (
            r"target $(p,r)$ & preconditioner & "
            r"$T_{\rm solve}$ [ms] & iterations \\"
        ),
        r"\midrule",
    ]
    for case_index, (case, display) in enumerate(labels):
        for method_index, (method, method_name) in enumerate(methods):
            row = by_key[(case, method)]
            prefix = display if method_index == 0 else ""
            lines.append(
                f"{prefix} & {method_name} & "
                f"{solve_ms(row):.3f} & {int(row['iterations'])} "
                + r"\\"
            )
        if case_index + 1 < len(labels):
            lines.append(r"\addlinespace")
    lines.extend((r"\bottomrule", r"\end{tabular}", ""))
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "projection_table.tex").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def write_geometry_table(rows: list[dict[str, str]]) -> None:
    labels = (
        ("geometry_yeti_in", "Yeti", "included"),
        ("geometry_teapot_in", "Teapot", "held out"),
        ("geometry_lake_k4_in", r"Lake, $K=4$", "included"),
        ("geometry_square_k4_in", r"Square, $K=4$", "included"),
        ("geometry_ldomain_k3_out", r"L-domain, $K=3$", "included"),
        ("geometry_ldomain_k12_out", r"L-domain, $K=12$", "included"),
    )
    methods = (
        ("standard_ieti_dp", "IETI-DP"),
        ("neural", "neural IETI-DP"),
        (
            "classical_same_correction",
            "IETI-DP + same correction",
        ),
    )
    by_key = {(row["case"], row["method"]): row for row in rows}
    lines = [
        r"\begin{tabular}{lllrr}",
        r"\toprule",
        (
            r"test geometry & offline training & preconditioner"
            "\n"
            r"& $T_{\rm solve}$ [ms] & iterations \\"
        ),
        r"\midrule",
    ]
    for case_index, (case, geometry, training) in enumerate(labels):
        for method_index, (method, method_name) in enumerate(methods):
            row = by_key[(case, method)]
            geometry_cell = geometry if method_index == 0 else ""
            training_cell = training if method_index == 0 else ""
            lines.append(
                f"{geometry_cell} & {training_cell} & {method_name} & "
                f"{format_ms(solve_ms(row))} & "
                f"{int(row['iterations'])} "
                + r"\\"
            )
        if case_index + 1 < len(labels):
            lines.append(r"\addlinespace")
    lines.extend((r"\bottomrule", r"\end{tabular}", ""))
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "geometry_generalization_table.tex").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    geometry_rows = read_summary(RESULTS)
    plot_geometry_ratios(geometry_rows)
    write_projection_table(geometry_rows)
    write_geometry_table(geometry_rows)


if __name__ == "__main__":
    main()
