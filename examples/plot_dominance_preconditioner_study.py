#!/usr/bin/env python3
"""Create paper tables and figures from the frozen dominance artifacts."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO = Path(__file__).resolve().parents[1]
RESULTS = (
    REPO
    / "latex_experiments/neural_results/dominance_20260723"
    / "final_robust_auto_30"
)
OLD_BASELINES = REPO / "latex_final/journal_results/scalability.csv"
RANK_DATA = (
    REPO
    / "latex_experiments/neural_results/dominance_20260723"
    / "rank_ablation/benchmark.csv"
)
INFERENCE_LOGS = (
    REPO
    / "latex_experiments/neural_results/dominance_20260723/inference"
)
OUTPUT = REPO / "latex_final/journal_results_dominance"


METHODS = (
    "Direct (Cholesky)",
    "GMRES + symm. Gauss-Seidel",
    "CG + symm. Gauss-Seidel",
    "IETI-DP",
    "Neural IETI-DP",
)
PLOT_NAMES = {
    "Direct (Cholesky)": "Direct",
    "GMRES + symm. Gauss-Seidel": "GMRES + SGS",
    "CG + symm. Gauss-Seidel": "CG + SGS",
    "IETI-DP": "IETI-DP",
    "Neural IETI-DP": "Neural IETI-DP",
}
COLORS = {
    "Direct (Cholesky)": "#4D4D4D",
    "GMRES + symm. Gauss-Seidel": "#E69F00",
    "CG + symm. Gauss-Seidel": "#56B4E9",
    "IETI-DP": "#009E73",
    "Neural IETI-DP": "#CC79A7",
}
MARKERS = {
    "Direct (Cholesky)": "D",
    "GMRES + symm. Gauss-Seidel": "^",
    "CG + symm. Gauss-Seidel": "s",
    "IETI-DP": "o",
    "Neural IETI-DP": "*",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def new_case_label(row: dict[str, str]) -> str:
    domain = row["domain"]
    split = int(row["split"])
    degree = int(row["degree"])
    refinements = int(row["refinements"])
    if split:
        return f"{domain}_s{split}"
    return f"{domain}_p{degree}r{refinements}"


def build_unified() -> list[dict[str, object]]:
    baseline = read_rows(OLD_BASELINES)
    summary = read_rows(RESULTS / "summary.csv")
    new_by_case = {}
    for row in summary:
        new_by_case[(row["case"], row["method"])] = row

    unified: list[dict[str, object]] = []
    for row in baseline:
        if row["method"] not in METHODS[:3]:
            continue
        unified.append(dict(row))

    metadata_by_old_case: dict[str, dict[str, str]] = {}
    for row in baseline:
        metadata_by_old_case.setdefault(row["case"], row)
    for old_case, metadata in metadata_by_old_case.items():
        label = new_case_label(metadata)
        for source_method, method in (
            ("standard_ieti_dp", "IETI-DP"),
            ("neural", "Neural IETI-DP"),
        ):
            row = new_by_case[(label, source_method)]
            unified.append(
                {
                    "method": method,
                    "setup_s": row["setup_s"],
                    "solve_s": row["solve_mean_s"],
                    "solve_std_s": row["solve_std_s"],
                    "iterations": row["iterations"],
                    "converged": row["converged"],
                    "source": "dominance_20260723",
                    "case": old_case,
                    "domain": metadata["domain"],
                    "sweep": metadata["sweep"],
                    "value": metadata["value"],
                    "geometry": metadata["geometry"],
                    "degree": metadata["degree"],
                    "refinements": metadata["refinements"],
                    "split": metadata["split"],
                    "dofs": metadata["dofs"],
                    "patches": row["patches"],
                    "lagrange_dofs": row["lagrange_dofs"],
                    "correction_rank": (
                        row["accepted_global_rank"]
                        if source_method == "neural" else ""
                    ),
                    "correction_power": "10" if source_method == "neural" else "",
                }
            )
    fieldnames = list(unified[0])
    path = OUTPUT / "scalability.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(unified)
    return unified


def select_sweep(
    rows: list[dict[str, object]], domain: str, sweep: str
) -> list[dict[str, object]]:
    unique: dict[tuple[int, str], dict[str, object]] = {}
    for row in rows:
        if row["domain"] == domain and row["sweep"] == sweep:
            unique[(int(row["value"]), str(row["method"]))] = row
    return list(unique.values())


def plot_scalability(rows: list[dict[str, object]]) -> None:
    for domain in ("yeti", "teapot"):
        for sweep in ("refinement", "degree", "patches"):
            selected = select_sweep(rows, domain, sweep)
            figure, axes = plt.subplots(
                1, 2, figsize=(10.4, 4.0), constrained_layout=True
            )
            for method in METHODS:
                method_rows = sorted(
                    (
                        row for row in selected
                        if row["method"] == method
                    ),
                    key=lambda row: int(row["value"]),
                )
                x = [
                    int(row["patches"])
                    if sweep == "patches" else int(row["value"])
                    for row in method_rows
                ]
                axes[0].plot(
                    x,
                    [1.0e3 * float(row["solve_s"]) for row in method_rows],
                    label=PLOT_NAMES[method],
                    color=COLORS[method],
                    marker=MARKERS[method],
                    linewidth=2.0,
                    markersize=7,
                )
                if method != "Direct (Cholesky)":
                    axes[1].plot(
                        x,
                        [int(row["iterations"]) for row in method_rows],
                        label=PLOT_NAMES[method],
                        color=COLORS[method],
                        marker=MARKERS[method],
                        linewidth=2.0,
                        markersize=7,
                    )
            xlabel = {
                "refinement": "refinement level $r$",
                "degree": "spline degree $p$",
                "patches": "number of patches $K$",
            }[sweep]
            axes[0].set(xlabel=xlabel, ylabel="solve-only time [ms]")
            axes[1].set(xlabel=xlabel, ylabel="iterations")
            axes[0].set_yscale("log")
            axes[1].set_yscale("log")
            if sweep == "patches":
                axes[0].set_xscale("log", base=4)
                axes[1].set_xscale("log", base=4)
                patch_counts = sorted(
                    {int(row["patches"]) for row in selected}
                )
                for axis in axes:
                    axis.set_xticks(patch_counts)
                    axis.set_xticklabels(
                        [str(value) for value in patch_counts]
                    )
            for axis in axes:
                axis.grid(True, which="both", alpha=0.25)
            handles, labels = axes[0].get_legend_handles_labels()
            figure.legend(
                handles, labels, loc="outside lower center", ncol=5
            )
            stem = OUTPUT / "figures" / f"{domain}_{sweep}_scalability"
            figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
            figure.savefig(
                stem.with_suffix(".png"), dpi=220, bbox_inches="tight"
            )
            plt.close(figure)


def plot_convergence() -> None:
    figure, axes = plt.subplots(
        1, 2, figsize=(9.8, 3.9), constrained_layout=True
    )
    for axis, domain in zip(axes, ("yeti", "teapot"), strict=True):
        rows = read_rows(RESULTS / "convergence" / f"{domain}_p2r2.csv")
        methods: dict[str, list[dict[str, str]]] = {}
        for row in rows:
            methods.setdefault(row["method"], []).append(row)
        curves = [
            (
                next(name for name in methods if name.startswith("neural")),
                "Neural IETI-DP",
                COLORS["Neural IETI-DP"],
                2.4,
            ),
            (
                "scaled Dirichlet",
                "IETI-DP",
                COLORS["IETI-DP"],
                2.0,
            ),
            ("none", "no preconditioner", "#999999", 1.8),
        ]
        for name, label, color, width in curves:
            values = methods[name]
            initial = float(values[0]["residual"])
            axis.semilogy(
                [int(row["iteration"]) for row in values],
                [float(row["residual"]) / initial for row in values],
                label=label,
                color=color,
                linewidth=width,
            )
        axis.set(
            xlabel="PCG iteration",
            ylabel="relative residual",
            title="Yeti" if domain == "yeti" else "Teapot",
        )
        axis.grid(True, which="both", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3)
    stem = OUTPUT / "figures/reference_convergence"
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_rank_ablation() -> None:
    rows = read_rows(RANK_DATA)
    figure, axes = plt.subplots(
        1, 2, figsize=(9.8, 3.9), constrained_layout=True
    )
    for domain, label, color, marker in (
        ("yeti", "Yeti", "#0072B2", "o"),
        ("teapot", "Teapot", "#D55E00", "s"),
    ):
        selected = []
        for benchmark in dict.fromkeys(
            row["benchmark_label"] for row in rows
            if row["benchmark_label"].startswith(domain)
        ):
            neural = next(
                row for row in rows
                if row["benchmark_label"] == benchmark
                and row["method"].startswith("neural")
            )
            selected.append(neural)
        selected.sort(
            key=lambda row: int(row["global_spectral_correction_rank"])
        )
        ranks = [
            int(row["global_spectral_correction_rank"]) for row in selected
        ]
        axes[0].plot(
            ranks,
            [1.0e3 * float(row["solve_mean_s"]) for row in selected],
            label=label,
            color=color,
            marker=marker,
            linewidth=2.0,
        )
        axes[1].plot(
            ranks,
            [int(row["iterations"]) for row in selected],
            label=label,
            color=color,
            marker=marker,
            linewidth=2.0,
        )
    axes[0].set(xlabel="requested correction rank $q$",
                ylabel="solve-only time [ms]")
    axes[1].set(xlabel="requested correction rank $q$",
                ylabel="iterations")
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend()
    stem = OUTPUT / "figures/rank_ablation"
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(figure)


def latex_method(method: str) -> str:
    return {
        "Direct (Cholesky)": "Direct Cholesky",
        "GMRES + symm. Gauss-Seidel":
            r"GMRES + symmetric Gauss--Seidel",
        "CG + symm. Gauss-Seidel": r"CG + symmetric Gauss--Seidel",
        "IETI-DP": "IETI-DP",
        "Neural IETI-DP": "Neural IETI-DP",
    }[method]


def write_reference_tables(rows: list[dict[str, object]]) -> None:
    for domain in ("yeti", "teapot"):
        selected = select_sweep(rows, domain, "refinement")
        reference = {
            str(row["method"]): row for row in selected
            if int(row["value"]) == 2
        }
        lines = [
            r"\begin{tabular}{lrr}",
            r"\toprule",
            r"Method & $T_{\rm solve}$ [ms] & iterations \\",
            r"\midrule",
        ]
        for method in METHODS:
            row = reference[method]
            iterations = (
                "--" if method == "Direct (Cholesky)"
                else str(row["iterations"])
            )
            lines.append(
                f"{latex_method(method)} & "
                f"{1.0e3 * float(row['solve_s']):.3f} & "
                f"{iterations} \\\\"
            )
        lines.extend((r"\bottomrule", r"\end{tabular}"))
        (
            OUTPUT / "tables" / f"{domain}_reference_table.tex"
        ).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_dominance_table() -> None:
    rows = read_rows(RESULTS / "summary.csv")
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"geometry & case & $\Lambda$ & IETI-DP & IETI-DP + same correction"
        r" & neural IETI-DP \\",
        r"\midrule",
    ]
    case_names = {
        "p2r1": r"$(p,r)=(2,1)$",
        "p2r2": r"$(p,r)=(2,2)$",
        "p2r3": r"$(p,r)=(2,3)$",
        "p1r2": r"$(p,r)=(1,2)$",
        "p3r2": r"$(p,r)=(3,2)$",
        "p4r2": r"$(p,r)=(4,2)$",
        "s1": r"one subdivision",
        "s2": r"two subdivisions",
    }
    for domain in ("yeti", "teapot"):
        domain_rows = [row for row in rows if row["domain"] == domain]
        for index, suffix in enumerate(
            ("p2r1", "p2r2", "p2r3", "p1r2", "p3r2", "p4r2", "s1", "s2")
        ):
            selected = {
                row["method"]: row for row in domain_rows
                if row["case"] == f"{domain}_{suffix}"
            }
            geometry = domain.capitalize() if index == 0 else ""
            cells = []
            for method in (
                "standard_ieti_dp",
                "classical_same_correction",
                "neural",
            ):
                row = selected[method]
                cells.append(
                    f"{1.0e3 * float(row['solve_mean_s']):.3f}/"
                    f"{row['iterations']}"
                )
            lines.append(
                f"{geometry} & {case_names[suffix]} & "
                f"{selected['neural']['lagrange_dofs']} & "
                + " & ".join(cells) + r" \\"
            )
        if domain == "yeti":
            lines.append(r"\addlinespace")
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    (OUTPUT / "tables/dominance_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_inference_table() -> None:
    descriptions = (
        ("cpu_b1", "CPU, batch 1"),
        ("cpu_b64", "CPU, batch 64"),
        ("cuda_b64", "CUDA, batch 64"),
    )
    values = {}
    for stem, _ in descriptions:
        text = (INFERENCE_LOGS / f"{stem}.log").read_text(encoding="utf-8")
        match = re.search(
            r"Cached neural factors for ([0-9]+) patches in "
            r"([0-9.eE+-]+) s",
            text,
        )
        if match is None:
            raise RuntimeError(f"missing inference timing in {stem}")
        values[stem] = (int(match.group(1)), float(match.group(2)))
    reference = values["cpu_b1"][1]
    lines = [
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"execution & inference setup [s] & speedup \\",
        r"\midrule",
    ]
    for stem, description in descriptions:
        patches, elapsed = values[stem]
        if patches != 336:
            raise RuntimeError("inference benchmark must contain 336 patches")
        lines.append(
            f"{description} & {elapsed:.4f} & {reference / elapsed:.2f}"
            r"$\times$ \\"
        )
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    (OUTPUT / "tables/inference_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    with (OUTPUT / "inference.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(("execution", "patches", "inference_setup_s", "speedup"))
        for stem, description in descriptions:
            patches, elapsed = values[stem]
            writer.writerow(
                (description, patches, elapsed, reference / elapsed)
            )


def main() -> None:
    for child in ("figures", "tables"):
        (OUTPUT / child).mkdir(parents=True, exist_ok=True)
    unified = build_unified()
    plot_scalability(unified)
    plot_convergence()
    plot_rank_ablation()
    write_reference_tables(unified)
    write_dominance_table()
    write_inference_table()
    manifest = {
        "created_from": {
            "dominance_summary": str(RESULTS / "summary.csv"),
            "classical_global_baselines": str(OLD_BASELINES),
            "rank_ablation": str(RANK_DATA),
            "inference_logs": str(INFERENCE_LOGS),
        },
        "timing": "solve-only means over 30 serial repetitions",
        "files": sorted(
            str(path.relative_to(OUTPUT))
            for path in OUTPUT.rglob("*") if path.is_file()
        ),
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
