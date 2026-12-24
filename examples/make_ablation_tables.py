#!/usr/bin/env python3
"""Aggregate the technique ablation into summary CSV and LaTeX tables.

Reads the per-run benchmark CSVs produced by ``run_ablation_study.py`` and
emits, per reference problem, one table over the eight (calibration,
correction) combinations of each of the three model generations, plus the
classical reference rows.
"""
from __future__ import annotations

import csv
import itertools
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "latex_experiments/neural_results/ablation_20260903"
TABLES = REPO / "latex_resume/journal_results_dominance/tables"

GENERATION = {
    "G1": r"\textsf{A}",
    "G2": r"\textsf{B}",
    "G3": r"\textsf{C}",
}
PROBLEMS = {"yeti": (384, 118), "teapot": (256, 79)}


def load() -> tuple[dict, dict, dict]:
    neural: dict = {}
    classical: dict = {}
    onnx_load: dict = {}
    for path in sorted(RESULTS.glob("raw/*.csv")):
        domain, gen, local, glob_ = path.stem.split("_")
        key = (domain, gen, int(local[1:]), glob_[1:])
        for row in csv.DictReader(path.open()):
            record = (
                float(row["prec_setup_s"]),
                1e3 * float(row["solve_mean_s"]),
                int(row["iterations"]),
                float(row["condition_estimate"]),
                row["converged"] == "1",
            )
            method = row["method"]
            if method.startswith("neural"):
                neural[key] = record
            elif method == "scaled Dirichlet":
                classical.setdefault((domain, "sD"), record)
            elif method == "none":
                classical.setdefault((domain, "none"), record)
            elif method.startswith("scaled Dirichlet + global"):
                variant = "sD+Gx" if glob_[1:] == "exact" else "sD+G"
                classical.setdefault((domain, variant), record)
    for path in sorted(RESULTS.glob("logs/*.log")):
        domain, gen, local, glob_ = path.stem.split("_")
        text = path.read_text(errors="replace")
        match = re.search(r"Load ONNX model.*?done \(([0-9.]+) s\)", text, re.S)
        onnx_load[(domain, gen, int(local[1:]), glob_[1:])] = (
            float(match.group(1)) if match else 0.0
        )
    return neural, classical, onnx_load


def write_summary(neural, classical, onnx_load) -> None:
    out = RESULTS / "summary.csv"
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "domain", "generation", "local_rank", "global_correction",
            "iterations", "condition_estimate", "solve_ms",
            "setup_s", "onnx_load_s", "setup_without_load_s", "converged",
        ])
        for domain in PROBLEMS:
            for gen, local, glob_ in itertools.product(
                ("G1", "G2", "G3"), (0, 4), ("off", "on", "exact")
            ):
                key = (domain, gen, local, glob_)
                if key not in neural:
                    continue
                setup, solve, iters, cond, ok = neural[key]
                load = onnx_load.get(key, 0.0)
                writer.writerow([
                    domain, gen, local, glob_, iters, f"{cond:.4f}",
                    f"{solve:.4f}", f"{setup:.5f}", f"{load:.5f}",
                    f"{setup - load:.5f}", int(ok),
                ])
            for name in ("none", "sD", "sD+G", "sD+Gx"):
                if (domain, name) not in classical:
                    continue
                setup, solve, iters, cond, ok = classical[(domain, name)]
                writer.writerow([
                    domain, name, "", "", iters, f"{cond:.4f}",
                    f"{solve:.4f}", f"{setup:.5f}", "0.00000",
                    f"{setup:.5f}", int(ok),
                ])
    print(f"wrote {out}")


def write_table(domain, neural, classical, onnx_load) -> None:
    lam, rank = PROBLEMS[domain]
    lines = [
        r"\begin{tabular}{lccrrrr}",
        r"\toprule",
        r"Generation & Calib. & Corr. & iterations & $\kappa$ "
        r"& $T_{\rm solve}$ [ms] & $T_{\rm setup}$ [s] \\",
        r"\midrule",
    ]
    for gen in ("G1", "G2", "G3"):
        for local, glob_ in itertools.product((0, 4), ("off", "on", "exact")):
            key = (domain, gen, local, glob_)
            if key not in neural:
                continue
            setup, solve, iters, cond, _ = neural[key]
            load = onnx_load.get(key, 0.0)
            correction = {"off": "no", "on": "yes",
                          "exact": "yes (dense)"}[glob_]
            lines.append(
                f"{GENERATION[gen]} & "
                f"{'yes' if local else 'no'} & {correction} & "
                f"{iters} & {cond:.2f} & {solve:.3f} & "
                f"{setup:.3f} ({setup - load:.3f}) \\\\"
            )
        lines.append(r"\addlinespace")
    lines.append(r"\midrule")
    for name, label in (
        ("none", "Unpreconditioned"),
        ("sD", "IETI-DP"),
        ("sD+G", "IETI-DP + same correction, matrix-free"),
        ("sD+Gx", "IETI-DP + same correction, dense Ritz"),
    ):
        if (domain, name) not in classical:
            continue
        setup, solve, iters, cond, _ = classical[(domain, name)]
        lines.append(
            f"\\multicolumn{{3}}{{l}}{{{label}}} & {iters} & {cond:.2f} & "
            f"{solve:.3f} & {setup:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    out = TABLES / f"{domain}_ablation_table.tex"
    out.write_text("\n".join(lines))
    print(f"wrote {out}")


def main() -> None:
    neural, classical, onnx_load = load()
    write_summary(neural, classical, onnx_load)
    for domain in PROBLEMS:
        write_table(domain, neural, classical, onnx_load)


if __name__ == "__main__":
    main()
