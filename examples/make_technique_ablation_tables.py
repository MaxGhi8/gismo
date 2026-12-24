#!/usr/bin/env python3
"""Aggregate the factorial technique ablation into a summary CSV and the two
reference-table bodies used by the paper.

Reads what ``run_technique_ablation.py benchmark`` produced: one CSV per
neural configuration and one log per classical solver sweep.  Emits, per
reference problem, a single tabular body that carries the classical solver
block and the neural ablation block in one column layout, ordered so that the
number of enabled techniques increases down the table.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = REPO / "latex_experiments/neural_results/technique_ablation_20260904"
TABLES = REPO / "latex_resume/journal_results_dominance/tables"

CELLS = ("L0D0", "L1D0", "L0D1", "L1D1")
LOCAL_RANKS = (0, 4)
GLOBAL_STATES = ("off", "on")

PROBLEM_TITLE = {"yeti": "yeti", "teapot": "teapot"}

CLASSICAL_ROW = re.compile(
    r"^(?P<method>\S.*?)\s{2,}"
    r"(?P<setup>[-\d.eE+]+)\s+"
    r"(?P<solve>[-\d.eE+]+)\s+"
    r"(?P<iters>\d+|-)\s+"
    r"(?P<error>[-\d.eE+]+|-)\s+"
    r"(?P<converged>yes|no)\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Record:
    iterations: int
    condition: float
    solve_ms: float
    setup_s: float          # everything before the first iteration
    load_s: float           # one-off ONNX model load, included in setup_s
    converged: bool
    certified_rank: str = ""

    @property
    def setup_without_load_s(self) -> float:
        return self.setup_s - self.load_s


def onnx_load_seconds(log: Path) -> float:
    if not log.is_file():
        return 0.0
    match = re.search(
        r"Load ONNX model.*?done \(([0-9.]+) s\)",
        log.read_text(errors="replace"), re.S,
    )
    return float(match.group(1)) if match else 0.0


def certified_ranks(log: Path) -> tuple[str, str]:
    """Modes the residual certification actually accepted (classical, neural).

    The adaptive correction rejects any Ritz vector whose generalized-eigen
    residual exceeds the tolerance, so a row can carry the correction and
    still be corrected by nothing at all.
    """
    if not log.is_file():
        return "", ""
    found = re.findall(
        r"Ritz correction rank (\d+)/(\d+)", log.read_text(errors="replace")
    )
    values = [f"{accepted}/{asked}" for accepted, asked in found]
    while len(values) < 2:
        values.append("")
    return values[0], values[1]


def load_neural(results: Path) -> tuple[dict, dict]:
    """Return the neural records and the classical records they also carry."""
    neural: dict[tuple, Record] = {}
    classical: dict[tuple, Record] = {}
    for path in sorted(results.glob("raw/*.csv")):
        problem, cell, local, correction = path.stem.split("_")
        key = (problem, cell, int(local[1:]), correction[1:])
        log = results / "logs" / f"{path.stem}.log"
        load = onnx_load_seconds(log)
        ranks = certified_ranks(log)
        for row in csv.DictReader(path.open()):
            neural_row = row["method"].startswith("neural")
            record = Record(
                int(row["iterations"]),
                float(row["condition_estimate"]),
                1.0e3 * float(row["solve_mean_s"]),
                float(row["common_setup_s"]) + float(row["prec_setup_s"]),
                load if neural_row else 0.0,
                row["converged"] == "1",
                ranks[1] if neural_row else ranks[0],
            )
            method = row["method"]
            if method.startswith("neural"):
                neural[key] = record
            elif method == "scaled Dirichlet":
                classical.setdefault((problem, "sD"), record)
            elif method == "none":
                classical.setdefault((problem, "none"), record)
            elif method.startswith("scaled Dirichlet + global"):
                classical.setdefault((problem, "sD+G"), record)
    return neural, classical


MODELS = REPO / "hypernos/runs/technique_ablation_20260904"


def training_quality() -> dict[str, dict[str, object]]:
    """Final fit of every matched cell, as a convergence indicator.

    The two branches minimize different objectives, so these numbers say
    whether a cell finished training -- they are not a cross-branch ranking.
    """
    quality: dict[str, dict[str, object]] = {}
    for directory in sorted(MODELS.glob("*/")):
        name = directory.name
        errors = directory / "errors.txt"
        manifest = directory / "manifest.json"
        if errors.is_file():
            fields = dict(
                line.split(":", 1)
                for line in errors.read_text().splitlines() if ":" in line
            )
            quality[name] = {
                "objective": "action",
                "train": float(fields["Training loss"]),
                "test": float(fields["Test loss"]),
                "epoch": int(float(fields["Current Epoch"])) + 1,
            }
        elif manifest.is_file():
            document = json.loads(manifest.read_text())
            quality[name] = {
                "objective": "operator",
                "train": document["best_validation_loss"],
                "test": document["test_metrics"]["loss"],
                "epoch": document["best_epoch"],
            }
    return quality


def load_classical_logs(results: Path) -> dict[tuple, dict[str, Record]]:
    """Parse the printed benchmark table of every classical sweep."""
    sweeps: dict[tuple, dict[str, Record]] = {}
    for log in sorted(results.glob("logs/*_classical_r*_t*.log")):
        stem = log.stem
        problem, _, refinements, threads = stem.rsplit("_", 3)
        key = (problem, int(refinements[1:]), int(threads[1:]))
        rows: dict[str, Record] = {}
        inside = False
        for line in log.read_text(errors="replace").splitlines():
            if line.startswith("Method "):
                inside = True
                continue
            if not inside:
                continue
            if line.startswith("====") or not line.strip():
                if rows:
                    break
                continue
            if line.startswith("----"):
                continue
            match = CLASSICAL_ROW.match(line.rstrip())
            if not match:
                continue
            iterations = match.group("iters")
            rows[match.group("method")] = Record(
                -1 if iterations == "-" else int(iterations),
                float("nan"),
                1.0e3 * float(match.group("solve")),
                float(match.group("setup")),
                0.0,
                match.group("converged").lower() == "yes",
            )
        if rows:
            sweeps[key] = rows
    return sweeps


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
def write_summary(results: Path, neural, classical, sweeps) -> None:
    out = results / "summary.csv"
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "problem", "block", "method", "loss", "data", "calibration",
            "correction", "iterations", "condition_estimate", "solve_ms",
            "setup_s", "onnx_load_s", "setup_without_load_s", "converged",
            "certified_rank",
        ])
        for problem in PROBLEM_TITLE:
            for cell, local, correction in itertools.product(
                ("july",) + CELLS, LOCAL_RANKS, GLOBAL_STATES
            ):
                record = neural.get((problem, cell, local, correction))
                if record is None:
                    continue
                loss = "-" if cell == "july" else cell[:2]
                data = "-" if cell == "july" else cell[2:]
                writer.writerow([
                    problem, "neural", cell, loss, data, local, correction,
                    record.iterations, f"{record.condition:.4f}",
                    f"{record.solve_ms:.4f}", f"{record.setup_s:.5f}",
                    f"{record.load_s:.5f}",
                    f"{record.setup_without_load_s:.5f}",
                    int(record.converged), record.certified_rank,
                ])
            for name in ("none", "sD", "sD+G"):
                record = classical.get((problem, name))
                if record is None:
                    continue
                writer.writerow([
                    problem, "ieti", name, "", "", "", "",
                    record.iterations, f"{record.condition:.4f}",
                    f"{record.solve_ms:.4f}", f"{record.setup_s:.5f}",
                    "0.00000", f"{record.setup_s:.5f}",
                    int(record.converged), record.certified_rank,
                ])
            for (sweep_problem, refinements, threads), rows in sorted(
                sweeps.items()
            ):
                if sweep_problem != problem:
                    continue
                for method, record in rows.items():
                    writer.writerow([
                        problem, f"classical_r{refinements}_t{threads}",
                        method, "", "", "", "",
                        record.iterations, "",
                        f"{record.solve_ms:.4f}", f"{record.setup_s:.5f}",
                        "0.00000", f"{record.setup_s:.5f}",
                        int(record.converged), "",
                    ])
    print(f"wrote {out}")


# Package-free markers: the paper preamble carries no pifont.
YES = r"$\bullet$"
NO = r"$\circ$"


def factor_cells(loss: str, data: str, local: int, correction: str) -> str:
    return " & ".join([
        YES if loss == "L1" else NO,
        YES if data == "D1" else NO,
        YES if local else NO,
        YES if correction == "on" else NO,
    ])


def numbers(record: Record, *, with_load: bool) -> str:
    iterations = "---" if record.iterations < 0 else str(record.iterations)
    if not record.converged:
        iterations = r"\emph{n.c.}"
    condition = "---" if record.condition != record.condition else \
        f"{record.condition:.2f}"
    setup = f"{record.setup_s:.3f}"
    if with_load and record.load_s > 0.0:
        setup += f" ({record.setup_without_load_s:.3f})"
    del condition
    return f"{iterations} & {record.solve_ms:.3f} & {setup}"


def write_table(results: Path, problem: str, neural, classical,
                sweeps) -> None:
    """Emit one reference-plus-ablation body in the resume table style.

    Every row comes from the same single-threaded campaign.  The global-system
    rows are measured by the classical benchmark; the IETI-DP rows come from
    the neural binary, which caches the exact local Schur operators densely
    just as it caches the learned ones, and is what the published IETI-DP
    timings were measured with.
    """
    lines = [
        r"\begin{tabular}{lcccc rrr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{technique} & & & \\",
        r"\cmidrule(lr){2-5}",
        r"Method & $L$ & $D$ & $C$ & $G$ & iterations "
        r"& $T_{\rm solve}$ [ms] & $T_{\rm setup}$ [s] \\",
        r"\midrule",
    ]
    serial = sweeps.get((problem, 2, 1), {})
    for method, label in (
        ("Direct (Cholesky)", "Direct Cholesky"),
        ("GMRES + symm. Gauss-Seidel", "GMRES + symmetric Gauss--Seidel"),
        ("CG + symm. Gauss-Seidel", "CG + symmetric Gauss--Seidel"),
    ):
        record = serial.get(method)
        if record is None:
            continue
        lines.append(
            f"{label} & \\multicolumn{{4}}{{c}}{{{NO}}} & "
            f"{numbers(record, with_load=False)} \\\\"
        )
    for name, label, correction in (
        ("sD", "IETI-DP", False),
        ("sD+G", "IETI-DP + same correction", True),
    ):
        record = classical.get((problem, name))
        if record is None:
            continue
        marker = (r"$^{\dagger}$" if correction
                  and record.certified_rank.startswith("0/") else "")
        factors = (f"{NO} & {NO} & {NO} & {YES}" if correction
                   else f"\\multicolumn{{4}}{{c}}{{{NO}}}")
        lines.append(
            f"{label}{marker} & {factors} & "
            f"{numbers(record, with_load=False)} \\\\"
        )

    lines += [
        r"\midrule",
        r"\multicolumn{8}{l}{\itshape Neural IETI-DP as first reported: "
        r"smaller network, sampled-action $\ell_2$ loss} \\",
    ]
    for local, correction in itertools.product(LOCAL_RANKS, GLOBAL_STATES):
        record = neural.get((problem, "july", local, correction))
        if record is None:
            continue
        lines.append(
            "Original checkpoint & " + NO + " & " + NO + " & "
            + (YES if local else NO) + " & "
            + (YES if correction == "on" else NO) + " & "
            f"{numbers(record, with_load=True)} \\\\"
        )

    lines += [
        r"\midrule",
        r"\multicolumn{8}{l}{\itshape Neural IETI-DP, matched network and "
        r"schedule: every technique combination} \\",
    ]
    grid = []
    for cell, local, correction in itertools.product(
        CELLS, LOCAL_RANKS, GLOBAL_STATES
    ):
        record = neural.get((problem, cell, local, correction))
        if record is None:
            continue
        enabled = (cell[:2] == "L1") + (cell[2:] == "D1") + bool(local) \
            + (correction == "on")
        grid.append((enabled, cell, local, correction, record))
    best = min((item for item in grid),
               key=lambda item: (item[4].iterations, item[4].solve_ms),
               default=None)
    previous = None
    for enabled, cell, local, correction, record in sorted(
        grid, key=lambda item: (item[0], item[1], item[2], item[3])
    ):
        if previous is not None and enabled != previous:
            lines.append(r"\addlinespace")
        previous = enabled
        name = {0: "None (original recipe)", 4: "All four"}.get(enabled, "")
        body = numbers(record, with_load=True)
        if best is not None and record is best[4]:
            # Only the two performance figures earn the emphasis; the best
            # row is not the cheapest to set up.
            iterations, solve, setup = body.split(" & ", 2)
            body = (f"\\textbf{{{iterations}}} & \\textbf{{{solve}}} & "
                    f"{setup}")
        lines.append(
            f"{name} & "
            f"{factor_cells(cell[:2], cell[2:], local, correction)} & "
            f"{body} \\\\"
        )

    lines += [r"\bottomrule", r"\end{tabular}", ""]
    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / f"{problem}_reference_ablation.tex"
    out.write_text("\n".join(lines))
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()

    neural, classical = load_neural(args.results)
    sweeps = load_classical_logs(args.results)
    write_summary(args.results, neural, classical, sweeps)
    quality = training_quality()
    if quality:
        out = args.results / "training_quality.csv"
        with out.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["cell", "objective", "final_train_loss",
                             "final_test_loss", "best_epoch"])
            for name, entry in sorted(quality.items()):
                writer.writerow([name, entry["objective"],
                                 f"{entry['train']:.6g}",
                                 f"{entry['test']:.6g}", entry["epoch"]])
        print(f"wrote {out}")
    for problem in PROBLEM_TITLE:
        write_table(args.results, problem, neural, classical, sweeps)


if __name__ == "__main__":
    main()
