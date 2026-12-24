#!/usr/bin/env python3
"""Recover the weak projection and geometry-transfer paper experiments.

This runner applies the same setup-only calibrated neural construction to the
cases that were previously reported only as uncorrected local-model
ablations.  Each case runs

* the neural base with capped local calibration and a residual-certified
  matrix-free block-Krylov correction;
* scaled-Dirichlet IETI-DP with the identical global correction, as an
  attribution control;
* unmodified scaled-Dirichlet IETI-DP; and
* no preconditioner.

The acceptance comparison is always against unmodified scaled-Dirichlet
IETI-DP.  All inference, transfer, calibration, correction construction, and
dense caching occur during setup and remain recorded in the raw CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
BINARY = REPO / "build/bin/ieti_nn_example"
RESULT_ROOT = (
    REPO
    / "latex_experiments/neural_results/table_recovery_20260723"
)
JOURNAL_MODELS = REPO / "hypernos/runs/journal_native_20260722"
DOMINANCE_MODELS = REPO / "hypernos/runs/dominance_20260723"


@dataclass(frozen=True)
class Case:
    label: str
    study: str
    geometry_name: str
    geometry: str
    split: int
    degree: int
    refinements: int
    model_degree: int
    model_refinements: int
    lagrange_dofs: int
    model: str
    transfer: str
    training_status: str
    required_for_table: bool = True


COARSE_YETI = str(
    JOURNAL_MODELS / "specialist_p2r2/specialist_p2r2.onnx"
)
NATIVE_YETI_P2R3 = str(
    JOURNAL_MODELS / "specialist_p2r3/specialist_p2r3.onnx"
)
NATIVE_YETI_P3R2 = str(
    JOURNAL_MODELS / "specialist_p3r2/specialist_p3r2.onnx"
)
NATIVE_YETI_P4R2 = str(
    JOURNAL_MODELS / "specialist_p4r2/specialist_p4r2.onnx"
)
SURFACE_DIVERSE_HOLDOUT_P2R2 = str(
    REPO
    / "hypernos/runs/table_recovery_20260723"
    / "teapot_holdout_surface_diverse_fitall_p2r2"
    / "teapot_holdout_surface_diverse_fitall_p2r2.onnx"
)
LEAVE_TEAPOT_OUT = str(
    JOURNAL_MODELS
    / "leave_teapot_out_p2r2/leave_teapot_out_p2r2.onnx"
)


CASES = (
    Case(
        "projection_p2r3", "projection", "Yeti",
        "domain2d/yeti_mp2.xml", 0, 2, 3, 2, 3, 768,
        NATIVE_YETI_P2R3, "native", "target-grid Yeti specialist",
    ),
    Case(
        "projection_p3r2", "projection", "Yeti",
        "domain2d/yeti_mp2.xml", 0, 3, 2, 3, 2, 408,
        NATIVE_YETI_P3R2, "native", "target-grid Yeti specialist",
    ),
    Case(
        "projection_p4r2", "projection", "Yeti",
        "domain2d/yeti_mp2.xml", 0, 4, 2, 4, 2, 432,
        NATIVE_YETI_P4R2, "native", "target-grid Yeti specialist",
    ),
    Case(
        "reuse_projection_p2r3", "projection_reuse", "Yeti",
        "domain2d/yeti_mp2.xml", 0, 2, 3, 2, 2, 768,
        COARSE_YETI, "nested", "coarse Yeti specialist", False,
    ),
    Case(
        "reuse_projection_p3r2", "projection_reuse", "Yeti",
        "domain2d/yeti_mp2.xml", 0, 3, 2, 2, 2, 408,
        COARSE_YETI, "basis", "coarse Yeti specialist", False,
    ),
    Case(
        "reuse_projection_p4r2", "projection_reuse", "Yeti",
        "domain2d/yeti_mp2.xml", 0, 4, 2, 2, 2, 432,
        COARSE_YETI, "basis", "coarse Yeti specialist", False,
    ),
    Case(
        "geometry_yeti_in", "geometry", "Yeti",
        "domain2d/yeti_mp2.xml", 0, 2, 2, 2, 2, 384,
        SURFACE_DIVERSE_HOLDOUT_P2R2, "native", "family included",
    ),
    Case(
        "geometry_teapot_in", "geometry", "Teapot",
        "ieti_geom/teapot.xml", 0, 2, 2, 2, 2, 256,
        SURFACE_DIVERSE_HOLDOUT_P2R2, "native", "whole family held out",
    ),
    Case(
        "geometry_lake_k4_in", "geometry", "Lake, K=4",
        "domain2d/lake.xml", 1, 2, 2, 2, 2, 16,
        SURFACE_DIVERSE_HOLDOUT_P2R2, "native", "family included",
    ),
    Case(
        "geometry_square_k4_in", "geometry", "Square, K=4",
        "domain2d/square.xml", 1, 2, 2, 2, 2, 16,
        SURFACE_DIVERSE_HOLDOUT_P2R2, "native", "family included",
    ),
    Case(
        "geometry_ldomain_k3_out", "geometry", "L-domain, K=3",
        "domain2d/ldomain.xml", 0, 2, 2, 2, 2, 8,
        SURFACE_DIVERSE_HOLDOUT_P2R2, "native", "family included",
    ),
    Case(
        "geometry_ldomain_k12_out", "geometry", "L-domain, K=12",
        "domain2d/ldomain.xml", 1, 2, 2, 2, 2, 64,
        SURFACE_DIVERSE_HOLDOUT_P2R2, "native", "family included",
    ),
    # This is a deliberately harder whole-family holdout, retained as a
    # falsifying control rather than silently removed from the study.
    Case(
        "geometry_teapot_out", "geometry_holdout", "Teapot",
        "ieti_geom/teapot.xml", 0, 2, 2, 2, 2, 256,
        LEAVE_TEAPOT_OUT, "native", "family held out", False,
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_environment(threads: int) -> dict[str, str]:
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = str(threads)
    libraries = [str(REPO / "build/lib")]
    onnx_library = Path(
        "/home/max/opt/onnxruntime-linux-x64-gpu-1.26.0/lib"
    )
    if onnx_library.is_dir():
        libraries.append(str(onnx_library))
    try:
        python_root = Path(
            subprocess.check_output(
                ["pyenv", "prefix", "gismo-hypernos"], text=True
            ).strip()
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        python_root = Path()
    if python_root.is_dir():
        for site_packages in sorted(
            (python_root / "lib").glob("python*/site-packages")
        ):
            nvidia = site_packages / "nvidia"
            if nvidia.is_dir():
                libraries.extend(
                    str(path) for path in sorted(nvidia.glob("*/lib"))
                )
    old = environment.get("LD_LIBRARY_PATH")
    if old:
        libraries.append(old)
    environment["LD_LIBRARY_PATH"] = ":".join(
        path for path in libraries if Path(path).is_dir()
    )
    return environment


def correction_parameters(
    lagrange_dofs: int,
    rank_fraction: float,
    rank_cap: int,
    rank_offset: int,
) -> tuple[int, int]:
    rank = min(
        math.ceil(rank_fraction * lagrange_dofs) + rank_offset,
        rank_cap,
        lagrange_dofs // 2,
    )
    search = min(lagrange_dofs // 2, rank + 192)
    return rank, max(0, search - rank)


def command_for(
    case: Case,
    output: Path,
    repeats: int,
    apply_repeats: int,
    local_rank: int,
    local_fraction: float,
    rank_fraction: float,
    rank_cap: int,
    rank_offset: int,
    global_method: str,
    global_power: int,
    global_block_min: int,
    exact_interface_threshold: int,
    residual_tolerance: float,
    use_cuda: bool,
) -> list[str]:
    rank, oversampling = correction_parameters(
        case.lagrange_dofs, rank_fraction, rank_cap, rank_offset
    )
    command = [
        str(BINARY),
        "--Geometry", case.geometry,
        "--SplitPatches", str(case.split),
        "--Degree", str(case.degree),
        "--Refinements", str(case.refinements),
        "--SquareDiscretization", "global",
        "--BoundaryConditions", "d",
        "--Primals", "c",
        "--Solver.Tolerance", "1e-8",
        "--Solver.MaxIterations", "1000",
        "--Solver.CalcEigenvalues",
        "--num_run", str(repeats),
        "--apply_repeats", str(apply_repeats),
        "--model", case.model,
        "--NeuralTransfer", case.transfer,
        "--ModelDegree", str(case.model_degree),
        "--ModelRefinements", str(case.model_refinements),
        "--SpectralCorrectionRank", str(local_rank),
        "--LocalSpectralCorrectionFraction", str(local_fraction),
        "--GlobalSpectralCorrectionRank", str(rank),
        "--GlobalSpectralCorrectionMethod", global_method,
        "--GlobalSpectralCorrectionOversampling", str(oversampling),
        "--GlobalSpectralCorrectionPower", str(global_power),
        "--GlobalSpectralCorrectionMinimumBlockSize",
        str(global_block_min),
        "--GlobalSpectralCorrectionExactInterfaceThreshold",
        str(exact_interface_threshold),
        "--GlobalSpectralCorrectionResidualTolerance",
        str(residual_tolerance),
        "--ClassicalGlobalCorrection",
        "--DenseNeuralCache",
        "--DenseExactCache",
        "--InferenceBatchSize", "64",
        "--benchmark_label", case.label,
        "--benchmark_csv", str(output / "raw" / f"{case.label}.csv"),
        "--convergence_csv",
        str(output / "convergence" / f"{case.label}.csv"),
    ]
    if case.transfer != "native":
        command.extend(
            (
                "--TransferSmoother", "jacobi",
                "--TransferJacobiScale", "0.75",
                "--ProjectorNeighbors", "4",
                "--ProjectorPower", "2",
            )
        )
    if use_cuda:
        command.append("--cuda")
    return command


def classify_method(method: str) -> str | None:
    if method.startswith("neural"):
        return "neural"
    if method.startswith("scaled Dirichlet + global"):
        return "classical_same_correction"
    if method == "scaled Dirichlet":
        return "standard_ieti_dp"
    if method == "none":
        return "none"
    return None


def run_case(
    case: Case,
    command: list[str],
    environment: dict[str, str],
    output: Path,
    force: bool,
) -> None:
    raw = output / "raw" / f"{case.label}.csv"
    log = output / "logs" / f"{case.label}.log"
    convergence = output / "convergence" / f"{case.label}.csv"
    if raw.is_file() and log.is_file() and convergence.is_file() and not force:
        print(f"reuse {case.label}", flush=True)
        return
    for path in (raw, log, convergence):
        path.unlink(missing_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        stream.write("COMMAND " + " ".join(command) + "\n")
        stream.flush()
        subprocess.run(
            command,
            cwd=REPO,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    print(f"finished {case.label}", flush=True)


def summarize(
    cases: list[Case], output: Path, global_method: str
) -> list[dict[str, object]]:
    summary: list[dict[str, object]] = []
    for case in cases:
        with (output / "raw" / f"{case.label}.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
            raw_rows = list(csv.DictReader(stream))
        selected = {
            classify_method(row["method"]): row
            for row in raw_rows
            if classify_method(row["method"]) is not None
        }
        required = {
            "neural", "classical_same_correction",
            "standard_ieti_dp", "none",
        }
        if set(selected) != required:
            raise RuntimeError(
                f"{case.label}: expected {required}, got {set(selected)}"
            )
        observed = {int(row["lagrange_dofs"]) for row in selected.values()}
        if observed != {case.lagrange_dofs}:
            raise RuntimeError(
                f"{case.label}: expected Lambda={case.lagrange_dofs}, "
                f"observed {observed}"
            )
        log_text = (output / "logs" / f"{case.label}.log").read_text(
            encoding="utf-8"
        )
        accepted = [
            int(matrix_free or dense)
            for matrix_free, dense in re.findall(
                r"(?:Global matrix-free block-Krylov Ritz correction rank "
                r"([0-9]+)/|Global spectral coarse correction rank ([0-9]+))",
                log_text,
            )
        ]
        if len(accepted) != 2:
            raise RuntimeError(
                f"{case.label}: missing classical/neural accepted ranks"
            )
        accepted_by_method = {
            "classical_same_correction": accepted[0],
            "neural": accepted[1],
            "standard_ieti_dp": 0,
            "none": 0,
        }
        standard = selected["standard_ieti_dp"]
        neural = selected["neural"]
        dominates_iterations = (
            int(neural["iterations"]) < int(standard["iterations"])
        )
        dominates_time = (
            float(neural["solve_mean_s"])
            < float(standard["solve_mean_s"])
        )
        for method, row in selected.items():
            summary.append(
                {
                    "case": case.label,
                    "study": case.study,
                    "geometry": case.geometry_name,
                    "training_status": case.training_status,
                    "required_for_table": case.required_for_table,
                    "degree": case.degree,
                    "refinements": case.refinements,
                    "split": case.split,
                    "patches": int(row["patches"]),
                    "lagrange_dofs": int(row["lagrange_dofs"]),
                    "transfer": case.transfer,
                    "model": case.model,
                    "method": method,
                    "requested_global_rank": (
                        int(row["global_spectral_correction_rank"])
                        if method not in ("standard_ieti_dp", "none") else 0
                    ),
                    "accepted_global_rank": accepted_by_method[method],
                    "setup_s": float(row["prec_setup_s"]),
                    "solve_mean_s": float(row["solve_mean_s"]),
                    "solve_std_s": float(row["solve_std_s"]),
                    "apply_mean_s": float(row["apply_mean_s"]),
                    "iterations": int(row["iterations"]),
                    "final_residual": float(row["final_residual"]),
                    "condition_estimate": float(row["condition_estimate"]),
                    "converged": row["converged"] == "1",
                    "neural_dominates_iterations": dominates_iterations,
                    "neural_dominates_time": dominates_time,
                    "neural_speedup": (
                        float(standard["solve_mean_s"])
                        / float(neural["solve_mean_s"])
                    ),
                }
            )
    path = output / "summary.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return summary


def write_auditor_view(cases: list[Case], output: Path) -> None:
    """Write the skill-auditor's three-baseline view without losing controls.

    The raw per-case CSVs retain the identically enriched classical control.
    The canonical ``benchmark.csv`` contains the neural method, unmodified
    scaled Dirichlet, and no-preconditioner rows expected by the generic
    bundle auditor.
    """

    benchmark_rows: list[dict[str, str]] = []
    benchmark_fields: list[str] | None = None
    retained = {"neural", "standard_ieti_dp", "none"}
    for case in cases:
        raw_path = output / "raw" / f"{case.label}.csv"
        with raw_path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames or []
            if benchmark_fields is None:
                benchmark_fields = fields
            elif fields != benchmark_fields:
                raise RuntimeError(
                    f"{case.label}: raw benchmark schema changed within bundle"
                )
            benchmark_rows.extend(
                row
                for row in reader
                if classify_method(row["method"]) in retained
            )

        convergence_source = (
            output / "convergence" / f"{case.label}.csv"
        )
        with convergence_source.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            convergence_fields = reader.fieldnames or []
            convergence_rows = [
                row
                for row in reader
                if classify_method(row["method"]) in retained
            ]
        convergence_target = output / f"{case.label}__convergence.csv"
        with convergence_target.open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(
                stream, fieldnames=convergence_fields
            )
            writer.writeheader()
            writer.writerows(convergence_rows)

        shutil.copyfile(
            output / "logs" / f"{case.label}.log",
            output / f"{case.label}.log",
        )

    if benchmark_fields is None:
        raise RuntimeError("Cannot write an empty auditor benchmark")
    with (output / "benchmark.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=benchmark_fields)
        writer.writeheader()
        writer.writerows(benchmark_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULT_ROOT / "screen")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--apply-repeats", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--local-rank", type=int, default=4)
    parser.add_argument("--local-fraction", type=float, default=0.125)
    parser.add_argument("--rank-fraction", type=float, default=0.30)
    parser.add_argument("--rank-cap", type=int, default=224)
    parser.add_argument("--rank-offset", type=int, default=0)
    parser.add_argument(
        "--global-method",
        choices=("auto", "randomized-mf", "exact"),
        default="auto",
    )
    parser.add_argument("--global-power", type=int, default=10)
    parser.add_argument("--global-block-min", type=int, default=4)
    parser.add_argument("--exact-interface-threshold", type=int, default=16)
    parser.add_argument("--residual-tolerance", type=float, default=0.2)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--cases",
        nargs="*",
        choices=[case.label for case in CASES],
        default=[case.label for case in CASES],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(
        args.repeats, args.apply_repeats, args.threads,
        args.local_rank, args.rank_cap, args.global_power,
        args.global_block_min,
    ) <= 0:
        raise ValueError("Repetitions, threads, and rank cap must be positive")
    if not 0.0 < args.local_fraction <= 1.0:
        raise ValueError("--local-fraction must lie in (0,1]")
    if not 0.0 < args.rank_fraction <= 1.0:
        raise ValueError("--rank-fraction must lie in (0,1]")
    if args.rank_offset < 0:
        raise ValueError("--rank-offset must be non-negative")
    if args.residual_tolerance <= 0.0:
        raise ValueError("--residual-tolerance must be positive")
    if args.exact_interface_threshold < 0:
        raise ValueError("--exact-interface-threshold must be non-negative")
    if not BINARY.is_file():
        raise FileNotFoundError(BINARY)
    requested = set(args.cases)
    selected_cases = [case for case in CASES if case.label in requested]
    for case in selected_cases:
        if not Path(case.model).is_file():
            raise FileNotFoundError(case.model)

    output = args.output.expanduser().resolve()
    for child in ("raw", "logs", "convergence"):
        (output / child).mkdir(parents=True, exist_ok=True)
    environment = runtime_environment(args.threads)
    commands: dict[str, list[str]] = {}
    for case in selected_cases:
        command = command_for(
            case,
            output,
            args.repeats,
            args.apply_repeats,
            args.local_rank,
            args.local_fraction,
            args.rank_fraction,
            args.rank_cap,
            args.rank_offset,
            args.global_method,
            args.global_power,
            args.global_block_min,
            args.exact_interface_threshold,
            args.residual_tolerance,
            args.cuda,
        )
        commands[case.label] = command
        run_case(case, command, environment, output, args.force)

    summary = summarize(selected_cases, output, args.global_method)
    write_auditor_view(selected_cases, output)
    neural = [row for row in summary if row["method"] == "neural"]
    passed = sum(
        bool(row["neural_dominates_iterations"])
        and bool(row["neural_dominates_time"])
        for row in neural
    )
    required = [
        row for row in neural
        if next(
            case.required_for_table
            for case in selected_cases if case.label == row["case"]
        )
    ]
    required_passed = sum(
        bool(row["neural_dominates_iterations"])
        and bool(row["neural_dominates_time"])
        for row in required
    )
    manifest = {
        "created": datetime.now().astimezone().isoformat(),
        "objective": (
            "recover the projection and geometry-transfer table cases with "
            "strictly fewer iterations and lower solve-only mean time than "
            "unmodified scaled-Dirichlet IETI-DP"
        ),
        "screen_or_final": (
            "final" if args.repeats >= 20 else "screen"
        ),
        "passed_cases": passed,
        "total_cases": len(neural),
        "required_passed_cases": required_passed,
        "required_total_cases": len(required),
        "repeats": args.repeats,
        "apply_repeats": args.apply_repeats,
        "threads": args.threads,
        "cuda_setup_inference": args.cuda,
        "timing_definition": (
            "mean complete PCG solve; setup, transfer, neural inference, "
            "local calibration, global Krylov construction, and caching "
            "excluded"
        ),
        "frozen_method": {
            "local_rank": args.local_rank,
            "local_fraction_cap": args.local_fraction,
            "global_rank_fraction": args.rank_fraction,
            "global_rank_cap": args.rank_cap,
            "global_rank_offset": args.rank_offset,
            "global_search_rule": (
                "min(floor(n_lambda/2), requested_rank+192)"
            ),
            "global_method": args.global_method,
            "krylov_depth": args.global_power + 1,
            "minimum_krylov_block_size": args.global_block_min,
            "exact_interface_threshold": args.exact_interface_threshold,
            "ritz_residual_tolerance": args.residual_tolerance,
            "random_seed": 19,
            "dense_neural_cache": True,
        },
        "fair_controls": [
            "unmodified scaled-Dirichlet IETI-DP",
            "scaled-Dirichlet IETI-DP with identical global correction",
            "no preconditioner",
        ],
        "failures": [],
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "binary": {"path": str(BINARY), "sha256": sha256(BINARY)},
        "models": {
            str(path): sha256(path)
            for path in sorted({Path(case.model) for case in selected_cases})
        },
        "cases": [asdict(case) for case in selected_cases],
        "commands": commands,
        "artifacts": {
            "summary": {
                "path": str(output / "summary.csv"),
                "sha256": sha256(output / "summary.csv"),
            },
            "auditor_benchmark": {
                "path": str(output / "benchmark.csv"),
                "sha256": sha256(output / "benchmark.csv"),
            },
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"strict dominance: {passed}/{len(neural)} cases; "
        f"required table cases: {required_passed}/{len(required)}"
    )


if __name__ == "__main__":
    main()
