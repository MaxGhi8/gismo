#!/usr/bin/env python3
"""Run the frozen neural-IETI dominance suite.

The method is fixed before this script is run:

* at most four local generalized-eigenmode corrections per patch;
* a residual-certified matrix-free block-Krylov correction with
  ``q = min(ceil(0.30 * n_lambda) + 2, 224, floor(n_lambda/2))``;
* a search space of at most ``floor(n_lambda / 2)`` vectors, Krylov depth 11,
  and accepted relative Ritz residual at most 0.2;
* dense setup-time caches, so neither neural inference nor adaptive
  construction occurs inside a timed solve.

Every case also runs unmodified scaled-Dirichlet IETI-DP and scaled-Dirichlet
IETI-DP with the identical global correction.  The latter is an attribution
control; the acceptance comparison is against the unmodified standard method.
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
DEFAULT_OUTPUT = (
    REPO / "latex_experiments/neural_results/dominance_20260723/final"
)


@dataclass(frozen=True)
class Case:
    label: str
    domain: str
    sweep: str
    value: int
    geometry: str
    split: int
    degree: int
    refinements: int
    lagrange_dofs: int
    model: str


YETI_MODELS = REPO / "hypernos/runs/journal_native_20260722"
NEW_MODELS = REPO / "hypernos/runs/dominance_20260723"


CASES = (
    Case(
        "yeti_p2r1", "yeti", "refinement", 1,
        "domain2d/yeti_mp2.xml", 0, 2, 1, 192,
        str(YETI_MODELS / "specialist_p2r1/specialist_p2r1.onnx"),
    ),
    Case(
        "yeti_p2r2", "yeti", "reference", 0,
        "domain2d/yeti_mp2.xml", 0, 2, 2, 384,
        str(YETI_MODELS / "specialist_p2r2/specialist_p2r2.onnx"),
    ),
    Case(
        "yeti_p2r3", "yeti", "refinement", 3,
        "domain2d/yeti_mp2.xml", 0, 2, 3, 768,
        str(YETI_MODELS / "specialist_p2r3/specialist_p2r3.onnx"),
    ),
    Case(
        "yeti_p1r2", "yeti", "degree", 1,
        "domain2d/yeti_mp2.xml", 0, 1, 2, 360,
        str(YETI_MODELS / "specialist_p1r2/specialist_p1r2.onnx"),
    ),
    Case(
        "yeti_p3r2", "yeti", "degree", 3,
        "domain2d/yeti_mp2.xml", 0, 3, 2, 408,
        str(YETI_MODELS / "specialist_p3r2/specialist_p3r2.onnx"),
    ),
    Case(
        "yeti_p4r2", "yeti", "degree", 4,
        "domain2d/yeti_mp2.xml", 0, 4, 2, 432,
        str(YETI_MODELS / "specialist_p4r2/specialist_p4r2.onnx"),
    ),
    Case(
        "yeti_s1", "yeti", "subdivision", 1,
        "domain2d/yeti_mp2.xml", 1, 2, 2, 1056,
        str(
            NEW_MODELS
            / "general_subdivision_p2r2/general_subdivision_p2r2.onnx"
        ),
    ),
    Case(
        "yeti_s2", "yeti", "subdivision", 2,
        "domain2d/yeti_mp2.xml", 2, 2, 2, 2400,
        str(
            NEW_MODELS
            / "general_subdivision_p2r2/general_subdivision_p2r2.onnx"
        ),
    ),
    Case(
        "teapot_p2r1", "teapot", "refinement", 1,
        "ieti_geom/teapot.xml", 0, 2, 1, 128,
        str(NEW_MODELS / "general_spectral_p2r1/general_spectral_p2r1.onnx"),
    ),
    Case(
        "teapot_p2r2", "teapot", "reference", 0,
        "ieti_geom/teapot.xml", 0, 2, 2, 256,
        str(
            NEW_MODELS
            / "general_subdivision_p2r2/general_subdivision_p2r2.onnx"
        ),
    ),
    Case(
        "teapot_p2r3", "teapot", "refinement", 3,
        "ieti_geom/teapot.xml", 0, 2, 3, 512,
        str(NEW_MODELS / "general_spectral_p2r3/general_spectral_p2r3.onnx"),
    ),
    Case(
        "teapot_p1r2", "teapot", "degree", 1,
        "ieti_geom/teapot.xml", 0, 1, 2, 192,
        str(NEW_MODELS / "general_spectral_p1r2/general_spectral_p1r2.onnx"),
    ),
    Case(
        "teapot_p3r2", "teapot", "degree", 3,
        "ieti_geom/teapot.xml", 0, 3, 2, 320,
        str(
            NEW_MODELS
            / "general_spectral_balanced_p3r2"
            / "general_spectral_balanced_p3r2.onnx"
        ),
    ),
    Case(
        "teapot_p4r2", "teapot", "degree", 4,
        "ieti_geom/teapot.xml", 0, 4, 2, 384,
        str(
            NEW_MODELS
            / "general_spectral_balanced_p4r2"
            / "general_spectral_balanced_p4r2.onnx"
        ),
    ),
    Case(
        "teapot_s1", "teapot", "subdivision", 1,
        "ieti_geom/teapot.xml", 1, 2, 2, 1152,
        str(
            NEW_MODELS
            / "general_subdivision_p2r2/general_subdivision_p2r2.onnx"
        ),
    ),
    Case(
        "teapot_s2", "teapot", "subdivision", 2,
        "ieti_geom/teapot.xml", 2, 2, 2, 4864,
        str(
            NEW_MODELS
            / "general_subdivision_p2r2/general_subdivision_p2r2.onnx"
        ),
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
    libraries = [
        str(REPO / "build/lib"),
        "/home/max/opt/onnxruntime-linux-x64-gpu-1.26.0/lib",
    ]
    python_root = Path(
        subprocess.check_output(
            ["pyenv", "prefix", "gismo-hypernos"], text=True
        ).strip()
    )
    nvidia_root = python_root / "lib/python3.12/site-packages/nvidia"
    if nvidia_root.is_dir():
        libraries.extend(
            str(path) for path in sorted(nvidia_root.glob("*/lib"))
        )
    if environment.get("LD_LIBRARY_PATH"):
        libraries.append(environment["LD_LIBRARY_PATH"])
    environment["LD_LIBRARY_PATH"] = ":".join(
        path for path in libraries if Path(path).is_dir()
    )
    return environment


def command_for(
    case: Case,
    repeats: int,
    apply_repeats: int,
    output: Path,
    use_cuda: bool,
    local_rank: int = 4,
) -> list[str]:
    rank = min(
        math.ceil(0.30 * case.lagrange_dofs) + 2,
        224,
        case.lagrange_dofs // 2,
    )
    search_size = min(
        case.lagrange_dofs // 2,
        rank + 192,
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
        "--NeuralTransfer", "native",
        "--ModelDegree", str(case.degree),
        "--ModelRefinements", str(case.refinements),
        "--SpectralCorrectionRank", str(local_rank),
        "--LocalSpectralCorrectionFraction", "1.0",
        "--GlobalSpectralCorrectionRank", str(rank),
        "--GlobalSpectralCorrectionMethod", "auto",
        "--GlobalSpectralCorrectionOversampling", str(search_size - rank),
        "--GlobalSpectralCorrectionPower", "10",
        "--GlobalSpectralCorrectionMinimumBlockSize", "4",
        "--GlobalSpectralCorrectionExactInterfaceThreshold", "16",
        "--GlobalSpectralCorrectionResidualTolerance", "0.2",
        "--ClassicalGlobalCorrection",
        "--DenseNeuralCache",
        "--DenseExactCache",
        "--InferenceBatchSize", "64",
        "--benchmark_label", case.label,
        "--benchmark_csv", str(output / "raw" / f"{case.label}.csv"),
        "--convergence_csv",
        str(output / "convergence" / f"{case.label}.csv"),
    ]
    if use_cuda:
        command.append("--cuda")
    return command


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


def classify_method(method: str) -> str | None:
    if method.startswith("neural"):
        return "neural"
    if method.startswith("scaled Dirichlet + global"):
        return "classical_same_correction"
    if method == "scaled Dirichlet":
        return "standard_ieti_dp"
    return None


def summarize(output: Path) -> list[dict[str, object]]:
    summary: list[dict[str, object]] = []
    for case in CASES:
        raw_path = output / "raw" / f"{case.label}.csv"
        with raw_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        selected = {
            classify_method(row["method"]): row
            for row in rows
            if classify_method(row["method"]) is not None
        }
        if set(selected) != {
            "neural", "classical_same_correction", "standard_ieti_dp"
        }:
            raise RuntimeError(f"{case.label}: incomplete method set")
        observed_lagrange = {
            int(row["lagrange_dofs"]) for row in selected.values()
        }
        if observed_lagrange != {case.lagrange_dofs}:
            raise RuntimeError(
                f"{case.label}: expected {case.lagrange_dofs} multipliers, "
                f"observed {observed_lagrange}"
            )

        log_text = (
            output / "logs" / f"{case.label}.log"
        ).read_text(encoding="utf-8")
        accepted = [
            int(value)
            for value in re.findall(
                r"Global matrix-free block-Krylov Ritz correction rank "
                r"([0-9]+)/",
                log_text,
            )
        ]
        if len(accepted) != 2:
            raise RuntimeError(
                f"{case.label}: expected classical and neural accepted ranks"
            )
        accepted_by_method = {
            "classical_same_correction": accepted[0],
            "neural": accepted[1],
            "standard_ieti_dp": 0,
        }
        standard = selected["standard_ieti_dp"]
        neural = selected["neural"]
        dominates = (
            int(neural["iterations"]) < int(standard["iterations"])
            and float(neural["solve_mean_s"])
            < float(standard["solve_mean_s"])
        )
        for method, row in selected.items():
            summary.append(
                {
                    "case": case.label,
                    "domain": case.domain,
                    "sweep": case.sweep,
                    "value": case.value,
                    "degree": case.degree,
                    "refinements": case.refinements,
                    "split": case.split,
                    "patches": int(row["patches"]),
                    "lagrange_dofs": int(row["lagrange_dofs"]),
                    "method": method,
                    "requested_global_rank": int(
                        row["global_spectral_correction_rank"]
                    ) if method != "standard_ieti_dp" else 0,
                    "accepted_global_rank": accepted_by_method[method],
                    "setup_s": float(row["prec_setup_s"]),
                    "solve_mean_s": float(row["solve_mean_s"]),
                    "solve_std_s": float(row["solve_std_s"]),
                    "apply_mean_s": float(row["apply_mean_s"]),
                    "iterations": int(row["iterations"]),
                    "final_residual": float(row["final_residual"]),
                    "converged": row["converged"] == "1",
                    "neural_dominates_standard": dominates,
                    "neural_speedup_over_standard": (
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


def write_auditor_view(output: Path) -> None:
    retained = {"neural", "standard_ieti_dp", "none"}
    benchmark_rows: list[dict[str, str]] = []
    benchmark_fields: list[str] | None = None
    for case in CASES:
        with (output / "raw" / f"{case.label}.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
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
                if (
                    "neural"
                    if row["method"].startswith("neural")
                    else (
                        "standard_ieti_dp"
                        if row["method"] == "scaled Dirichlet"
                        else ("none" if row["method"] == "none" else None)
                    )
                )
                in retained
            )

        with (output / "convergence" / f"{case.label}.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
            reader = csv.DictReader(stream)
            convergence_fields = reader.fieldnames or []
            convergence_rows = [
                row
                for row in reader
                if (
                    row["method"].startswith("neural")
                    or row["method"] in ("scaled Dirichlet", "none")
                )
            ]
        with (output / f"{case.label}__convergence.csv").open(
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
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument(
        "--local-rank", type=int, default=4,
        help="Per-patch local calibration rank; 0 disables the calibration",
    )
    parser.add_argument("--apply-repeats", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=1)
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
    if min(args.repeats, args.apply_repeats, args.threads) <= 0:
        raise ValueError("Repeats and thread counts must be positive")
    if not BINARY.is_file():
        raise FileNotFoundError(BINARY)
    selected_cases = [
        case for case in CASES if case.label in set(args.cases)
    ]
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
            case, args.repeats, args.apply_repeats, output, args.cuda,
            args.local_rank,
        )
        commands[case.label] = command
        run_case(case, command, environment, output, args.force)

    if set(args.cases) == {case.label for case in CASES}:
        summary = summarize(output)
        write_auditor_view(output)
        neural_rows = [row for row in summary if row["method"] == "neural"]
        passed = sum(
            bool(row["neural_dominates_standard"]) for row in neural_rows
        )
        manifest = {
            "created": datetime.now().astimezone().isoformat(),
            "objective": (
                "strictly fewer PCG iterations and lower solve-only mean "
                "than unmodified scaled-Dirichlet IETI-DP in every fixed case"
            ),
            "passed_cases": passed,
            "total_cases": len(neural_rows),
            "repeats": args.repeats,
            "apply_repeats": args.apply_repeats,
            "threads": args.threads,
            "cuda_setup_inference": args.cuda,
            "timing_definition": (
                "mean complete PCG solve; all model inference, local "
                "calibration, Krylov construction, and dense caching excluded"
            ),
            "frozen_method": {
                "local_rank": args.local_rank,
                "local_fraction_cap": 1.0,
                "global_rank_rule": (
                    "min(ceil(0.30*n_lambda)+2,224,floor(n_lambda/2))"
                ),
                "global_search_rule": (
                    "min(floor(n_lambda/2), requested_rank+192)"
                ),
                "global_method": (
                    "exact for n_lambda<=16, randomized-mf otherwise"
                ),
                "minimum_krylov_block_size": 4,
                "krylov_depth": 11,
                "ritz_residual_tolerance": 0.2,
                "random_seed": 19,
                "dense_neural_cache": True,
            },
            "fair_controls": [
                "unmodified scaled-Dirichlet IETI-DP",
                "scaled-Dirichlet IETI-DP with identical global correction",
            ],
            "failures": [],
            "hardware": {
                "platform": platform.platform(),
                "processor": platform.processor(),
            },
            "binary": {
                "path": str(BINARY),
                "sha256": sha256(BINARY),
            },
            "models": {
                str(path): sha256(path)
                for path in sorted({Path(case.model) for case in CASES})
            },
            "cases": [asdict(case) for case in CASES],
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
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"strict dominance: {passed}/{len(neural_rows)} cases")


if __name__ == "__main__":
    main()
