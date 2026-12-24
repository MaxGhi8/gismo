#!/usr/bin/env python3
"""Technique ablation from the early-July neural preconditioner to the
current method, on the two reference problems at (p,r) = (2,2).

Three factors are varied independently:

``model``
    the trained network generation.  ``G1`` is the 2026-07-06 export
    (Gaussian-random-field probes, RMS action loss, row-wise split);
    ``G2`` is the 2026-07-22 export (canonical basis sweep, action loss,
    row-wise split); ``G3`` is the 2026-07-23 export (same sweep data,
    operator-level spectral loss, patch-grouped split, patch-invariant
    normalization, dynamic-batch ONNX graph).
``local``
    setup-time rank-four local calibration.
``global``
    the residual-certified matrix-free interface correction at the frozen
    rank of the dominance suite.

Every configuration also reports unmodified scaled-Dirichlet IETI-DP; the
runs with the interface correction additionally report the same correction
applied to the classical base.
"""
from __future__ import annotations

import argparse
import itertools
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BINARY = REPO / "build/bin/ieti_nn_example"
DEFAULT_OUTPUT = REPO / "latex_experiments/neural_results/ablation_20260903"

OLD_MODEL = REPO / (
    "filedata/onnx_models/"
    "model_GeometryConditionedLinearOperator_best_YetiSchurTransformer.onnx"
)
NATIVE = REPO / "hypernos/runs/journal_native_20260722"
SPECTRAL = REPO / "hypernos/runs/dominance_20260723"

PROBLEMS = {
    "yeti": dict(
        geometry="domain2d/yeti_mp2.xml",
        lagrange_dofs=384, rank=118, oversampling=74,
        models={
            "G1": OLD_MODEL,
            "G2": NATIVE / "specialist_p2r2/specialist_p2r2.onnx",
            "G3": SPECTRAL / "yeti21_spectral_p2r2/yeti21_spectral_p2r2.onnx",
        },
    ),
    "teapot": dict(
        geometry="ieti_geom/teapot.xml",
        lagrange_dofs=256, rank=79, oversampling=49,
        models={
            "G1": OLD_MODEL,
            "G2": NATIVE / "general_p2r2/general_p2r2.onnx",
            "G3": SPECTRAL / (
                "general_subdivision_p2r2/general_subdivision_p2r2.onnx"
            ),
        },
    ),
}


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
        libraries.extend(str(p) for p in sorted(nvidia_root.glob("*/lib")))
    if environment.get("LD_LIBRARY_PATH"):
        libraries.append(environment["LD_LIBRARY_PATH"])
    environment["LD_LIBRARY_PATH"] = ":".join(
        path for path in libraries if Path(path).is_dir()
    )
    return environment


def command_for(domain, generation, local, correction, repeats, output, cuda):
    problem = PROBLEMS[domain]
    label = f"{domain}_{generation}_L{local}_G{'on' if correction else 'off'}"
    command = [
        str(BINARY),
        "--Geometry", problem["geometry"],
        "--SplitPatches", "0", "--Degree", "2", "--Refinements", "2",
        "--SquareDiscretization", "global",
        "--BoundaryConditions", "d", "--Primals", "c",
        "--Solver.Tolerance", "1e-8",
        "--Solver.MaxIterations", "1000",
        "--Solver.CalcEigenvalues",
        "--num_run", str(repeats), "--apply_repeats", "0",
        "--model", str(problem["models"][generation]),
        "--NeuralTransfer", "native",
        "--ModelDegree", "2", "--ModelRefinements", "2",
        "--SpectralCorrectionRank", str(local),
        "--LocalSpectralCorrectionFraction", "1.0",
        "--GlobalSpectralCorrectionRank",
        str(problem["rank"] if correction else 0),
        "--GlobalSpectralCorrectionMethod", "auto",
        "--GlobalSpectralCorrectionOversampling",
        str(problem["oversampling"] if correction else 0),
        "--GlobalSpectralCorrectionPower", "10",
        "--GlobalSpectralCorrectionMinimumBlockSize", "4",
        "--GlobalSpectralCorrectionExactInterfaceThreshold", "16",
        "--GlobalSpectralCorrectionResidualTolerance", "0.2",
        "--DenseNeuralCache", "--DenseExactCache",
        "--InferenceBatchSize", "64",
        "--benchmark_label", label,
        "--benchmark_csv", str(output / "raw" / f"{label}.csv"),
    ]
    if correction:
        command.append("--ClassicalGlobalCorrection")
    if cuda:
        command.append("--cuda")
    return label, command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    (args.output / "raw").mkdir(parents=True, exist_ok=True)
    (args.output / "logs").mkdir(parents=True, exist_ok=True)
    environment = runtime_environment(args.threads)

    jobs = [
        command_for(domain, generation, local, correction,
                    args.repeats, args.output, not args.no_cuda)
        for domain, generation, local, correction in itertools.product(
            PROBLEMS, ("G1", "G2", "G3"), (0, 4), (False, True)
        )
    ]
    for index, (label, command) in enumerate(jobs, 1):
        raw = args.output / "raw" / f"{label}.csv"
        if raw.is_file() and not args.force:
            print(f"[{index}/{len(jobs)}] reuse {label}", flush=True)
            continue
        raw.unlink(missing_ok=True)
        print(f"[{index}/{len(jobs)}] run   {label}", flush=True)
        with (args.output / "logs" / f"{label}.log").open("w") as stream:
            stream.write("COMMAND " + " ".join(command) + "\n")
            stream.flush()
            subprocess.run(command, cwd=REPO, env=environment, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
