#!/usr/bin/env python3
"""Run reproducible IETI-DP neural-preconditioner accuracy and timing studies."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path


_SCRIPT = Path(__file__).absolute()
_RESOLVED_SCRIPT = _SCRIPT.resolve()
# A running process can retain an open workspace after an encrypted/removable
# mount briefly disappears. In that case /proc/.../cwd remains usable while
# resolve() points at a path that no longer exists; retain the usable spelling.
REPO = (_RESOLVED_SCRIPT if _RESOLVED_SCRIPT.exists() else _SCRIPT).parents[1]
DEFAULT_BINARY = REPO / "build" / "bin" / "ieti_nn_example"
DEFAULT_MODEL = (
    REPO
    / "filedata"
    / "onnx_models"
    / "model_GeometryConditionedLinearOperator_best_YetiSchurTransformer.onnx"
)


@dataclass(frozen=True)
class Case:
    name: str
    geometry: str | None = None
    split: int = 0
    stretch: float = 1.0
    degree: int | None = None
    refinements: int | None = None
    tolerance: float = 1.0e-8
    diagnostics: bool = False
    transfer: str = "native"
    model_degree: int = 2
    model_refinements: int = 2
    transfer_smoother: str = "jacobi"
    jacobi_scale: float = 0.75
    native_jacobi_blend: float = 0.0
    spectral_correction_rank: int = 0
    global_spectral_correction_rank: int = 0
    global_spectral_correction_method: str = "exact"
    global_spectral_correction_oversampling: int = 8
    global_spectral_correction_power: int = 2
    dense_neural_cache: bool = False
    dense_exact_cache: bool = False
    projector_neighbors: int = 4
    projector_power: float = 2.0
    expected_failure: bool = False


def experiment_cases(profile: str) -> list[Case]:
    reference = Case("reference", diagnostics=True)
    if profile == "quick":
        return [reference]

    if profile == "discretization":
        return [
            reference,
            # Capacity failures document why a fixed-shape vanilla model cannot
            # simply be evaluated on finer/higher-order local spaces.
            Case("p2_r3_native_capacity", degree=2, refinements=3,
                 expected_failure=True),
            Case("p3_r2_native_capacity", degree=3, refinements=2,
                 expected_failure=True),
            # Projector/smoother ablations at the first unseen refinement.
            Case("p2_r3_epsilon", degree=2, refinements=3, transfer="idw",
                 transfer_smoother="epsilon"),
            Case("p2_r3_nearest", degree=2, refinements=3, transfer="nearest"),
            Case("p2_r3_idw", degree=2, refinements=3, transfer="idw",
                 diagnostics=True),
            # Degree/refinement convergence sweep using the same p=2,r=2 model.
            Case("p2_r4_idw", degree=2, refinements=4, transfer="idw"),
            Case("p3_r2_idw", degree=3, refinements=2, transfer="idw",
                 jacobi_scale=0.5),
            Case("p3_r3_idw", degree=3, refinements=3, transfer="idw"),
            Case("p4_r2_idw", degree=4, refinements=2, transfer="idw"),
        ]

    if profile == "fine-discretization":
        # Repeat the same relative degree/refinement sweep with the model
        # trained natively at (p,r)=(2,3).  The training point is native; every
        # elevated/refined target uses the same IDW projector and Jacobi
        # complement as the coarse-model study.
        return [
            Case("fine_reference", degree=2, refinements=3,
                 model_refinements=3, diagnostics=True),
            Case("fine_p3_r3_idw", degree=3, refinements=3, transfer="idw",
                 model_refinements=3, jacobi_scale=0.5),
            Case("fine_p4_r3_idw", degree=4, refinements=3, transfer="idw",
                 model_refinements=3),
            Case("fine_p2_r4_idw", degree=2, refinements=4, transfer="idw",
                 model_refinements=3),
            Case("fine_p3_r4_idw", degree=3, refinements=4, transfer="idw",
                 model_refinements=3),
            Case("fine_p2_r5_idw", degree=2, refinements=5, transfer="idw",
                 model_refinements=3),
        ]

    if profile == "geometry":
        return [
            reference,
            Case("lake_split1", geometry="domain2d/lake.xml", split=1),
            Case("lake_split2", geometry="domain2d/lake.xml", split=2),
            Case("square_split1", geometry="domain2d/square.xml", split=1),
            Case("square_split2", geometry="domain2d/square.xml", split=2),
            Case("ldomain_heldout", geometry="domain2d/ldomain.xml",
                 diagnostics=True),
            Case("ldomain_split1_heldout", geometry="domain2d/ldomain.xml", split=1,
                 diagnostics=True),
            Case("teapot", geometry="ieti_geom/teapot.xml", diagnostics=True),
        ]

    # The bundled checkpoint has fixed (Nmax,Smax)=(304,48).  Coarser h/p
    # cases remain within that tensor capacity but are deliberately OOD;
    # finer cases that exceed the declared capacity are rejected by C++ and
    # are therefore not benchmark configurations for this checkpoint.
    return [
        reference,
        Case("degree_1", degree=1),
        Case("refinement_1", refinements=1),
        Case("degree_3_refinement_1", degree=3, refinements=1),
        Case("patch_scale_1", split=1),
        Case("patch_scale_2", split=2),
        Case("stretch_0p5", stretch=0.5),
        Case("stretch_2", stretch=2.0),
        Case("teapot_ood", geometry="ieti_geom/teapot.xml"),
        Case("tol_1e-4", tolerance=1.0e-4),
        Case("tol_1e-6", tolerance=1.0e-6),
        Case("tol_1e-10", tolerance=1.0e-10),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=("quick", "full", "discretization", "fine-discretization", "geometry"),
        default="quick",
    )
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--model", type=Path, action="append", dest="models")
    parser.add_argument("--geometry", default="domain2d/yeti_mp2.xml")
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--refinements", type=int, default=2)
    parser.add_argument("--num-run", type=int, default=30)
    parser.add_argument("--apply-repeats", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument("--spectral-correction-rank", type=int)
    parser.add_argument("--global-spectral-correction-rank", type=int)
    parser.add_argument(
        "--global-spectral-correction-method",
        choices=("exact", "randomized", "krylov"),
    )
    parser.add_argument("--global-spectral-correction-oversampling", type=int)
    parser.add_argument("--global-spectral-correction-power", type=int)
    parser.add_argument("--dense-neural-cache", action="store_true")
    parser.add_argument("--dense-exact-cache", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "latex_experiments" / "neural_results",
    )
    parser.add_argument(
        "--tag", default=datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    models = [path.resolve() for path in (args.models or [DEFAULT_MODEL])]
    binary = args.binary.resolve()
    if not binary.is_file():
        raise FileNotFoundError(f"Benchmark executable not found: {binary}")
    for model in models:
        if not model.is_file():
            raise FileNotFoundError(f"ONNX model not found: {model}")

    run_dir = args.output_dir.resolve() / args.tag
    run_dir.mkdir(parents=True, exist_ok=False)
    summary_csv = run_dir / "benchmark.csv"
    manifest = {
        "created": datetime.now().astimezone().isoformat(),
        "profile": args.profile,
        "binary": str(binary),
        "models": [str(model) for model in models],
        "geometry": args.geometry,
        "degree": args.degree,
        "refinements": args.refinements,
        "num_run": args.num_run,
        "apply_repeats": args.apply_repeats,
        "threads": args.threads,
        "spectral_correction_rank_override": args.spectral_correction_rank,
        "global_spectral_correction_rank_override": (
            args.global_spectral_correction_rank
        ),
        "global_spectral_correction_method_override": (
            args.global_spectral_correction_method
        ),
        "global_spectral_correction_oversampling_override": (
            args.global_spectral_correction_oversampling
        ),
        "global_spectral_correction_power_override": (
            args.global_spectral_correction_power
        ),
        "dense_neural_cache_override": args.dense_neural_cache,
        "dense_exact_cache_override": args.dense_exact_cache,
        "cases": [asdict(case) for case in experiment_cases(args.profile)],
        "failures": [],
    }

    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = str(args.threads)

    for model_index, model in enumerate(models):
        model_label = f"model{model_index}_{model.stem}"
        for case in experiment_cases(args.profile):
            label = f"{model_label}__{case.name}"
            geometry = case.geometry or args.geometry
            degree = args.degree if case.degree is None else case.degree
            refinements = (
                args.refinements
                if case.refinements is None
                else case.refinements
            )
            diagnostics_csv = run_dir / f"{label}__spectral.csv"
            convergence_csv = run_dir / f"{label}__convergence.csv"
            command = [
                str(binary),
                "--Geometry",
                geometry,
                "--SplitPatches",
                str(case.split),
                "--StretchGeometry",
                str(case.stretch),
                "--Refinements",
                str(refinements),
                "--Degree",
                str(degree),
                "--SquareDiscretization",
                "global",
                "--BoundaryConditions",
                "d",
                "--Primals",
                "c",
                "--Solver.Tolerance",
                str(case.tolerance),
                "--Solver.MaxIterations",
                str(args.max_iterations),
                "--Solver.CalcEigenvalues",
                "--num_run",
                str(args.num_run),
                "--apply_repeats",
                str(args.apply_repeats),
                "--model",
                str(model),
                "--NeuralTransfer",
                case.transfer,
                "--ModelDegree",
                str(case.model_degree),
                "--ModelRefinements",
                str(case.model_refinements),
                "--TransferSmoother",
                case.transfer_smoother,
                "--TransferJacobiScale",
                str(case.jacobi_scale),
                "--NativeJacobiBlend",
                str(case.native_jacobi_blend),
                "--SpectralCorrectionRank",
                str(
                    case.spectral_correction_rank
                    if args.spectral_correction_rank is None
                    else args.spectral_correction_rank
                ),
                "--GlobalSpectralCorrectionRank",
                str(
                    case.global_spectral_correction_rank
                    if args.global_spectral_correction_rank is None
                    else args.global_spectral_correction_rank
                ),
                "--GlobalSpectralCorrectionMethod",
                (
                    case.global_spectral_correction_method
                    if args.global_spectral_correction_method is None
                    else args.global_spectral_correction_method
                ),
                "--GlobalSpectralCorrectionOversampling",
                str(
                    case.global_spectral_correction_oversampling
                    if args.global_spectral_correction_oversampling is None
                    else args.global_spectral_correction_oversampling
                ),
                "--GlobalSpectralCorrectionPower",
                str(
                    case.global_spectral_correction_power
                    if args.global_spectral_correction_power is None
                    else args.global_spectral_correction_power
                ),
                "--ProjectorNeighbors",
                str(case.projector_neighbors),
                "--ProjectorPower",
                str(case.projector_power),
                "--benchmark_label",
                label,
                "--benchmark_csv",
                str(summary_csv),
                "--convergence_csv",
                str(convergence_csv),
            ]
            if case.dense_neural_cache or args.dense_neural_cache:
                command.append("--DenseNeuralCache")
            if case.dense_exact_cache or args.dense_exact_cache:
                command.append("--DenseExactCache")
            if case.diagnostics:
                command.extend(
                    ["--SpectralDiagnostics", "--diagnostics_csv", str(diagnostics_csv)]
                )

            print(f"[{label}]", flush=True)
            completed = subprocess.run(
                command,
                cwd=REPO / "build",
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            (run_dir / f"{label}.log").write_text(
                completed.stdout, encoding="utf-8"
            )
            if completed.returncode != 0:
                manifest["failures"].append(
                    {
                        "case": label,
                        "returncode": completed.returncode,
                        "expected": case.expected_failure,
                    }
                )
                qualifier = "expected " if case.expected_failure else ""
                print(
                    f"  {qualifier}failure with exit code {completed.returncode}",
                    flush=True,
                )

    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    if args.profile in ("discretization", "fine-discretization") and summary_csv.is_file():
        plot_script = Path(__file__).with_name("plot_neural_discretization_study.py")
        plotted = subprocess.run(
            [os.environ.get("PYTHON", "python3"), str(plot_script), str(run_dir)],
            cwd=REPO,
            text=True,
            check=False,
        )
        if plotted.returncode != 0:
            manifest["failures"].append(
                {"case": "plotting", "returncode": plotted.returncode, "expected": False}
            )
            (run_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
    print(f"Results: {summary_csv}")
    print(f"Manifest: {run_dir / 'manifest.json'}")
    unexpected_failures = [
        failure for failure in manifest["failures"] if not failure["expected"]
    ]
    return 1 if unexpected_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
