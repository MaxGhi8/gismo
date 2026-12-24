#!/usr/bin/env python3
"""Run the final active-learning and spectral-coarse-space study."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
DEFAULT_BINARY = REPO / "build" / "bin" / "ieti_nn_example"
MODELS = {
    "yeti": REPO / "hypernos/runs/solver_fullrank_epoch300/"
    "yeti_schur_fullrank_epoch300.onnx",
    "diverse": REPO / "hypernos/runs/geometry_diverse_p2_r2_epoch200/"
    "geometry_diverse_p2_r2_epoch200.onnx",
    "teapot_fine400": REPO / "hypernos/runs/teapot_finetuned_p2_r2_epoch400/"
    "teapot_finetuned_p2_r2_epoch400.onnx",
    "teapot_active1": REPO / "hypernos/runs/teapot_spectral_active_round1_epoch150/"
    "teapot_spectral_active_round1_epoch150.onnx",
    "teapot_active2": REPO / "hypernos/runs/teapot_spectral_active_round2_epoch100/"
    "teapot_spectral_active_round2_epoch100.onnx",
    "finegrid": REPO / "hypernos/runs/fine_p2_r3_rich_epoch165/"
    "yeti_schur_p2_r3_rich_epoch165.onnx",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "latex_experiments/neural_results",
    )
    parser.add_argument("--tag", default="adaptive_spectral_20260716")
    parser.add_argument("--threads", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    binary = args.binary.resolve()
    if not binary.is_file():
        raise FileNotFoundError(binary)
    for model in MODELS.values():
        if not model.is_file():
            raise FileNotFoundError(model)

    output = args.output_dir.resolve() / args.tag
    output.mkdir(parents=True, exist_ok=False)
    benchmark_csv = output / "benchmark.csv"
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = str(args.threads)
    manifest: dict[str, object] = {
        "created": datetime.now().astimezone().isoformat(),
        "binary": str(binary),
        "threads": args.threads,
        "models": {key: str(value) for key, value in MODELS.items()},
        "timing": "mean total PCG solve time; setup excluded",
        "cases": [],
        "failures": [],
    }

    def run_case(
        label: str,
        *,
        model: str,
        geometry: str,
        degree: int = 2,
        refinements: int = 2,
        split: int = 0,
        rank: int = 0,
        method: str = "exact",
        oversampling: int = 16,
        power: int = 4,
        num_run: int = 100,
        apply_repeats: int = 10_000,
        model_refinements: int = 2,
    ) -> None:
        record = {
            "label": label,
            "model": model,
            "geometry": geometry,
            "degree": degree,
            "refinements": refinements,
            "split": split,
            "rank": rank,
            "method": method,
            "oversampling": oversampling,
            "power": power,
            "num_run": num_run,
            "apply_repeats": apply_repeats,
        }
        manifest["cases"].append(record)  # type: ignore[union-attr]
        command = [
            str(binary),
            "--Geometry", geometry,
            "--SplitPatches", str(split),
            "--Degree", str(degree),
            "--Refinements", str(refinements),
            "--SquareDiscretization", "global",
            "--BoundaryConditions", "d",
            "--Primals", "c",
            "--Solver.Tolerance", "1e-8",
            "--Solver.MaxIterations", "1000",
            "--Solver.CalcEigenvalues",
            "--num_run", str(num_run),
            "--apply_repeats", str(apply_repeats),
            "--model", str(MODELS[model]),
            "--NeuralTransfer", "native",
            "--ModelDegree", "2",
            "--ModelRefinements", str(model_refinements),
            "--GlobalSpectralCorrectionRank", str(rank),
            "--GlobalSpectralCorrectionMethod", method,
            "--GlobalSpectralCorrectionOversampling", str(oversampling),
            "--GlobalSpectralCorrectionPower", str(power),
            "--DenseNeuralCache",
            "--DenseExactCache",
            "--benchmark_label", label,
            "--benchmark_csv", str(benchmark_csv),
            "--convergence_csv", str(output / f"{label}__convergence.csv"),
        ]
        print(label, flush=True)
        completed = subprocess.run(
            command,
            cwd=REPO / "build",
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        (output / f"{label}.log").write_text(
            completed.stdout, encoding="utf-8"
        )
        if completed.returncode:
            manifest["failures"].append(  # type: ignore[union-attr]
                {"label": label, "returncode": completed.returncode}
            )

    # Teapot: isolate ordinary fine-tuning, active local data, and correction rank.
    for model in ("diverse", "teapot_fine400", "teapot_active1", "teapot_active2"):
        for rank in (0, 8, 16, 24, 32, 40, 48, 64):
            run_case(
                f"teapot__{model}__exact_r{rank}",
                model=model,
                geometry="ieti_geom/teapot.xml",
                rank=rank,
            )

    # Matrix-free randomized Ritz quality sweep at fixed rank 32.
    for power in (0, 1, 2, 4, 6):
        run_case(
            f"teapot__teapot_active1__ritz_r32_q{power}",
            model="teapot_active1",
            geometry="ieti_geom/teapot.xml",
            rank=32,
            method="randomized",
            power=power,
        )

    # Control: a rank-32 update must not be able to hide a severely
    # out-of-distribution local model.
    for rank in (0, 32):
        run_case(
            f"teapot__yeti_mismatch__exact_r{rank}",
            model="yeti",
            geometry="ieti_geom/teapot.xml",
            rank=rank,
        )

    # Specialist in-distribution Yeti network.
    for rank in (0, 8, 16, 24, 32, 40):
        run_case(
            f"yeti__specialist__exact_r{rank}",
            model="yeti",
            geometry="domain2d/yeti_mp2.xml",
            rank=rank,
        )

    # Harder refinement with a model retrained at p=2, r=3.
    for rank in (0, 16, 32, 64, 96, 128, 192, 256):
        run_case(
            f"finegrid__finegrid__exact_r{rank}",
            model="finegrid",
            geometry="domain2d/yeti_mp2.xml",
            refinements=3,
            model_refinements=3,
            rank=rank,
            num_run=40,
            apply_repeats=5_000,
        )
    for power in (4, 6):
        run_case(
            f"finegrid__finegrid__ritz_r96_q{power}",
            model="finegrid",
            geometry="domain2d/yeti_mp2.xml",
            refinements=3,
            model_refinements=3,
            rank=96,
            method="randomized",
            oversampling=32,
            power=power,
            num_run=40,
            apply_repeats=5_000,
        )

    # One geometry-diverse checkpoint, including an entirely held-out family.
    geometry_cases = (
        ("yeti_k21", "domain2d/yeti_mp2.xml", 0),
        ("lake_k4", "domain2d/lake.xml", 1),
        ("lake_k16", "domain2d/lake.xml", 2),
        ("square_k4", "domain2d/square.xml", 1),
        ("square_k16", "domain2d/square.xml", 2),
        ("ldomain_k3_heldout", "domain2d/ldomain.xml", 0),
        ("ldomain_k12_heldout", "domain2d/ldomain.xml", 1),
        ("teapot_k32", "ieti_geom/teapot.xml", 0),
    )
    for name, geometry, split in geometry_cases:
        run_case(
            f"geometry__{name}__diverse_exact_r32",
            model="diverse",
            geometry=geometry,
            split=split,
            rank=32,
        )

    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    plotter = Path(__file__).with_name("plot_adaptive_spectral_study.py")
    plotted = subprocess.run(
        [os.environ.get("PYTHON", "python3"), str(plotter), str(output)],
        cwd=REPO,
        env=environment,
        check=False,
    )
    if plotted.returncode:
        manifest["failures"].append(  # type: ignore[union-attr]
            {"label": "plotting", "returncode": plotted.returncode}
        )
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return 1 if manifest["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
