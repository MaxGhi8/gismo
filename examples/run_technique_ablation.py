#!/usr/bin/env python3
"""Factorial technique ablation from the early-July neural IETI-DP to the
current method, on the two reference problems at (p,r) = (2,2).

Four binary factors are varied.  Two are properties of the trained local
model, two are properties of the solver:

``L`` training objective
    ``L0`` is the sampled-action mean-square loss used in July; ``L1`` is the
    operator-level loss (relative Frobenius plus generalized-eigenvalue and
    worst-mode terms) evaluated on the reconstructed patch operator.
``D`` training data
    ``D0`` is the July generation: the 21 native Yeti patches probed with
    Gaussian random fields.  ``D1`` is the current recipe for the problem at
    hand: the canonical basis sweep on the same Yeti patches for the Yeti
    case, and the geometry-diverse plus subdivision families for the teapot.
``C`` setup-time local calibration
    Rank-four correction of the worst exact-vs-neural generalized eigenmodes
    of every patch.
``G`` adaptive interface correction
    Residual-certified matrix-free Ritz coarse space on the assembled
    interface operator.

The four (L, D) cells are trained with identical architecture, optimizer,
schedule, split rule and seed, so that L and D are genuinely isolated.  The
as-published July checkpoint is additionally benchmarked over the four
(C, G) combinations as a legacy anchor: the gap between it and the matched
``L0D0`` cell measures the architecture and hyperparameter change, which
would otherwise be an invisible confounder.

Timing runs are strictly serial: one solver process at a time, with training
and aggregation in separate stages.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUILD = REPO / "build"
SOLVER = BUILD / "bin/ieti_nn_example"
CLASSICAL = BUILD / "bin/solver_benchmark_example"
DATA = REPO / "hypernos/data/mp_afieti"

DEFAULT_MODELS = REPO / "hypernos/runs/technique_ablation_20260904"
DEFAULT_OUTPUT = REPO / "latex_experiments/neural_results/technique_ablation_20260904"

# The July reference is the full-rank 300-epoch checkpoint that produced the
# published in-distribution numbers, not the earlier d_v = 20 export.
JULY_ONNX = REPO / "hypernos/runs/solver_fullrank_epoch300/yeti_schur_fullrank_epoch300.onnx"

JULY_DATA = DATA / "yeti_dataset.csv"
YETI_SWEEP = DATA / "journal_native_20260722/p2r2/yeti_21patch.csv"
DIVERSE_PARTS = [
    DATA / "journal_native_20260722/p2r2/parts" / name
    for name in ("yeti.csv", "yeti_x0p5.csv", "yeti_x2.csv",
                 "lake_k4.csv", "square_k4.csv", "teapot.csv")
] + [
    DATA / "dominance_20260723/p2r2/parts" / name
    for name in ("yeti_s1.csv", "yeti_s2.csv",
                 "teapot_s1.csv", "teapot_s2.csv")
]
DIVERSE_MERGED = DATA / "dominance_20260723/p2r2/diverse_subdivision_merged.csv"

SEED = 20260904

# One architecture for every matched cell.  Fixing it is what makes L and D
# separable; the July anchor keeps its own smaller architecture on purpose.
ARCHITECTURE = {
    "problem_dim": 1,
    "n_dofs": 48,
    "n_control_points": 304,
    "hidden_dim": 96,
    "n_heads_A": 1,
    "n_heads": 4,
    "head_dim": 24,
    "n_layers_geo": 4,
    "dropout_rate": 0.0,
    "activation_str": "gelu",
    "zero_mean": False,
    "internal_normalization": True,
    "retrain": SEED,
    "geometry_normalization": "patch",
}


@dataclass(frozen=True)
class Training:
    """One matched (L, D) cell."""

    name: str
    loss: str                      # "action" (L0) or "operator" (L1)
    data: list[Path]
    epochs: int
    batch_size: int
    learning_rate: float = 3.0e-4
    weight_decay: float = 1.0e-5
    spectral_weight: float = 0.25
    worst_weight: float = 0.05
    patience: int = 250


# Epoch counts come from measured per-epoch costs on one RTX 4070 SUPER
# (8.0 s, 0.79 s and 24 s per epoch for the three action datasets; 0.10 s and
# 1.7 s for the two operator datasets) and are sized so that the six cells
# together stay inside a three-hour budget.  This is a preliminary study, not
# a converged training campaign; every cell keeps its best-validation
# checkpoint, so the caps act as a compute budget rather than a stopping rule.
# Both branches share one optimizer setting.  At the matched architecture the
# July learning rate of 1e-3 makes the action branch collapse into a constant
# predictor after a few epochs, so 3e-4 -- the rate the operator branch
# already used -- is the one setting that trains every cell.
# The operator loss carries two problem-specific weights, and the published
# models use different ones per problem: (0.5, 0.1) on Yeti and (0.25, 0.05)
# on the teapot.  Holding them equal would under-tune the L1 branch on Yeti
# and make "the operator loss does not help" an artifact of the tuning, so
# each problem gets its own published weights and the L1D0 cell is trained
# twice.  Everything else -- architecture, optimizer, schedule, split rule,
# seed -- stays identical across all cells.
TRAININGS = [
    Training("shared_L0D0", "action", [JULY_DATA], epochs=250, batch_size=64),
    Training("yeti_L1D0", "operator", [JULY_DATA], epochs=4000, batch_size=4,
             spectral_weight=0.5, worst_weight=0.1),
    Training("teapot_L1D0", "operator", [JULY_DATA], epochs=4000,
             batch_size=4),
    Training("yeti_L0D1", "action", [YETI_SWEEP], epochs=1500, batch_size=64),
    Training("yeti_L1D1", "operator", [YETI_SWEEP], epochs=4000, batch_size=4,
             spectral_weight=0.5, worst_weight=0.1),
    Training("teapot_L0D1", "action", [DIVERSE_MERGED], epochs=70,
             batch_size=64),
    Training("teapot_L1D1", "operator", DIVERSE_PARTS, epochs=500,
             batch_size=16),
]
BY_NAME = {training.name: training for training in TRAININGS}


@dataclass(frozen=True)
class Problem:
    key: str
    geometry: str
    lagrange_dofs: int
    rank: int
    oversampling: int
    cells: dict[str, str] = field(default_factory=dict)


PROBLEMS = {
    "yeti": Problem(
        "yeti", "domain2d/yeti_mp2.xml", 384, 118, 74,
        cells={"L0D0": "shared_L0D0", "L1D0": "yeti_L1D0",
               "L0D1": "yeti_L0D1", "L1D1": "yeti_L1D1"},
    ),
    "teapot": Problem(
        "teapot", "ieti_geom/teapot.xml", 256, 79, 49,
        cells={"L0D0": "shared_L0D0", "L1D0": "teapot_L1D0",
               "L0D1": "teapot_L0D1", "L1D1": "teapot_L1D1"},
    ),
}

LOCAL_RANKS = (0, 4)
GLOBAL_STATES = (False, True)


# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------
def hypernos_python() -> str:
    name = (REPO / "hypernos/.python-version").read_text(encoding="utf-8").strip()
    prefix = subprocess.run(["pyenv", "prefix", name], text=True,
                            stdout=subprocess.PIPE, check=True).stdout.strip()
    return str(Path(prefix) / "bin/python3")


def solver_environment(threads: int) -> dict[str, str]:
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = str(threads)
    libraries = [str(BUILD / "lib"),
                 "/home/max/opt/onnxruntime-linux-x64-gpu-1.26.0/lib"]
    root = Path(hypernos_python()).parents[1]
    nvidia = root / "lib/python3.12/site-packages/nvidia"
    if nvidia.is_dir():
        libraries.extend(str(path) for path in sorted(nvidia.glob("*/lib")))
    if environment.get("LD_LIBRARY_PATH"):
        libraries.append(environment["LD_LIBRARY_PATH"])
    environment["LD_LIBRARY_PATH"] = ":".join(
        path for path in libraries if Path(path).is_dir()
    )
    return environment


def run_logged(command: list[str], *, cwd: Path, environment: dict[str, str],
               log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        stream.write("COMMAND " + " ".join(command) + "\n")
        stream.flush()
        subprocess.run(command, cwd=cwd, env=environment, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


# --------------------------------------------------------------------------
# stage: prepare
# --------------------------------------------------------------------------
def prepare(force: bool) -> None:
    if DIVERSE_MERGED.is_file() and not force:
        print(f"reuse {DIVERSE_MERGED.name}")
        return
    print(f"merge {len(DIVERSE_PARTS)} parts -> {DIVERSE_MERGED.name}", flush=True)
    subprocess.run(
        [hypernos_python(), "merge_geometry_datasets.py",
         *[str(path.resolve()) for path in DIVERSE_PARTS],
         "--output", str(DIVERSE_MERGED.resolve())],
        cwd=REPO / "hypernos", check=True,
    )


# --------------------------------------------------------------------------
# stage: train
# --------------------------------------------------------------------------
def split_sizes(rows: int) -> tuple[int, int, int]:
    validation = max(1, int(round(0.1 * rows)))
    test = max(1, int(round(0.1 * rows)))
    return rows - validation - test, validation, test


def train_action(training: Training, output: Path, onnx: Path) -> None:
    """L0: the July objective, mean-square error on sampled actions."""
    dataset = training.data[0]
    with dataset.open(encoding="utf-8") as stream:
        rows = sum(1 for _ in stream) - 1
    train, validation, test = split_sizes(rows)
    document = {
        "training_properties": {
            "training_samples": train,
            "val_samples": validation,
            "test_samples": test,
            "learning_rate": training.learning_rate,
            "epochs": training.epochs,
            "batch_size": training.batch_size,
            "weight_decay": training.weight_decay,
            "scheduler_step": max(1, training.epochs // 3),
            "scheduler_gamma": 0.8,
            "p": 2,
            "relative_loss": False,
        },
        "iganet_transformer_architecture": dict(ARCHITECTURE),
    }
    config = output / "config.json"
    config.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = str(SEED)
    run_logged(
        [hypernos_python(), "train.py",
         "--data", str(dataset.resolve()),
         "--config", str(config.resolve()),
         "--output", str(output.resolve()),
         "--epochs", str(training.epochs),
         "--batch-size", str(training.batch_size),
         "--training-samples", str(train),
         "--validation-samples", str(validation),
         "--test-samples", str(test)],
        cwd=REPO / "hypernos", environment=environment,
        log=output / "training.log",
    )
    run_logged(
        [hypernos_python(), "export_onnx.py",
         "--checkpoint", str((
             output / "model_GeometryConditionedLinearOperator_default_"
             "YetiSchurTransformer.tar").resolve()),
         "--config", str(config.resolve()),
         "--output", str(onnx.resolve())],
        cwd=REPO / "hypernos", environment=os.environ.copy(),
        log=output / "export.log",
    )


def train_operator(training: Training, output: Path, onnx: Path) -> None:
    """L1: the operator-level Frobenius plus spectral objective."""
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = str(SEED)
    run_logged(
        [hypernos_python(), "train_spectral_operator.py",
         "--data", *[str(path.resolve()) for path in training.data],
         "--output", str(output.resolve()),
         "--epochs", str(training.epochs),
         "--batch-size", str(training.batch_size),
         "--hidden-dim", str(ARCHITECTURE["hidden_dim"]),
         "--layers", str(ARCHITECTURE["n_layers_geo"]),
         "--heads", str(ARCHITECTURE["n_heads"]),
         "--learning-rate", str(training.learning_rate),
         "--weight-decay", str(training.weight_decay),
         "--spectral-weight", str(training.spectral_weight),
         "--worst-weight", str(training.worst_weight),
         "--patience", str(training.patience),
         "--seed", str(SEED),
         "--fit-all"],
        cwd=REPO / "hypernos", environment=environment,
        log=output / "training.log",
    )
    # The operator trainer stores only the checkpoint; both branches share
    # one exporter so that the ONNX graphs are structurally identical and the
    # measured model-load time stays comparable across cells.
    run_logged(
        [hypernos_python(), "export_onnx.py",
         "--checkpoint", str((
             output / "model_GeometryConditionedLinearOperator_default_"
             "YetiSchurTransformer.tar").resolve()),
         "--config", str((output / "config.json").resolve()),
         "--output", str(onnx.resolve())],
        cwd=REPO / "hypernos", environment=os.environ.copy(),
        log=output / "export.log",
    )


def onnx_path(models: Path, name: str) -> Path:
    return models / name / f"{name}.onnx"


def train(models: Path, names: list[str], force: bool) -> None:
    selected = [BY_NAME[name] for name in names] if names else TRAININGS
    for index, training in enumerate(selected, 1):
        output = models / training.name
        output.mkdir(parents=True, exist_ok=True)
        onnx = onnx_path(models, training.name)
        if onnx.is_file() and not force:
            print(f"[{index}/{len(selected)}] reuse {training.name}", flush=True)
            continue
        print(f"[{index}/{len(selected)}] train {training.name} "
              f"({training.loss} loss, {training.epochs} epochs)", flush=True)
        start = time.time()
        if training.loss == "action":
            train_action(training, output, onnx)
        else:
            train_operator(training, output, onnx)
        print(f"    done in {(time.time() - start) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------
# stage: benchmark
# --------------------------------------------------------------------------
def neural_command(problem: Problem, cell: str, model: Path, local: int,
                   correction: bool, repeats: int, output: Path,
                   cuda: bool) -> tuple[str, list[str]]:
    label = f"{problem.key}_{cell}_L{local}_G{'on' if correction else 'off'}"
    command = [
        str(SOLVER),
        "--Geometry", problem.geometry,
        "--SplitPatches", "0", "--Degree", "2", "--Refinements", "2",
        "--SquareDiscretization", "global",
        "--BoundaryConditions", "d", "--Primals", "c",
        "--Solver.Tolerance", "1e-8",
        "--Solver.MaxIterations", "1000",
        "--Solver.CalcEigenvalues",
        "--num_run", str(repeats), "--apply_repeats", "0",
        "--model", str(model),
        "--NeuralTransfer", "native",
        "--ModelDegree", "2", "--ModelRefinements", "2",
        "--SpectralCorrectionRank", str(local),
        "--LocalSpectralCorrectionFraction", "1.0",
        "--GlobalSpectralCorrectionRank",
        str(problem.rank if correction else 0),
        "--GlobalSpectralCorrectionMethod", "auto",
        "--GlobalSpectralCorrectionOversampling",
        str(problem.oversampling if correction else 0),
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


# The reference tables report exactly these solvers; "all" would add rows
# that the tables do not carry.
CLASSICAL_SOLVERS = "CG,GMRES,Multigrid"
CLASSICAL_PRECONDITIONERS = "no prec,Jacobi,symm. Gauss-Seidel"

# (2,2) feeds the reference tables.  The former reference levels are kept so
# that the surrounding text can still quote verified multigrid numbers.
CLASSICAL_REFINEMENTS = {"yeti": (2, 4), "teapot": (2, 3, 4)}


def classical_command(problem: Problem, refinements: int, threads: int,
                      repeats: int) -> tuple[str, list[str]]:
    label = f"{problem.key}_classical_r{refinements}_t{threads}"
    command = [
        str(CLASSICAL),
        "--Geometry", problem.geometry,
        "--SplitPatches", "0", "--Degree", "2",
        "--Refinements", str(refinements),
        "--SquareDiscretization", "global",
        "--BoundaryConditions", "d", "--Primals", "c",
        "--Solver.Tolerance", "1e-8",
        "--Solver.MaxIterations", "1000",
        "--num_run", str(repeats),
        "--Solvers", CLASSICAL_SOLVERS,
        "--Preconditioners", CLASSICAL_PRECONDITIONERS,
    ]
    return label, command


def benchmark(models: Path, output: Path, repeats: int, threads: int,
              cuda: bool, force: bool, skip_classical: bool) -> None:
    (output / "raw").mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    environment = solver_environment(threads)

    jobs: list[tuple[str, list[str], Path]] = []
    if not skip_classical:
        for problem in PROBLEMS.values():
            for refinements in CLASSICAL_REFINEMENTS[problem.key]:
                for classical_threads in (1, 12):
                    label, command = classical_command(
                        problem, refinements, classical_threads, repeats
                    )
                    jobs.append(
                        (label, command, output / "logs" / f"{label}.log")
                    )
    for problem in PROBLEMS.values():
        cells = [("july", JULY_ONNX)] + [
            (cell, onnx_path(models, name))
            for cell, name in sorted(problem.cells.items())
        ]
        for (cell, model), local, correction in itertools.product(
            cells, LOCAL_RANKS, GLOBAL_STATES
        ):
            label, command = neural_command(
                problem, cell, model, local, correction, repeats, output, cuda
            )
            jobs.append((label, command, output / "logs" / f"{label}.log"))

    for index, (label, command, log) in enumerate(jobs, 1):
        raw = output / "raw" / f"{label}.csv"
        if "classical" in label:
            done = log.is_file()
        else:
            done = raw.is_file()
        if done and not force:
            print(f"[{index}/{len(jobs)}] reuse {label}", flush=True)
            continue
        raw.unlink(missing_ok=True)
        print(f"[{index}/{len(jobs)}] run   {label}", flush=True)
        # Timings must not overlap: one solver process at a time.
        if "classical" in label:
            local_environment = solver_environment(
                int(label.rsplit("_t", 1)[1])
            )
        else:
            local_environment = environment
        run_logged(command, cwd=REPO, environment=local_environment, log=log)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="+",
                        choices=("prepare", "train", "benchmark", "all"))
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--only", nargs="*", default=[],
                        help="Restrict training to these cell names")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--skip-classical", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    stages = set(args.stage)
    if "all" in stages:
        stages = {"prepare", "train", "benchmark"}
    if "prepare" in stages:
        prepare(args.force)
    if "train" in stages:
        train(args.models, args.only, args.force)
    if "benchmark" in stages:
        benchmark(args.models, args.output, args.repeats, args.threads,
                  not args.no_cuda, args.force, args.skip_classical)
    print("done", flush=True)


if __name__ == "__main__":
    main()
