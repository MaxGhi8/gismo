#!/usr/bin/env python3
"""Reproduce the native-grid neural IETI-DP journal experiments.

The workflow has four explicit stages:

``data``
    Generate rich local Schur-action data at every reported (p,r).  The Yeti
    specialist data use exactly the 21 native Yeti patches.  The diverse data
    use several planar families plus the teapot, with common padding at each
    discretization.
``train``
    Train one full-rank SPD local model per discretization and export ONNX.
``benchmark``
    Run serial solve-only comparisons for Direct, GMRES+SGS, CG+SGS,
    scaled-Dirichlet IETI-DP, and neural IETI-DP with a matrix-free Ritz
    coarse correction.  Setup is retained in CSV but not used in paper plots.
``plot``
    Create the appendix scalability figures and compact LaTeX tables.

Every generated directory contains a manifest.  Existing datasets and models
are reused unless ``--force`` is supplied.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


REPO = Path(__file__).resolve().parents[1]
BUILD = REPO / "build"
DATA_BINARY = BUILD / "bin/ieti_dataset_generation_example"
NEURAL_BINARY = BUILD / "bin/ieti_nn_example"
SOLVER_BINARY = BUILD / "bin/solver_benchmark_example"
AUGMENT_SCRIPT = REPO / "hypernos/augment_spectral_probe_dataset.py"
DATA_ROOT = REPO / "hypernos/data/mp_afieti/journal_native_20260722"
MODEL_ROOT = REPO / "hypernos/runs/journal_native_20260722"
RESULT_ROOT = REPO / "latex_final/journal_results"


@dataclass(frozen=True)
class Discretization:
    key: str
    degree: int
    refinements: int
    max_local: int
    max_skeleton: int


DISCRETIZATIONS = (
    Discretization("p2r1", 2, 1, 88, 24),
    Discretization("p1r2", 1, 2, 270, 45),
    Discretization("p2r2", 2, 2, 304, 48),
    Discretization("p3r2", 3, 2, 340, 51),
    Discretization("p4r2", 4, 2, 378, 54),
    Discretization("p2r3", 2, 3, 1120, 96),
)
BY_KEY = {case.key: case for case in DISCRETIZATIONS}
BY_PR = {(case.degree, case.refinements): case for case in DISCRETIZATIONS}


@dataclass(frozen=True)
class GeometrySource:
    name: str
    geometry: str
    geometry_id: int
    patches: int
    split: int = 0
    stretch: float = 1.0


# These are the training families.  The L-domain is deliberately absent and
# is used only for a whole-family generalization test.
GENERAL_SOURCES = (
    GeometrySource("yeti", "domain2d/yeti_mp2.xml", 0, 21),
    GeometrySource("yeti_x0p5", "domain2d/yeti_mp2.xml", 1, 21, stretch=0.5),
    GeometrySource("yeti_x2", "domain2d/yeti_mp2.xml", 2, 21, stretch=2.0),
    GeometrySource("lake_k4", "domain2d/lake.xml", 10, 4, split=1),
    GeometrySource("square_k4", "domain2d/square.xml", 20, 4, split=1),
    GeometrySource("teapot", "ieti_geom/teapot.xml", 30, 32),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("data", "train", "benchmark", "plot", "all")
    )
    parser.add_argument(
        "--cases", nargs="*", choices=tuple(BY_KEY), default=list(BY_KEY)
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--specialist-epochs", type=int, default=300)
    parser.add_argument("--general-epochs", type=int, default=250)
    parser.add_argument(
        "--train-kinds",
        nargs="+",
        choices=("specialist", "general", "leave_teapot_out"),
        default=("specialist", "general", "leave_teapot_out"),
        help="Model families to train during the train stage",
    )
    parser.add_argument("--power", type=int, default=6)
    parser.add_argument("--rank-fraction", type=float, default=0.25)
    return parser.parse_args()


def runtime_environment(threads: int) -> dict[str, str]:
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = str(threads)
    libraries = [str(BUILD / "lib")]
    onnx_library = Path("/home/max/opt/onnxruntime-linux-x64-gpu-1.26.0/lib")
    if onnx_library.is_dir():
        libraries.append(str(onnx_library))
    old = environment.get("LD_LIBRARY_PATH")
    if old:
        libraries.append(old)
    environment["LD_LIBRARY_PATH"] = ":".join(libraries)
    return environment


def hypernos_python() -> str:
    """Return the interpreter selected by hypernos/.python-version."""

    override = os.environ.get("HYPERNOS_PYTHON")
    if override:
        return override
    environment_name = (REPO / "hypernos/.python-version").read_text(
        encoding="utf-8"
    ).strip()
    completed = subprocess.run(
        ["pyenv", "prefix", environment_name],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    interpreter = Path(completed.stdout.strip()) / "bin/python3"
    if not interpreter.is_file():
        raise FileNotFoundError(interpreter)
    return str(interpreter)


def run_logged(
    command: list[str], *, cwd: Path, environment: dict[str, str], log: Path
) -> str:
    log.parent.mkdir(parents=True, exist_ok=True)
    print(" ".join(command), flush=True)
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    log.write_text(completed.stdout, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(
            f"Command failed with status {completed.returncode}; see {log}"
        )
    return completed.stdout


def csv_shape(path: Path) -> dict[str, int]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        rows = sum(1 for _ in reader)
    return {
        "rows": rows,
        "columns": len(header),
        "geometry_tokens": sum(name.startswith("geom_") for name in header) // 4,
        "skeleton_dofs": sum(name.startswith("dirichlet_") for name in header),
        "bytes": path.stat().st_size,
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_command(
    case: Discretization,
    source: GeometrySource,
    output: Path,
    samples: int,
    seed: int,
) -> list[str]:
    return [
        str(DATA_BINARY),
        "--Geometry", source.geometry,
        "--SplitPatches", str(source.split),
        "--StretchGeometry", str(source.stretch),
        "--Degree", str(case.degree),
        "--Refinements", str(case.refinements),
        "--SquareDiscretization", "global",
        "--BoundaryConditions", "d",
        "--NumSamples", str(samples),
        "--seed", str(seed),
        "--probeType", "rich",
        "--grfLength", "0.08",
        "--grfSigma", "1.0",
        "--grfJitter", "1e-10",
        "--normalizeProbes",
        "--geometryId", str(source.geometry_id),
        "--PaddingLocal", str(case.max_local),
        "--PaddingSkeleton", str(case.max_skeleton),
        "--out", str(output),
    ]


def merge_csv(inputs: Iterable[Path], output: Path) -> None:
    command = [
        sys.executable,
        str(REPO / "hypernos/merge_geometry_datasets.py"),
        *map(str, inputs),
        "--output", str(output),
    ]
    subprocess.run(command, cwd=REPO, check=True)


def generate_data(cases: list[str], force: bool, threads: int) -> None:
    environment = runtime_environment(threads)
    manifest_path = DATA_ROOT / "manifest.json"
    indexed: dict[str, dict[str, object]] = {}
    if manifest_path.is_file() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        for record in existing.get("discretizations", []):
            indexed[record["key"]] = record
    manifest: dict[str, object] = {
        "created": datetime.now().astimezone().isoformat(),
        "seed": 20260722,
        "probe_profile": (
            "rich: one complete canonical-basis sweep per local skeleton, "
            "then alternating physical GRF and IID unit-norm probes"
        ),
        "grf_length": 0.08,
        "discretizations": [],
    }
    for key in cases:
        case = BY_KEY[key]
        case_dir = DATA_ROOT / key
        parts = case_dir / "parts"
        parts.mkdir(parents=True, exist_ok=True)
        rows_per_patch = 2 * case.max_skeleton

        yeti = case_dir / "yeti_21patch.csv"
        yeti_source = GENERAL_SOURCES[0]
        if force or not yeti.is_file():
            run_logged(
                dataset_command(
                    case,
                    yeti_source,
                    yeti,
                    rows_per_patch * yeti_source.patches,
                    20260722,
                ),
                cwd=BUILD,
                environment=environment,
                log=case_dir / "yeti_generation.log",
            )

        general_parts: list[Path] = []
        for source in GENERAL_SOURCES:
            output = parts / f"{source.name}.csv"
            general_parts.append(output)
            if force or not output.is_file():
                run_logged(
                    dataset_command(
                        case,
                        source,
                        output,
                        rows_per_patch * source.patches,
                        20260722 + source.geometry_id,
                    ),
                    cwd=BUILD,
                    environment=environment,
                    log=parts / f"{source.name}.log",
                )

        general = case_dir / "geometry_diverse.csv"
        if force or not general.is_file():
            merge_csv(general_parts, general)

        files = {"yeti": yeti, "general": general}
        if key == "p2r2":
            leave_teapot = case_dir / "geometry_diverse_leave_teapot_out.csv"
            if force or not leave_teapot.is_file():
                merge_csv(general_parts[:-1], leave_teapot)
            files["leave_teapot_out"] = leave_teapot

        record = {
            **asdict(case),
            "rows_per_patch": rows_per_patch,
            "training_geometry_families": [asdict(source) for source in GENERAL_SOURCES],
            "files": {
                name: {
                    "path": str(path.resolve()),
                    **csv_shape(path),
                    "sha256": sha256(path),
                }
                for name, path in files.items()
            },
        }
        indexed[key] = record
        (case_dir / "manifest.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    manifest["discretizations"] = [indexed[key] for key in sorted(indexed)]
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def split_sizes(rows: int) -> tuple[int, int, int]:
    validation = max(1, rows // 10)
    test = max(1, rows // 10)
    training = rows - validation - test
    return training, validation, test


def config_document(
    case: Discretization,
    rows: int,
    epochs: int,
    batch_size: int,
    seed: int,
    geometry_normalization: str,
    learning_rate: float,
    weight_decay: float,
) -> dict[str, object]:
    training, validation, test = split_sizes(rows)
    compatible_heads = next(
        heads for heads in range(min(4, case.max_skeleton), 0, -1)
        if case.max_skeleton % heads == 0
    )
    return {
        "training_properties": {
            "training_samples": training,
            "val_samples": validation,
            "test_samples": test,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch_size": batch_size,
            "weight_decay": weight_decay,
            "scheduler_step": max(20, epochs // 3),
            "scheduler_gamma": 0.8,
            "p": 2,
            "relative_loss": geometry_normalization == "channel",
        },
        "iganet_transformer_architecture": {
            "problem_dim": 1,
            "n_dofs": case.max_skeleton,
            "n_control_points": case.max_local,
            "hidden_dim": case.max_skeleton,
            "n_heads_A": 1,
            "n_heads": compatible_heads,
            "head_dim": case.max_skeleton // compatible_heads,
            "n_layers_geo": 2 if case.max_local > 500 else 3,
            "dropout_rate": 0.0,
            "activation_str": "gelu",
            "zero_mean": False,
            "internal_normalization": True,
            "retrain": seed,
            "geometry_normalization": geometry_normalization,
        },
    }


def train_one(
    case: Discretization,
    kind: str,
    dataset: Path,
    epochs: int,
    force: bool,
    initial_checkpoint: Path | None = None,
) -> dict[str, object]:
    output = MODEL_ROOT / f"{kind}_{case.key}"
    output.mkdir(parents=True, exist_ok=True)
    onnx = output / f"{kind}_{case.key}.onnx"
    checkpoint = output / "model_GeometryConditionedLinearOperator_default_YetiSchurTransformer.tar"
    shape = csv_shape(dataset)
    batch_size = 16 if case.max_local > 500 else 64
    seed = 41 if kind.startswith("specialist") else (
        43 if kind.startswith("general") else 47
    )
    geometry_normalization = (
        "pointwise" if kind.startswith("specialist") else "channel"
    )
    learning_rate = 2.0e-5 if initial_checkpoint is not None else 1.0e-3
    weight_decay = 5.0e-5 if initial_checkpoint is not None else 1.0e-4
    document = config_document(
        case,
        shape["rows"],
        epochs,
        batch_size,
        seed,
        geometry_normalization,
        learning_rate,
        weight_decay,
    )
    # Relative scaling balances heterogeneous geometry families during the
    # seed fit.  Active probes already target selected spectral modes, for
    # which the validated low-rate continuation uses the absolute action loss.
    document["training_properties"]["relative_loss"] = (
        geometry_normalization == "channel" and initial_checkpoint is None
    )
    config = output / "config.json"
    config.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    if force and checkpoint.exists():
        checkpoint.unlink()
    if force and onnx.exists():
        onnx.unlink()
    if not checkpoint.is_file():
        training, validation, test = split_sizes(shape["rows"])
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = str(seed)
        command = [
                hypernos_python(),
                "train.py",
                "--data", str(dataset.resolve()),
                "--config", str(config.resolve()),
                "--output", str(output.resolve()),
                "--epochs", str(epochs),
                "--batch-size", str(batch_size),
                "--training-samples", str(training),
                "--validation-samples", str(validation),
                "--test-samples", str(test),
                "--auto-shapes",
                "--full-rank",
            ]
        if initial_checkpoint is not None:
            command += ["--checkpoint", str(initial_checkpoint.resolve())]
        run_logged(
            command,
            cwd=REPO / "hypernos",
            environment=environment,
            log=output / "training.log",
        )
    if not onnx.is_file():
        run_logged(
            [
                hypernos_python(),
                "export_onnx.py",
                "--checkpoint", str(checkpoint.resolve()),
                "--config", str(config.resolve()),
                "--output", str(onnx.resolve()),
            ],
            cwd=REPO / "hypernos",
            environment=os.environ.copy(),
            log=output / "export.log",
        )
    onnx_data = Path(str(onnx) + ".data")
    return {
        "kind": kind,
        "discretization": case.key,
        "dataset": str(dataset.resolve()),
        "dataset_sha256": sha256(dataset),
        "config": str(config.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "onnx": str(onnx.resolve()),
        "onnx_sha256": sha256(onnx),
        "onnx_external_data": str(onnx_data.resolve()) if onnx_data.is_file() else None,
        "onnx_external_data_sha256": sha256(onnx_data) if onnx_data.is_file() else None,
        "epochs": epochs,
        "batch_size": batch_size,
        "splits": split_sizes(shape["rows"]),
        "initial_checkpoint": (
            str(initial_checkpoint.resolve()) if initial_checkpoint is not None else None
        ),
    }


def train_geometry_model(
    case: Discretization,
    final_kind: str,
    raw_dataset: Path,
    total_epochs: int,
    force: bool,
) -> dict[str, object]:
    """Train, add worst-mode probes, and continue on the augmented data."""
    seed_kind = f"{final_kind}_seed"
    seed_epochs = max(1, 3 * total_epochs // 5)
    active_epochs = max(1, total_epochs - seed_epochs)
    seed_record = train_one(
        case, seed_kind, raw_dataset, seed_epochs, force
    )
    active_dataset = raw_dataset.with_name(raw_dataset.stem + "_active.csv")
    if force and active_dataset.is_file():
        active_dataset.unlink()
    if not active_dataset.is_file():
        run_logged(
            [
                hypernos_python(),
                str(AUGMENT_SCRIPT),
                "--data", str(raw_dataset.resolve()),
                "--checkpoint", str(seed_record["checkpoint"]),
                "--config", str(seed_record["config"]),
                "--output", str(active_dataset.resolve()),
                "--modes-per-patch", "12",
                "--probes-per-patch", "32",
                "--seed", "20260722",
            ],
            cwd=REPO / "hypernos",
            environment=os.environ.copy(),
            log=MODEL_ROOT / f"{seed_kind}_{case.key}" / "augmentation.log",
        )
    record = train_one(
        case,
        final_kind,
        active_dataset,
        active_epochs,
        force,
        initial_checkpoint=Path(str(seed_record["checkpoint"])),
    )
    record["training_stages"] = {
        "seed_epochs": seed_epochs,
        "active_epochs": active_epochs,
        "active_modes_per_patch": 12,
        "active_probes_per_patch": 32,
        "seed_checkpoint_sha256": sha256(Path(str(seed_record["checkpoint"]))),
        "raw_dataset_sha256": sha256(raw_dataset),
    }
    return record


def train_models(
    cases: list[str],
    force: bool,
    specialist_epochs: int,
    general_epochs: int,
    kinds: Iterable[str],
) -> None:
    manifest_path = MODEL_ROOT / "manifest.json"
    selected = set(kinds)
    indexed: dict[tuple[str, str], dict[str, object]] = {}
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        for record in existing.get("models", []):
            indexed[(record["kind"], record["discretization"])] = record
    for key in cases:
        case = BY_KEY[key]
        data = DATA_ROOT / key
        if "specialist" in selected:
            record = train_one(
                case, "specialist", data / "yeti_21patch.csv",
                specialist_epochs, force,
            )
            indexed[("specialist", key)] = record
        if "general" in selected:
            record = train_geometry_model(
                case, "general", data / "geometry_diverse.csv",
                general_epochs, force,
            )
            indexed[("general", key)] = record
        if key == "p2r2" and "leave_teapot_out" in selected:
            record = train_geometry_model(
                case, "leave_teapot_out",
                data / "geometry_diverse_leave_teapot_out.csv",
                general_epochs, force,
            )
            indexed[("leave_teapot_out", key)] = record
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "created": datetime.now().astimezone().isoformat(),
                "models": [indexed[key] for key in sorted(indexed)],
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


BASELINE_ROW = re.compile(
    r"^(?P<name>.+?)\s+(?P<setup>\d+\.\d+)\s+(?P<solve>\d+\.\d+)\s+"
    r"(?P<iters>-|\d+)\s+(?P<error>(?:nan|[0-9.eE+\-]+))\s+(?P<conv>yes|NO)\s*$"
)
DOFS = re.compile(r"(\d+)\s+coupled dofs")
PATCHES = re.compile(r"^(\d+)\s+patches")
IETI_SIZE = re.compile(r"IETI sizes:\s*(\d+)\s+Lagrange multipliers")


def baseline_records(text: str) -> tuple[dict[str, int], list[dict[str, object]]]:
    metadata: dict[str, int] = {}
    records: list[dict[str, object]] = []
    for line in text.splitlines():
        if match := DOFS.search(line):
            metadata["dofs"] = int(match.group(1))
        if match := PATCHES.match(line.strip()):
            metadata["patches"] = int(match.group(1))
        if match := IETI_SIZE.search(line):
            metadata["lagrange_dofs"] = int(match.group(1))
        if match := BASELINE_ROW.match(line.rstrip()):
            records.append({
                "method": match.group("name").strip(),
                "setup_s": float(match.group("setup")),
                "solve_s": float(match.group("solve")),
                "solve_std_s": "",
                "iterations": "" if match.group("iters") == "-" else int(match.group("iters")),
                "converged": match.group("conv") == "yes",
                "source": "solver_benchmark_example",
            })
    required = {
        "Direct (Cholesky)",
        "CG + symm. Gauss-Seidel",
        "GMRES + symm. Gauss-Seidel",
    }
    found = {record["method"] for record in records}
    if not required <= found:
        raise ValueError(f"Missing baseline rows: {sorted(required - found)}")
    return metadata, [record for record in records if record["method"] in required]


def read_neural_csv(path: Path, label: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [row for row in csv.DictReader(stream) if row["benchmark_label"] == label]


def model_path(kind: str, case: Discretization) -> Path:
    path = MODEL_ROOT / f"{kind}_{case.key}" / f"{kind}_{case.key}.onnx"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


@dataclass(frozen=True)
class SolveCase:
    domain: str
    sweep: str
    value: int
    geometry: str
    degree: int
    refinements: int
    split: int
    model_kind: str

    @property
    def key(self) -> str:
        return (
            f"{self.domain}__{self.sweep}{self.value}__"
            f"p{self.degree}r{self.refinements}s{self.split}"
        )


def solve_cases() -> list[SolveCase]:
    cases: list[SolveCase] = []
    domains = (
        ("yeti", "domain2d/yeti_mp2.xml", "specialist"),
        ("teapot", "ieti_geom/teapot.xml", "general"),
    )
    for domain, geometry, kind in domains:
        for refinement in (1, 2, 3):
            cases.append(SolveCase(
                domain, "refinement", refinement, geometry,
                2, refinement, 0, kind,
            ))
        for degree in (1, 2, 3, 4):
            cases.append(SolveCase(
                domain, "degree", degree, geometry,
                degree, 2, 0, kind,
            ))
        split_values = (0, 1, 2)
        for split in split_values:
            cases.append(SolveCase(
                domain, "patches", split, geometry,
                2, 2, split, kind,
            ))
    return cases


def run_native_case(
    case: SolveCase,
    repeats: int,
    power: int,
    rank_fraction: float,
    environment: dict[str, str],
    output: Path,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    baseline_log = output / "logs" / f"{case.key}__baseline.log"
    baseline = run_logged(
        [
            str(SOLVER_BINARY),
            "--Geometry", case.geometry,
            "--SplitPatches", str(case.split),
            "--Degree", str(case.degree),
            "--Refinements", str(case.refinements),
            "--SquareDiscretization", "global",
            "--BoundaryConditions", "d",
            "--Primals", "c",
            "--Solver.Tolerance", "1e-8",
            "--Solver.MaxIterations", "1000",
            "--Solvers", "CG,GMRES",
            "--Preconditioners", "symm. Gauss-Seidel",
            "--num_run", str(repeats),
        ],
        cwd=BUILD,
        environment=environment,
        log=baseline_log,
    )
    metadata, rows = baseline_records(baseline)
    lagrange = metadata["lagrange_dofs"]
    rank = max(1, min(96, lagrange - 1, math.ceil(rank_fraction * lagrange)))
    oversampling = max(8, rank // 2)

    discretization = BY_PR[(case.degree, case.refinements)]
    benchmark_csv = output / "neural_benchmark.csv"
    convergence = output / "convergence" / f"{case.key}.csv"
    convergence.parent.mkdir(parents=True, exist_ok=True)
    neural_log = output / "logs" / f"{case.key}__neural.log"
    run_logged(
        [
            str(NEURAL_BINARY),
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
            "--apply_repeats", "2000",
            "--model", str(model_path(case.model_kind, discretization)),
            "--NeuralTransfer", "native",
            "--ModelDegree", str(case.degree),
            "--ModelRefinements", str(case.refinements),
            "--GlobalSpectralCorrectionRank", str(rank),
            "--GlobalSpectralCorrectionMethod", "randomized-mf",
            "--GlobalSpectralCorrectionOversampling", str(oversampling),
            "--GlobalSpectralCorrectionPower", str(power),
            "--DenseNeuralCache",
            "--DenseExactCache",
            "--benchmark_label", case.key,
            "--benchmark_csv", str(benchmark_csv),
            "--convergence_csv", str(convergence),
        ],
        cwd=BUILD,
        environment=environment,
        log=neural_log,
    )
    neural_rows = read_neural_csv(benchmark_csv, case.key)
    for row in neural_rows:
        method = row["method"]
        if method == "scaled Dirichlet":
            rows.append({
                "method": "IETI-DP",
                "setup_s": float(row["prec_setup_s"]),
                "solve_s": float(row["solve_mean_s"]),
                "solve_std_s": float(row["solve_std_s"]),
                "iterations": int(row["iterations"]),
                "converged": row["converged"] == "1",
                "source": "ieti_nn_example",
            })
        elif method.startswith("neural"):
            rows.append({
                "method": "Neural IETI-DP",
                "setup_s": float(row["prec_setup_s"]),
                "solve_s": float(row["solve_mean_s"]),
                "solve_std_s": float(row["solve_std_s"]),
                "iterations": int(row["iterations"]),
                "converged": row["converged"] == "1",
                "source": "ieti_nn_example",
            })
    if {row["method"] for row in rows} != {
        "Direct (Cholesky)", "CG + symm. Gauss-Seidel",
        "GMRES + symm. Gauss-Seidel", "IETI-DP", "Neural IETI-DP",
    }:
        raise ValueError(f"Incomplete unified table for {case.key}")
    for row in rows:
        row.update({
            "case": case.key,
            "domain": case.domain,
            "sweep": case.sweep,
            "value": case.value,
            "geometry": case.geometry,
            "degree": case.degree,
            "refinements": case.refinements,
            "split": case.split,
            "dofs": metadata["dofs"],
            "patches": metadata["patches"],
            "lagrange_dofs": lagrange,
            "correction_rank": rank if row["method"] == "Neural IETI-DP" else "",
            "correction_power": power if row["method"] == "Neural IETI-DP" else "",
        })
    return rows, {
        "case": asdict(case),
        "dofs": metadata["dofs"],
        "patches": metadata["patches"],
        "lagrange_dofs": lagrange,
        "correction_rank": rank,
        "correction_oversampling": oversampling,
        "correction_power": power,
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_projection_and_geometry_controls(
    repeats: int, environment: dict[str, str], output: Path
) -> None:
    benchmark = output / "control_benchmark.csv"
    rows: list[dict[str, object]] = []

    def run_control(
        label: str,
        geometry: str,
        degree: int,
        refinements: int,
        model_kind: str,
        model_case: Discretization,
        transfer: str = "native",
        split: int = 0,
        native_blend: float = 0.0,
    ) -> None:
        convergence = output / "convergence" / f"{label}.csv"
        command = [
            str(NEURAL_BINARY),
            "--Geometry", geometry,
            "--SplitPatches", str(split),
            "--Degree", str(degree),
            "--Refinements", str(refinements),
            "--SquareDiscretization", "global",
            "--BoundaryConditions", "d",
            "--Primals", "c",
            "--Solver.Tolerance", "1e-8",
            "--Solver.MaxIterations", "1000",
            "--num_run", str(repeats),
            "--apply_repeats", "2000",
            "--model", str(model_path(model_kind, model_case)),
            "--NeuralTransfer", transfer,
            "--ModelDegree", str(model_case.degree),
            "--ModelRefinements", str(model_case.refinements),
            "--NativeJacobiBlend", str(native_blend),
            "--DenseNeuralCache",
            "--DenseExactCache",
            "--benchmark_label", label,
            "--benchmark_csv", str(benchmark),
            "--convergence_csv", str(convergence),
        ]
        if transfer != "native":
            command += [
                "--TransferSmoother", "jacobi",
                "--TransferJacobiScale", "0.75",
                "--ProjectorNeighbors", "4",
                "--ProjectorPower", "2",
            ]
        run_logged(
            command,
            cwd=BUILD,
            environment=environment,
            log=output / "logs" / f"{label}.log",
        )
        for row in read_neural_csv(benchmark, label):
            if row["method"] == "none":
                continue
            rows.append({
                "case": label,
                "geometry": geometry,
                "degree": degree,
                "refinements": refinements,
                "model_kind": model_kind,
                "model_discretization": model_case.key,
                "transfer": transfer,
                "method": row["method"],
                "solve_s": float(row["solve_mean_s"]),
                "solve_std_s": float(row["solve_std_s"]),
                "iterations": int(row["iterations"]),
                "condition_estimate": float(row["condition_estimate"]),
                "setup_s": float(row["prec_setup_s"]),
                "converged": row["converged"] == "1",
            })

    coarse = BY_KEY["p2r2"]
    for target_key in ("p2r3", "p3r2", "p4r2"):
        target = BY_KEY[target_key]
        run_control(
            f"projection__{target_key}", "domain2d/yeti_mp2.xml",
            target.degree, target.refinements, "specialist", coarse, "idw",
        )
        run_control(
            f"native__{target_key}", "domain2d/yeti_mp2.xml",
            target.degree, target.refinements, "specialist", target,
        )
        run_control(
            f"native_jacobi__{target_key}", "domain2d/yeti_mp2.xml",
            target.degree, target.refinements, "specialist", target,
            native_blend=0.75,
        )

    geometry_cases = (
        ("yeti", "domain2d/yeti_mp2.xml", 0),
        ("teapot", "ieti_geom/teapot.xml", 0),
        ("lake_k4", "domain2d/lake.xml", 1),
        ("square_k4", "domain2d/square.xml", 1),
        ("ldomain_k3", "domain2d/ldomain.xml", 0),
        ("ldomain_k12", "domain2d/ldomain.xml", 1),
    )
    for name, geometry, split in geometry_cases:
        for kind in ("specialist", "general"):
            run_control(
                f"geometry__{name}__{kind}", geometry, 2, 2,
                kind, coarse, split=split,
            )
        if name == "teapot":
            run_control(
                "geometry__teapot__leave_teapot_out", geometry, 2, 2,
                "leave_teapot_out", coarse,
            )
    write_csv(output / "controls.csv", rows)


def run_rank_ablation(
    reference_rows: list[dict[str, object]],
    repeats: int,
    power: int,
    environment: dict[str, str],
    output: Path,
) -> None:
    benchmark_csv = output / "rank_benchmark.csv"
    records: list[dict[str, object]] = []
    domains = (
        ("yeti", "domain2d/yeti_mp2.xml", "specialist"),
        ("teapot", "ieti_geom/teapot.xml", "general"),
    )
    discretization = BY_KEY["p2r2"]
    for domain, geometry, kind in domains:
        reference = next(
            row for row in reference_rows
            if row["domain"] == domain
            and row["degree"] == 2
            and row["refinements"] == 2
            and row["split"] == 0
        )
        lagrange = int(reference["lagrange_dofs"])
        ranks = sorted({
            0,
            min(96, lagrange - 1, math.ceil(lagrange / 16)),
            min(96, lagrange - 1, math.ceil(lagrange / 8)),
            min(96, lagrange - 1, math.ceil(lagrange / 4)),
            min(96, lagrange - 1),
        })
        for rank in ranks:
            label = f"rank__{domain}__q{rank}"
            oversampling = max(8, rank // 2)
            command = [
                str(NEURAL_BINARY),
                "--Geometry", geometry,
                "--Degree", "2",
                "--Refinements", "2",
                "--SquareDiscretization", "global",
                "--BoundaryConditions", "d",
                "--Primals", "c",
                "--Solver.Tolerance", "1e-8",
                "--Solver.MaxIterations", "1000",
                "--num_run", str(repeats),
                "--apply_repeats", "2000",
                "--model", str(model_path(kind, discretization)),
                "--NeuralTransfer", "native",
                "--ModelDegree", "2",
                "--ModelRefinements", "2",
                "--GlobalSpectralCorrectionRank", str(rank),
                "--GlobalSpectralCorrectionMethod", "randomized-mf",
                "--GlobalSpectralCorrectionOversampling", str(oversampling),
                "--GlobalSpectralCorrectionPower", str(power),
                "--ClassicalGlobalCorrection",
                "--DenseNeuralCache",
                "--DenseExactCache",
                "--benchmark_label", label,
                "--benchmark_csv", str(benchmark_csv),
            ]
            run_logged(
                command,
                cwd=BUILD,
                environment=environment,
                log=output / "logs" / f"{label}.log",
            )
            variants = [
                ("neural", row)
                for row in read_neural_csv(benchmark_csv, label)
                if row["method"].startswith("neural")
            ] + [
                ("classical", row)
                for row in read_neural_csv(benchmark_csv, label)
                if row["method"].startswith("scaled Dirichlet + global")
            ]
            if {name for name, _ in variants} != {"neural", "classical"}:
                raise ValueError(f"Incomplete correction ablation for {label}")
            for preconditioner, row in variants:
                records.append({
                    "domain": domain,
                    "preconditioner": preconditioner,
                    "lagrange_dofs": lagrange,
                    "rank": rank,
                    "rank_fraction": rank / lagrange,
                    "solve_s": float(row["solve_mean_s"]),
                    "solve_std_s": float(row["solve_std_s"]),
                    "iterations": int(row["iterations"]),
                    "converged": row["converged"],
                })
    write_csv(output / "rank_ablation.csv", records)


def benchmark(
    threads: int,
    repeats: int,
    power: int,
    rank_fraction: float,
    force: bool,
) -> None:
    if force and RESULT_ROOT.exists():
        shutil.rmtree(RESULT_ROOT)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    environment = runtime_environment(threads)
    unified: list[dict[str, object]] = []
    cases_manifest: list[dict[str, object]] = []
    for case in solve_cases():
        print(f"\n[{case.key}]", flush=True)
        rows, record = run_native_case(
            case, repeats, power, rank_fraction, environment, RESULT_ROOT
        )
        unified.extend(rows)
        cases_manifest.append(record)
    write_csv(RESULT_ROOT / "scalability.csv", unified)
    run_projection_and_geometry_controls(repeats, environment, RESULT_ROOT)
    run_rank_ablation(unified, repeats, power, environment, RESULT_ROOT)
    (RESULT_ROOT / "manifest.json").write_text(
        json.dumps(
            {
                "created": datetime.now().astimezone().isoformat(),
                "hardware": "AMD Ryzen 5 7600; serial runs",
                "threads": threads,
                "repeats": repeats,
                "tolerance": 1.0e-8,
                "timing": "mean complete solve; all setup excluded from solve_s",
                "neural_correction": {
                    "method": "randomized-mf",
                    "rank_fraction": rank_fraction,
                    "rank_cap": 96,
                    "krylov_depth": power + 1,
                    "cli_power_parameter": power,
                },
                "controls": {
                    "projection": "controls.csv",
                    "geometry_generalization": "controls.csv",
                    "rank_sensitivity": "rank_ablation.csv",
                },
                "models": json.loads((MODEL_ROOT / "manifest.json").read_text()),
                "cases": cases_manifest,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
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


def read_dicts(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def select_unique_sweep(
    rows: list[dict[str, str]], domain: str, sweep: str
) -> list[dict[str, str]]:
    selected = [row for row in rows if row["domain"] == domain and row["sweep"] == sweep]
    # Reference configurations occur in more than one sweep by design; inside
    # one sweep each (value,method) is unique.
    unique: dict[tuple[int, str], dict[str, str]] = {}
    for row in selected:
        unique[(int(row["value"]), row["method"])] = row
    return list(unique.values())


def plot_scalability(rows: list[dict[str, str]], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    for domain in ("yeti", "teapot"):
        sweeps = ("refinement", "degree", "patches")
        for sweep in sweeps:
            selected = select_unique_sweep(rows, domain, sweep)
            if not selected:
                continue
            figure, axes = plt.subplots(
                1, 2, figsize=(10.4, 4.0), constrained_layout=True
            )
            for method in PLOT_NAMES:
                method_rows = sorted(
                    (row for row in selected if row["method"] == method),
                    key=lambda row: int(row["value"]),
                )
                if not method_rows:
                    continue
                x = [
                    int(row["patches"]) if sweep == "patches" else int(row["value"])
                    for row in method_rows
                ]
                solve_ms = [1.0e3 * float(row["solve_s"]) for row in method_rows]
                axes[0].plot(
                    x, solve_ms, label=PLOT_NAMES[method], color=COLORS[method],
                    marker=MARKERS[method], linewidth=2.0, markersize=7,
                )
                if method != "Direct (Cholesky)":
                    axes[1].plot(
                        x, [int(row["iterations"]) for row in method_rows],
                        label=PLOT_NAMES[method], color=COLORS[method],
                        marker=MARKERS[method], linewidth=2.0, markersize=7,
                    )
            xlabel = {
                "refinement": "refinement level r",
                "degree": "spline degree p",
                "patches": "number of patches K",
            }[sweep]
            axes[0].set(xlabel=xlabel, ylabel="solve-only time [ms]")
            axes[1].set(xlabel=xlabel, ylabel="iterations")
            axes[0].set_yscale("log")
            axes[1].set_yscale("log")
            if sweep == "patches":
                axes[0].set_xscale("log", base=4)
                axes[1].set_xscale("log", base=4)
            for axis in axes:
                axis.grid(True, which="both", alpha=0.25)
            handles, labels = axes[0].get_legend_handles_labels()
            figure.legend(handles, labels, loc="outside lower center", ncol=5)
            stem = output / f"{domain}_{sweep}_scalability"
            figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
            figure.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
            plt.close(figure)


def plot_reference_convergence(result_root: Path, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), constrained_layout=True)
    for axis, domain in zip(axes, ("yeti", "teapot"), strict=True):
        path = result_root / "convergence" / f"{domain}__refinement2__p2r2s0.csv"
        rows = read_dicts(path)
        methods: dict[str, list[dict[str, str]]] = {}
        for row in rows:
            methods.setdefault(row["method"], []).append(row)
        for method, label, color in (
            ("scaled Dirichlet", "IETI-DP", COLORS["IETI-DP"]),
            ("none", "IETI-DP, no preconditioner", "#999999"),
        ):
            values = methods.get(method, [])
            if not values:
                continue
            initial = float(values[0]["residual"])
            axis.semilogy(
                [int(row["iteration"]) for row in values],
                [float(row["residual"]) / initial for row in values],
                label=label, color=color, linewidth=2.0,
            )
        neural_name = next(name for name in methods if name.startswith("neural"))
        values = methods[neural_name]
        initial = float(values[0]["residual"])
        axis.semilogy(
            [int(row["iteration"]) for row in values],
            [float(row["residual"]) / initial for row in values],
            label="Neural IETI-DP", color=COLORS["Neural IETI-DP"],
            linewidth=2.4,
        )
        axis.set(
            xlabel="iteration", ylabel="relative residual",
            title="Yeti" if domain == "yeti" else "Teapot",
        )
        axis.grid(True, which="both", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3)
    stem = output / "reference_convergence"
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_rank_ablation(result_root: Path, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_dicts(result_root / "rank_ablation.csv")
    output.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), constrained_layout=True)
    for domain, domain_label, color, marker in (
        ("yeti", "Yeti", "#0072B2", "o"),
        ("teapot", "Teapot", "#D55E00", "s"),
    ):
        for preconditioner, local_label, line_style in (
            ("neural", "neural", "-"),
            ("classical", "classical", "--"),
        ):
            selected = sorted(
                (row for row in rows
                 if row["domain"] == domain
                 and row["preconditioner"] == preconditioner),
                key=lambda row: int(row["rank"]),
            )
            ranks = [int(row["rank"]) for row in selected]
            label = f"{domain_label}, {local_label}"
            axes[0].plot(
                ranks, [1.0e3 * float(row["solve_s"]) for row in selected],
                label=label, color=color, marker=marker,
                linestyle=line_style, linewidth=2.0,
            )
            axes[1].plot(
                ranks, [int(row["iterations"]) for row in selected],
                label=label, color=color, marker=marker,
                linestyle=line_style, linewidth=2.0,
            )
    axes[0].set(xlabel="correction rank q", ylabel="solve-only time [ms]")
    axes[1].set(xlabel="correction rank q", ylabel="iterations")
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend()
    stem = output / "rank_ablation"
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(figure)


def latex_method(method: str) -> str:
    return {
        "Direct (Cholesky)": "Direct Cholesky",
        "GMRES + symm. Gauss-Seidel": r"GMRES + symmetric Gauss--Seidel",
        "CG + symm. Gauss-Seidel": r"CG + symmetric Gauss--Seidel",
        "IETI-DP": "IETI-DP",
        "Neural IETI-DP": r"Neural IETI-DP",
    }[method]


def write_reference_tables(rows: list[dict[str, str]], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    methods = tuple(PLOT_NAMES)
    for domain in ("yeti", "teapot"):
        reference = [
            row for row in rows
            if row["domain"] == domain
            and row["degree"] == "2"
            and row["refinements"] == "2"
            and row["split"] == "0"
            and row["sweep"] == "refinement"
        ]
        by_method = {row["method"]: row for row in reference}
        lines = [
            r"\begin{tabular}{lrr}",
            r"\toprule",
            r"Method & $T_{\rm solve}$ [ms] & iterations \\",
            r"\midrule",
        ]
        for method in methods:
            row = by_method[method]
            iterations = row["iterations"] or r"--"
            lines.append(
                f"{latex_method(method)} & {1e3 * float(row['solve_s']):.3f} & {iterations} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}"]
        (output / f"{domain}_reference_table.tex").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )


def write_control_tables(controls: list[dict[str, str]], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)

    projection_lines = [
        r"\begin{tabular}{clrr}",
        r"\toprule",
        r"target $(p,r)$ & preconditioner & $T_{\rm solve}$ [ms] & iterations \\",
        r"\midrule",
    ]
    for target in ("p2r3", "p3r2", "p4r2"):
        projected = next(
            row for row in controls
            if row["case"] == f"projection__{target}"
            and row["method"].startswith("neural")
        )
        native = next(
            row for row in controls
            if row["case"] == f"native__{target}"
            and row["method"].startswith("neural")
        )
        native_jacobi = next(
            row for row in controls
            if row["case"] == f"native_jacobi__{target}"
            and row["method"].startswith("neural")
        )
        classical = next(
            row for row in controls
            if row["case"] == f"native__{target}"
            and row["method"] == "scaled Dirichlet"
        )
        pair = f"({int(native['degree'])},{int(native['refinements'])})"
        for index, (name, row) in enumerate((
            ("projected $p=2,r=2$ model", projected),
            ("native-grid neural model", native),
            ("native-grid neural + Jacobi", native_jacobi),
            ("IETI-DP", classical),
        )):
            first = pair if index == 0 else ""
            projection_lines.append(
                f"{first} & {name} & {1e3 * float(row['solve_s']):.3f} & {row['iterations']} \\\\"
            )
        projection_lines.append(r"\addlinespace")
    projection_lines[-1] = r"\bottomrule"
    projection_lines.append(r"\end{tabular}")
    (output / "projection_table.tex").write_text(
        "\n".join(projection_lines) + "\n", encoding="utf-8"
    )

    labels = {
        "yeti": "Yeti",
        "teapot": "Teapot",
        "lake_k4": r"Lake, $K=4$",
        "square_k4": r"Square, $K=4$",
        "ldomain_k3": r"L-domain, $K=3$",
        "ldomain_k12": r"L-domain, $K=12$",
    }
    geometry_lines = [
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"test geometry & local model & $T_{\rm solve}$ [ms] & iterations \\",
        r"\midrule",
    ]
    for geometry in labels:
        case_prefix = f"geometry__{geometry}__"
        general_case = case_prefix + "general"
        classical = next(
            row for row in controls
            if row["case"] == general_case and row["method"] == "scaled Dirichlet"
        )
        candidates = [("IETI-DP", classical)]
        for kind, name in (
            ("specialist", "Yeti-only"),
            ("general", "geometry-diverse"),
            ("leave_teapot_out", "diverse, teapot held out"),
        ):
            case = case_prefix + kind
            matches = [
                row for row in controls
                if row["case"] == case and row["method"].startswith("neural")
            ]
            if matches:
                candidates.append((name, matches[0]))
        for index, (name, row) in enumerate(candidates):
            first = labels[geometry] if index == 0 else ""
            geometry_lines.append(
                f"{first} & {name} & {1e3 * float(row['solve_s']):.3f} & {row['iterations']} \\\\"
            )
        geometry_lines.append(r"\addlinespace")
    geometry_lines[-1] = r"\bottomrule"
    geometry_lines.append(r"\end{tabular}")
    (output / "geometry_generalization_table.tex").write_text(
        "\n".join(geometry_lines) + "\n", encoding="utf-8"
    )


def plot_results() -> None:
    rows = read_dicts(RESULT_ROOT / "scalability.csv")
    plot_scalability(rows, RESULT_ROOT / "figures")
    plot_reference_convergence(RESULT_ROOT, RESULT_ROOT / "figures")
    plot_rank_ablation(RESULT_ROOT, RESULT_ROOT / "figures")
    write_reference_tables(rows, RESULT_ROOT / "tables")
    write_control_tables(
        read_dicts(RESULT_ROOT / "controls.csv"), RESULT_ROOT / "tables"
    )


def main() -> int:
    arguments = parse_args()
    if arguments.threads < 1 or arguments.repeats < 1:
        raise ValueError("--threads and --repeats must be positive")
    if not 0 < arguments.rank_fraction < 1:
        raise ValueError("--rank-fraction must lie in (0,1)")
    stages = (
        ("data", lambda: generate_data(arguments.cases, arguments.force, arguments.threads)),
        ("train", lambda: train_models(
            arguments.cases, arguments.force,
            arguments.specialist_epochs, arguments.general_epochs,
            arguments.train_kinds,
        )),
        ("benchmark", lambda: benchmark(
            arguments.threads, arguments.repeats, arguments.power,
            arguments.rank_fraction, arguments.force,
        )),
        ("plot", plot_results),
    )
    for name, action in stages:
        if arguments.stage in (name, "all"):
            print(f"\n=== {name} ===", flush=True)
            action()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
