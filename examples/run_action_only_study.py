#!/usr/bin/env python3
"""Can the operator loss be dropped?  Retrain every deployed operator-loss
model with the action loss and replay the frozen deployment benchmark.

In the final deployment (``neural_acceleration_20261005/deployment/final``)
five of the thirteen models were trained with the operator loss
(relative Frobenius plus generalized-eigenvalue terms); they serve the eight
cases Y s1, Y s2, T s1, T s2, T p2r3, T p1r2, T p3r2 and T p4r2.  Each is
retrained here with the action loss, using

* the same training CSV parts (merged into one file, rows shuffled before
  the 80/10/10 split as for every other action model),
* the same architecture (tokens, skeleton width, latent dimension, layers,
  heads) and the same per-patch geometry normalization,
* the action-loss trainer ``hypernos/train.py`` that produced every other
  deployed model, so a paper that drops the operator loss describes all
  models with one objective and one pipeline.

The two-stage fine-tuning of the operator models at p3r2/p4r2 is not
reproduced: the action models are trained once on the final data.

The benchmark replays, for each of the eight cases, the exact interface
command stored in the deployment manifest, changing only the model, the
output paths and the number of timing repeats.  Each case is run with the
operator model and with the action model back to back, in two variants:
``deployed`` (local and global corrections exactly as selected for the
paper) and ``raw`` (both corrections disabled), which exposes the quality
of the learned local operators without the setup-time corrections that can
mask it.  Runs are strictly serial.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HYPERNOS = REPO / "hypernos"
DATA = HYPERNOS / "data/mp_afieti"
RUNS = HYPERNOS / "runs"
FINAL = (REPO / "latex_experiments/neural_results/neural_acceleration_20261005"
         / "deployment/final")

DEFAULT_MODELS = RUNS / "action_only_20261109"
DEFAULT_OUTPUT = REPO / "latex_experiments/neural_results/action_only_20261109"
MERGED = DATA / "action_only_20261109"

SEED = 20261109

# key -> (operator model directory, action epochs).  Epoch counts give every
# model roughly 30-60 minutes on one RTX 4070 SUPER; the step-decay schedule
# below anneals the learning rate by about two orders of magnitude.
TRAININGS = {
    "p1r2": ("dominance_20260723/general_spectral_p1r2", 400),
    "p3r2": ("dominance_20260723/general_spectral_balanced_p3r2", 300),
    "p4r2": ("dominance_20260723/general_spectral_balanced_p4r2", 300),
    "p2r3": ("dominance_20260723/general_spectral_p2r3", 150),
    "subdivision_p2r2": ("dominance_20260723/general_subdivision_p2r2", 150),
}

CASES = {
    "teapot_p1r2_t6": "p1r2",
    "teapot_p3r2_t6": "p3r2",
    "teapot_p4r2_t6": "p4r2",
    "teapot_p2r3_t6": "p2r3",
    "yeti_s1_t6": "subdivision_p2r2",
    "yeti_s2_t6": "subdivision_p2r2",
    "teapot_s1_t6": "subdivision_p2r2",
    "teapot_s2_t6": "subdivision_p2r2",
}

VARIANTS = ("deployed", "raw")
LOSSES = ("operator", "action")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def hypernos_python() -> str:
    name = (HYPERNOS / ".python-version").read_text(encoding="utf-8").strip()
    prefix = subprocess.run(["pyenv", "prefix", name], text=True,
                            stdout=subprocess.PIPE, check=True).stdout.strip()
    return str(Path(prefix) / "bin/python3")


def run_logged(command: list[str], *, cwd: Path, environment: dict[str, str],
               log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        stream.write("COMMAND " + " ".join(command) + "\n")
        stream.flush()
        subprocess.run(command, cwd=cwd, env=environment, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def operator_dir(key: str) -> Path:
    return RUNS / TRAININGS[key][0]


def operator_onnx(key: str) -> Path:
    directory = operator_dir(key)
    return directory / f"{directory.name}.onnx"


def action_onnx(models: Path, key: str) -> Path:
    return models / f"action_{key}" / f"action_{key}.onnx"


def operator_parts(key: str) -> list[Path]:
    manifest = json.loads((operator_dir(key) / "manifest.json").read_text())
    return [REPO / path for path in manifest["command_options"]["data"]]


def merged_path(key: str) -> Path:
    return MERGED / f"{key}_merged.csv"


def rows(path: Path) -> int:
    with path.open(encoding="utf-8") as stream:
        return sum(1 for _ in stream) - 1


# --------------------------------------------------------------------------
# stage: prepare
# --------------------------------------------------------------------------
def prepare(keys: list[str], force: bool) -> None:
    for key in keys:
        parts = operator_parts(key)
        target = merged_path(key)
        expected = sum(rows(path) for path in parts)
        if target.is_file() and not force and rows(target) == expected:
            print(f"reuse {target.name} ({expected} rows)", flush=True)
            continue
        print(f"merge {len(parts)} parts -> {target.name}", flush=True)
        subprocess.run(
            [hypernos_python(), "merge_geometry_datasets.py",
             *[str(path) for path in parts], "--output", str(target)],
            cwd=HYPERNOS, check=True,
        )
        assert rows(target) == expected, (target, expected)


# --------------------------------------------------------------------------
# stage: train
# --------------------------------------------------------------------------
def train(models: Path, keys: list[str], force: bool,
          epochs_override: int | None, seed: int = SEED) -> None:
    python = hypernos_python()
    for index, key in enumerate(keys, 1):
        output = models / f"action_{key}"
        onnx = action_onnx(models, key)
        if onnx.is_file() and not force:
            print(f"[{index}/{len(keys)}] reuse action_{key}", flush=True)
            continue
        output.mkdir(parents=True, exist_ok=True)
        epochs = epochs_override or TRAININGS[key][1]
        dataset = merged_path(key)
        total = rows(dataset)
        validation = test = max(1, round(0.1 * total))
        training = total - validation - test

        reference = json.loads((operator_dir(key) / "config.json").read_text())
        architecture = dict(reference["iganet_transformer_architecture"])
        architecture.update(retrain=seed, geometry_normalization="patch",
                            internal_normalization=True)
        document = {
            "training_properties": {
                "training_samples": training,
                "val_samples": validation,
                "test_samples": test,
                "learning_rate": 3.0e-4,
                "epochs": epochs,
                "batch_size": 64,
                "weight_decay": 1.0e-5,
                "scheduler_step": max(1, epochs // 10),
                "scheduler_gamma": 0.6,
                "p": 2,
                "relative_loss": False,
            },
            "iganet_transformer_architecture": architecture,
        }
        config = output / "config.json"
        config.write_text(json.dumps(document, indent=2) + "\n")

        print(f"[{index}/{len(keys)}] train action_{key}: {training} pairs, "
              f"{epochs} epochs", flush=True)
        start = time.time()
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = str(seed)
        run_logged(
            [python, "train.py", "--data", str(dataset),
             "--config", str(config), "--output", str(output),
             "--epochs", str(epochs), "--batch-size", "64",
             "--training-samples", str(training),
             "--validation-samples", str(validation),
             "--test-samples", str(test)],
            cwd=HYPERNOS, environment=environment, log=output / "training.log",
        )
        run_logged(
            [python, "export_onnx.py",
             "--checkpoint", str(output / "model_GeometryConditionedLinear"
                                 "Operator_default_YetiSchurTransformer.tar"),
             "--config", str(config), "--output", str(onnx)],
            cwd=HYPERNOS, environment=os.environ.copy(),
            log=output / "export.log",
        )
        (output / "provenance.json").write_text(json.dumps({
            "operator_reference": str(operator_dir(key)),
            "parts": [str(path) for path in operator_parts(key)],
            "merged": str(dataset),
            "seed": seed,
            "minutes": (time.time() - start) / 60,
        }, indent=2) + "\n")
        print(f"    done in {(time.time() - start) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------
# stage: benchmark
# --------------------------------------------------------------------------
def replace(command: list[str], flag: str, value: str) -> None:
    command[command.index(flag) + 1] = value


def benchmark_command(case: dict, model: Path, variant: str, loss: str,
                      output: Path, repeats: int) -> list[str]:
    command = list(case["command"])
    tag = f"{case['label']}__{variant}__{loss}"
    replace(command, "--model", str(model))
    replace(command, "--num_run", str(repeats))
    replace(command, "--benchmark_csv", str(output / "interface" / f"{tag}.csv"))
    replace(command, "--convergence_csv",
            str(output / "convergence" / f"{tag}.csv"))
    if variant == "raw":
        replace(command, "--SpectralCorrectionRank", "0")
        replace(command, "--GlobalSpectralCorrectionRank", "0")
        replace(command, "--GlobalSpectralCorrectionOversampling", "0")
    return command


def benchmark(models: Path, output: Path, labels: list[str], repeats: int,
              force: bool) -> None:
    manifest = json.loads((FINAL / "manifest.json").read_text())
    cases = {case["label"]: case for case in manifest["cases"]}
    for directory in ("interface", "convergence", "logs"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    jobs = []
    for label in labels:
        key = CASES[label]
        case = cases[label]
        assert Path(case["model"]) == operator_onnx(key), (label, case["model"])
        for variant in VARIANTS:
            for loss in LOSSES:
                model = operator_onnx(key) if loss == "operator" \
                    else action_onnx(models, key)
                jobs.append((case, model, variant, loss))
    for index, (case, model, variant, loss) in enumerate(jobs, 1):
        tag = f"{case['label']}__{variant}__{loss}"
        csv_path = output / "interface" / f"{tag}.csv"
        if csv_path.is_file() and not force:
            print(f"[{index}/{len(jobs)}] reuse {tag}", flush=True)
            continue
        if not model.is_file():
            print(f"[{index}/{len(jobs)}] skip  {tag} (no model)", flush=True)
            continue
        csv_path.unlink(missing_ok=True)
        environment = os.environ.copy()
        environment.update(case["environment"])
        print(f"[{index}/{len(jobs)}] run   {tag}", flush=True)
        run_logged(benchmark_command(case, model, variant, loss, output,
                                     repeats),
                   cwd=REPO, environment=environment,
                   log=output / "logs" / f"{tag}.log")


# --------------------------------------------------------------------------
# stage: report
# --------------------------------------------------------------------------
def report(output: Path, labels: list[str]) -> None:
    lines = []
    records = []
    header = (f"{'case':16s} {'variant':8s} | {'operator loss':>27s} | "
              f"{'action loss':>27s} | {'SD':>12s}")
    lines.append(header)
    lines.append(f"{'':16s} {'':8s} | {'it':>4s} {'cond':>7s} {'solve ms':>8s} "
                 f"{'setup':>5s} | {'it':>4s} {'cond':>7s} {'solve ms':>8s} "
                 f"{'setup':>5s} | {'it':>3s} {'solve ms':>8s}")
    for label in labels:
        for variant in VARIANTS:
            cells = {}
            sd = None
            for loss in LOSSES:
                path = output / "interface" / f"{label}__{variant}__{loss}.csv"
                if not path.is_file():
                    continue
                with path.open() as stream:
                    table = list(csv.DictReader(stream))
                neural = next(r for r in table if r["method"].startswith("neural"))
                cells[loss] = neural
                sd = sd or next(r for r in table
                                if r["method"] == "scaled Dirichlet")
                records.append(dict(
                    case=label, variant=variant, loss=loss,
                    iterations=int(neural["iterations"]),
                    condition=float(neural["condition_estimate"]),
                    solve_ms=1e3 * float(neural["solve_mean_s"]),
                    setup_ms=1e3 * float(neural["prec_setup_s"]),
                    converged=neural["converged"],
                ))

            def fmt(row):
                if row is None:
                    return f"{'-':>4s} {'-':>7s} {'-':>8s} {'-':>5s}"
                return (f"{row['iterations']:>4s} "
                        f"{float(row['condition_estimate']):7.3f} "
                        f"{1e3 * float(row['solve_mean_s']):8.3f} "
                        f"{1e3 * float(row['prec_setup_s']):5.0f}")
            sd_text = (f"{sd['iterations']:>3s} "
                       f"{1e3 * float(sd['solve_mean_s']):8.3f}") if sd else ""
            lines.append(f"{label:16s} {variant:8s} | "
                         f"{fmt(cells.get('operator'))} | "
                         f"{fmt(cells.get('action'))} | {sd_text}")
    text = "\n".join(lines) + "\n"
    print(text)
    (output / "summary.txt").write_text(text)
    with (output / "summary.csv").open("w", newline="") as stream:
        if records:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="+",
                        choices=("prepare", "train", "benchmark", "report"))
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--only", nargs="*", default=[],
                        help="Restrict to these training keys")
    parser.add_argument("--cases", nargs="*", default=[],
                        help="Restrict benchmark/report to these case labels")
    parser.add_argument("--epochs", type=int,
                        help="Override epochs (for timing smoke tests)")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=SEED,
                        help="Training seed (split, initialization, batches)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    # The trainer runs from hypernos/, so every path must be absolute.
    args.models = args.models.resolve()
    args.output = args.output.resolve()

    keys = args.only or list(TRAININGS)
    labels = args.cases or [label for label, key in CASES.items()
                            if key in keys]
    if "prepare" in args.stage:
        prepare(keys, args.force)
    if "train" in args.stage:
        train(args.models, keys, args.force, args.epochs, args.seed)
    if "benchmark" in args.stage:
        benchmark(args.models, args.output, labels, args.repeats, args.force)
    if "report" in args.stage:
        report(args.output, labels)
    print("done", flush=True)


if __name__ == "__main__":
    main()
