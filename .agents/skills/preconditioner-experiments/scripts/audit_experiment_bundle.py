#!/usr/bin/env python3
"""Audit a neural-preconditioner result bundle without modifying it."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


REQUIRED_COLUMNS = {
    "benchmark_label",
    "geometry",
    "model",
    "tolerance",
    "max_iterations",
    "degree",
    "refinements",
    "method",
    "common_setup_s",
    "prec_setup_s",
    "solve_mean_s",
    "solve_std_s",
    "apply_mean_s",
    "iterations",
    "final_residual",
    "condition_estimate",
    "converged",
}
METHOD_GROUPS = ("neural", "scaled Dirichlet", "none")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require convergence files and exactly three method groups per label.",
    )
    return parser.parse_args()


def method_group(method: str) -> str | None:
    if method.startswith("neural"):
        return "neural"
    if method in METHOD_GROUPS:
        return method
    return None


def finite_nonnegative(value: str) -> bool:
    try:
        number = float(value)
    except ValueError:
        return False
    return math.isfinite(number) and number >= 0.0


def load_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames or [], list(reader)


def audit(arguments: argparse.Namespace) -> int:
    run_dir = arguments.run_dir.resolve()
    errors: list[str] = []
    warnings: list[str] = []
    benchmark = run_dir / "benchmark.csv"
    manifest_path = run_dir / "manifest.json"

    if not benchmark.is_file():
        errors.append(f"missing {benchmark}")
    if not manifest_path.is_file():
        errors.append(f"missing {manifest_path}")
    if errors:
        for message in errors:
            print(f"ERROR: {message}", file=sys.stderr)
        return 1

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"ERROR: invalid manifest: {error}", file=sys.stderr)
        return 1

    failures = manifest.get("failures", [])
    if not isinstance(failures, list):
        errors.append("manifest failures must be a list")
    else:
        unexpected = [
            item for item in failures
            if not isinstance(item, dict) or not item.get("expected", False)
        ]
        if unexpected:
            errors.append(f"manifest contains {len(unexpected)} unexpected failure(s)")

    fields, rows = load_rows(benchmark)
    missing_columns = sorted(REQUIRED_COLUMNS.difference(fields))
    if missing_columns:
        errors.append("benchmark is missing columns: " + ", ".join(missing_columns))
    if not rows:
        errors.append("benchmark contains no data rows")

    by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
    for index, row in enumerate(rows, start=2):
        label = row.get("benchmark_label", "")
        if not label:
            errors.append(f"benchmark row {index} has no label")
            continue
        by_label[label].append(row)
        for column in (
            "common_setup_s",
            "prec_setup_s",
            "solve_mean_s",
            "solve_std_s",
            "apply_mean_s",
            "final_residual",
            "condition_estimate",
        ):
            if column in row and not finite_nonnegative(row[column]):
                errors.append(f"{label}: invalid nonnegative value in {column}")
        try:
            iterations = int(row.get("iterations", ""))
            maximum = int(row.get("max_iterations", ""))
        except ValueError:
            errors.append(f"{label}: invalid iteration count")
        else:
            if iterations < 0 or iterations > maximum:
                errors.append(f"{label}: iterations outside [0,max_iterations]")
        if row.get("converged") not in {"1", "true", "True"}:
            errors.append(f"{label}: method {row.get('method', '')!r} did not converge")
        try:
            if float(row.get("final_residual", "inf")) > float(
                row.get("tolerance", "0")
            ):
                warnings.append(
                    f"{label}: final residual exceeds the recorded tolerance"
                )
        except ValueError:
            pass

    convergence_files = 0

    cases = manifest.get("cases", [])
    expected_labels: set[str] = set()
    expected_log_labels: set[str] = set()
    if isinstance(cases, list) and all(isinstance(item, dict) for item in cases):
        if all("label" in item for item in cases):
            expected_labels = {str(item["label"]) for item in cases}
            expected_log_labels = set(expected_labels)
        elif all("name" in item for item in cases):
            models = manifest.get("models", [])
            if isinstance(models, list):
                for model_index, model in enumerate(models):
                    prefix = f"model{model_index}_{Path(str(model)).stem}"
                    for item in cases:
                        label = f"{prefix}__{item['name']}"
                        expected_log_labels.add(label)
                        if not item.get("expected_failure", False):
                            expected_labels.add(label)
    if expected_labels:
        missing_labels = sorted(expected_labels.difference(by_label))
        extra_labels = sorted(set(by_label).difference(expected_labels))
        if missing_labels:
            errors.append(
                "manifest cases missing from benchmark: " + ", ".join(missing_labels)
            )
        if extra_labels:
            errors.append(
                "benchmark labels absent from manifest: " + ", ".join(extra_labels)
            )
    for label in sorted(expected_log_labels):
        if not (run_dir / f"{label}.log").is_file():
            warnings.append(f"{label}: missing case log")

    for label, label_rows in sorted(by_label.items()):
        provenance_columns = (
            "geometry",
            "model",
            "tolerance",
            "max_iterations",
            "degree",
            "refinements",
        )
        for column in provenance_columns:
            values = {row.get(column, "") for row in label_rows}
            if len(values) != 1:
                errors.append(f"{label}: methods disagree on {column}")
        groups = [method_group(row.get("method", "")) for row in label_rows]
        unknown = [
            row.get("method", "")
            for row, group in zip(label_rows, groups, strict=True)
            if group is None
        ]
        if unknown:
            errors.append(f"{label}: unknown method(s): {', '.join(unknown)}")
        present = {group for group in groups if group is not None}
        if arguments.strict and present != set(METHOD_GROUPS):
            errors.append(
                f"{label}: method groups are {sorted(present)}, expected {list(METHOD_GROUPS)}"
            )
        if len(groups) != len(set(groups)):
            errors.append(f"{label}: duplicate method group")

        convergence = run_dir / f"{label}__convergence.csv"
        if not convergence.is_file():
            message = f"{label}: missing convergence CSV"
            (errors if arguments.strict else warnings).append(message)
            continue
        convergence_files += 1
        convergence_fields, convergence_rows = load_rows(convergence)
        required_convergence = {"benchmark_label", "method", "iteration", "residual"}
        missing = required_convergence.difference(convergence_fields)
        if missing:
            errors.append(
                f"{label}: convergence CSV missing {', '.join(sorted(missing))}"
            )
            continue
        histories: dict[str, list[int]] = defaultdict(list)
        for item in convergence_rows:
            if item["benchmark_label"] != label:
                errors.append(f"{label}: convergence row has a different label")
            group = method_group(item["method"])
            if group is None:
                errors.append(f"{label}: unknown convergence method {item['method']!r}")
                continue
            try:
                iteration = int(item["iteration"])
                residual = float(item["residual"])
            except ValueError:
                errors.append(f"{label}: invalid convergence value")
                continue
            if iteration < 0 or not math.isfinite(residual) or residual < 0:
                errors.append(f"{label}: invalid convergence history entry")
            histories[group].append(iteration)
        for group, iterations in histories.items():
            if iterations != list(range(len(iterations))):
                errors.append(f"{label}: {group} convergence iterations are not contiguous")
            benchmark_row = next(
                (row for row in label_rows if method_group(row["method"]) == group), None
            )
            if benchmark_row and iterations:
                if iterations[-1] != int(benchmark_row["iterations"]):
                    errors.append(
                        f"{label}: {group} history endpoint disagrees with benchmark"
                    )

    figure_dir = run_dir / "figures"
    if arguments.strict and not figure_dir.is_dir():
        warnings.append("figures directory is absent")

    print(
        f"Audited {len(rows)} benchmark rows, {len(by_label)} labels, "
        f"and {convergence_files} convergence files in {run_dir}"
    )
    for message in warnings:
        print(f"WARNING: {message}")
    for message in errors:
        print(f"ERROR: {message}", file=sys.stderr)
    if errors:
        print(f"FAILED with {len(errors)} error(s)", file=sys.stderr)
        return 1
    print("PASS")
    return 0


def main() -> int:
    return audit(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
