#!/usr/bin/env python3
"""Generate p=2,r=2 operator data for a genuine teapot-family holdout.

The training collection contains planar multipatch domains and four curved
surface families, but deliberately contains no teapot patch.  Single-patch
surface files are split into four or sixteen subpatches so that their local
Schur complements contain actual interface traces.  Every patch receives a
complete canonical sweep through the ``rich`` probe profile; additional
random probes are retained for independent diagnostics but are ignored by the
operator-matrix trainer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Case:
    name: str
    geometry: str
    geometry_id: int
    split: int
    samples: int
    scale_x: float = 1.0
    scale_y: float = 1.0


def surface_cases() -> list[Case]:
    geometries = (
        ("cylinder", "surfaces/cylinder.xml"),
        ("quarter_sphere", "surfaces/quarter_sphere.xml"),
        ("simple_surface", "surfaces/simple.xml"),
        ("scordelis_roof", "surfaces/scordelis_lo_roof.xml"),
    )
    variants = (
        ("base", 1.0, 1.0),
        ("x0p75", 0.75, 1.0),
        ("x1p25", 1.25, 1.0),
        ("y0p75", 1.0, 0.75),
        ("y1p25", 1.0, 1.25),
    )
    cases: list[Case] = []
    geometry_id = 100
    for family, geometry in geometries:
        for suffix, scale_x, scale_y in variants:
            cases.append(
                Case(
                    f"{family}_s1_{suffix}",
                    geometry,
                    geometry_id,
                    1,
                    400,
                    scale_x,
                    scale_y,
                )
            )
            geometry_id += 1
        # The twice-split periodic cylinder currently exposes singular local
        # trace factors in the dataset generator, so retain only its verified
        # once-split variants.  The other open surfaces pass the independent
        # dense-Schur check at both subdivision levels.
        if family != "cylinder":
            cases.append(
                Case(
                    f"{family}_s2_base",
                    geometry,
                    geometry_id,
                    2,
                    1600,
                )
            )
        geometry_id += 1
    cases.extend(
        (
            Case("ldomain_k3", "domain2d/ldomain.xml", 200, 0, 288),
            Case("ldomain_k12", "domain2d/ldomain.xml", 201, 1, 1152),
        )
    )
    return cases


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary",
        type=Path,
        default=REPO / "build/bin/ieti_dataset_generation_example",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            REPO
            / "hypernos/data/mp_afieti/teapot_holdout_surfaces_p2r2"
        ),
    )
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    binary = args.binary.expanduser().resolve()
    if not binary.is_file():
        raise FileNotFoundError(binary)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    for case in surface_cases():
        path = output / f"{case.name}.csv"
        command = [
            str(binary),
            "--Geometry",
            case.geometry,
            "--SplitPatches",
            str(case.split),
            "--StretchGeometry",
            str(case.scale_x),
            "--ScaleY",
            str(case.scale_y),
            "--Degree",
            "2",
            "--Refinements",
            "2",
            "--SquareDiscretization",
            "global",
            "--BoundaryConditions",
            "d",
            "--NumSamples",
            str(case.samples),
            "--seed",
            str(args.seed),
            "--probeType",
            "rich",
            "--grfLength",
            "0.08",
            "--grfSigma",
            "1.0",
            "--grfJitter",
            "1e-10",
            "--normalizeProbes",
            "--geometryId",
            str(case.geometry_id),
            "--PaddingLocal",
            "304",
            "--PaddingSkeleton",
            "48",
            "--out",
            str(path),
        ]
        if args.force or not path.is_file():
            print(f"generating {case.name}", flush=True)
            subprocess.run(command, cwd=REPO, check=True)
        else:
            print(f"reusing {case.name}", flush=True)
        records.append(
            {
                "case": asdict(case),
                "path": str(path),
                "sha256": sha256(path),
                "command": command,
            }
        )

    manifest = {
        "created": datetime.now().astimezone().isoformat(),
        "purpose": (
            "whole-family teapot holdout; no teapot geometry appears in "
            "these generated operator datasets"
        ),
        "degree": 2,
        "refinements": 2,
        "padding_local": 304,
        "padding_skeleton": 48,
        "seed": args.seed,
        "binary": str(binary),
        "binary_sha256": sha256(binary),
        "datasets": records,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {output / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
