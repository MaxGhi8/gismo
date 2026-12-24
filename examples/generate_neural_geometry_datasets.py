#!/usr/bin/env python3
"""Regenerate the padded multi-geometry and teapot Schur training datasets."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class GeometryCase:
    name: str
    geometry: str
    geometry_id: int
    samples: int
    split: int = 0
    stretch: float = 1.0


CASES = [
    GeometryCase("yeti", "domain2d/yeti_mp2.xml", 0, 2016),
    GeometryCase("yeti_x0p5", "domain2d/yeti_mp2.xml", 1, 2016, stretch=0.5),
    GeometryCase("yeti_x2", "domain2d/yeti_mp2.xml", 2, 2016, stretch=2.0),
    GeometryCase("lake_split1", "domain2d/lake.xml", 10, 384, split=1),
    GeometryCase("lake_split2", "domain2d/lake.xml", 11, 1536, split=2),
    GeometryCase("square_split1", "domain2d/square.xml", 20, 384, split=1),
    GeometryCase("square_split2", "domain2d/square.xml", 21, 1536, split=2),
    GeometryCase("teapot", "ieti_geom/teapot.xml", 30, 3072),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary",
        type=Path,
        default=REPO / "build" / "bin" / "ieti_dataset_generation_example",
    )
    parser.add_argument(
        "--parts-dir",
        type=Path,
        default=REPO / "hypernos" / "data" / "mp_afieti" / "geometry_parts",
    )
    parser.add_argument("--seed", type=int, default=20260716)
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    arguments.parts_dir.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    for case in CASES:
        output = arguments.parts_dir / f"{case.name}.csv"
        command = [
            str(arguments.binary),
            "--Geometry", case.geometry,
            "--SplitPatches", str(case.split),
            "--StretchGeometry", str(case.stretch),
            "--Degree", "2",
            "--Refinements", "2",
            "--SquareDiscretization", "global",
            "--BoundaryConditions", "d",
            "--NumSamples", str(case.samples),
            "--seed", str(arguments.seed),
            "--probeType", "rich",
            "--grfLength", "0.08",
            "--grfSigma", "1.0",
            "--grfJitter", "1e-10",
            "--normalizeProbes",
            "--geometryId", str(case.geometry_id),
            "--PaddingLocal", "304",
            "--PaddingSkeleton", "48",
            "--out", str(output),
        ]
        print(f"Generating {case.name}: {case.samples} rows", flush=True)
        subprocess.run(command, cwd=REPO / "build", check=True)
        parts.append(output)

    merge_script = REPO / "hypernos" / "merge_geometry_datasets.py"
    data_dir = REPO / "hypernos" / "data" / "mp_afieti"
    subprocess.run(
        [
            sys.executable,
            str(merge_script),
            *map(str, parts),
            "--output", str(data_dir / "geometry_diverse_p2_r2_rich.csv"),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(merge_script),
            str(arguments.parts_dir / "teapot.csv"),
            "--output", str(data_dir / "teapot_p2_r2_rich.csv"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
