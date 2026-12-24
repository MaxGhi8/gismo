#!/usr/bin/env python3
"""Build only the neural example, leaving the G+Smo library unchanged."""
import argparse
import json
import signal
import subprocess
from pathlib import Path
from run_parallel_upgrade_study import ComputeGuard, interrupted
import run_neural_acceleration_study as study

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage');args=parser.parse_args()
    out=study.OUT/args.stage;out.mkdir(exist_ok=False)
    frozen=json.loads((study.OUT/'baseline/sha256.json').read_text())
    controls=('build/lib/libgismo.so.25.7.0','build/bin/solver_benchmark_example')
    signal.signal(signal.SIGINT,interrupted);signal.signal(signal.SIGTERM,interrupted)
    with ComputeGuard(out/'process_events.json'):
        with (out/'build.log').open('w') as stream:
            subprocess.run(['cmake','--build','build','--target','ieti_nn_example','-j6'],
                           cwd=study.ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
        for path in controls:assert study.d.sha256(study.ROOT/path)==frozen[path],path
    print('Neural build PASS; library and classical executable unchanged.',flush=True)
