#!/usr/bin/env python3
"""Replay a frozen final bundle into a new directory, rebasing model paths."""
import argparse
import json
import os
import shutil
import subprocess
from dataclasses import fields
from pathlib import Path
import run_dominance_preconditioner_study as d
import run_final_validation_study as study


def rebase_model(name):
    for marker in ('hypernos/runs/','filedata/onnx_models/'):
        if marker in name:return d.REPO/marker/name.split(marker,1)[1]
    raise ValueError(f'Unsupported model path: {name}')


def runtime_environment(threads, runtime_root):
    """Use the replay host's runtime paths without changing solver options."""
    env=os.environ.copy()
    env['OMP_NUM_THREADS']=str(threads)
    libraries=[d.REPO/'build/lib']
    root=runtime_root or env.get('ONNXRUNTIME_ROOT')
    if root:
        libraries.append(Path(root)/'lib')
    else:
        libraries.append(Path('/home/max/opt/onnxruntime-linux-x64-gpu-1.26.0/lib'))
    python_root=Path(env['VIRTUAL_ENV']) if env.get('VIRTUAL_ENV') else None
    if python_root is None and shutil.which('pyenv'):
        probe=subprocess.run(['pyenv','prefix','gismo-hypernos'],text=True,
                             stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        if probe.returncode==0:python_root=Path(probe.stdout.strip())
    if python_root:
        libraries.extend(sorted(python_root.glob('lib/python*/site-packages/nvidia/*/lib')))
    if env.get('LD_LIBRARY_PATH'):libraries.extend(Path(p) for p in env['LD_LIBRARY_PATH'].split(':') if p)
    env['LD_LIBRARY_PATH']=':'.join(str(p) for p in libraries if p.is_dir())
    return env


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True,help='Frozen stage directory containing manifest.json')
    parser.add_argument('--output',type=Path,required=True,help='New stage directory; must not exist')
    parser.add_argument('--threads',type=int,help='Override the recorded worker count')
    parser.add_argument('--repeats',type=int,help='Override the recorded repetition count')
    parser.add_argument('--onnxruntime-root',type=Path,help='ONNX Runtime installation on the replay host')
    parser.add_argument('--dry-run',action='store_true',help='Verify model hashes and print commands without running solvers')
    args=parser.parse_args()
    manifest=json.loads((args.source/'manifest.json').read_text())
    specifications=[]
    for item in manifest['cases']:
        model=rebase_model(item['model'])
        assert d.sha256(model)==manifest['models'][item['model']],model
        for name,expected in manifest['models'].items():
            if name.startswith(item['model']+'.'):
                external=model.parent/Path(name).name
                assert d.sha256(external)==expected,external
        metadata={f.name:item[f.name] for f in fields(d.Case)}
        metadata['model']=str(model)
        specifications.append((d.Case(**metadata),args.threads or item['threads'],
                               item['local_rank'],item['global_on']))
    output=args.output.resolve()
    if output.exists():raise FileExistsError(f'Replay output must be new: {output}')
    repeats=args.repeats or manifest['repeats']
    if args.dry_run:
        commands=[]
        for case,threads,local,global_on in specifications:
            cmd=d.command_for(case,repeats,100,output,True,local)
            cmd.append('--VerifySolution')
            if not global_on:
                cmd[cmd.index('--GlobalSpectralCorrectionRank')+1]='0'
                cmd[cmd.index('--GlobalSpectralCorrectionOversampling')+1]='0'
                cmd.remove('--ClassicalGlobalCorrection')
            commands.append({'label':case.label,'threads':threads,'command':cmd})
        print(json.dumps({'model_hashes':'PASS','commands':commands},indent=2))
        return
    d.runtime_environment=lambda threads:runtime_environment(threads,args.onnxruntime_root)
    output.parent.mkdir(parents=True,exist_ok=True)
    study.OUT=output.parent
    study.run(output.name,specifications,repeats)


if __name__=='__main__':main()
