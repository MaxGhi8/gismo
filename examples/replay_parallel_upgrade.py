#!/usr/bin/env python3
"""Replay the frozen improved final/parallel suite, preserving every solver flag."""
import argparse
import json
import signal
from dataclasses import fields
from pathlib import Path

import run_parallel_upgrade_study as u
from replay_final_validation import rebase_model, runtime_environment
import run_dominance_preconditioner_study as d


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--threads',type=int)
    parser.add_argument('--repeats',type=int)
    parser.add_argument('--case',action='append',dest='labels',help='Replay only this recorded label; may be repeated.')
    parser.add_argument('--onnxruntime-root',type=Path)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args();manifest=json.loads((args.source/'manifest.json').read_text())
    output=args.output.resolve()
    if output.exists():raise FileExistsError(output)
    specs=[];commands={}
    for item in manifest['cases']:
        if args.labels and item['label'] not in args.labels:continue
        if item['variant']!='selected':raise ValueError('Replay active final/parallel stages; exploratory binaries are archived separately.')
        model=rebase_model(item['model'])
        assert d.sha256(model)==manifest['models'][item['model']],model
        for name,expected in manifest['models'].items():
            if name.startswith(item['model']+'.'):assert d.sha256(model.parent/Path(name).name)==expected
        metadata={f.name:item[f.name] for f in fields(d.Case)};metadata['model']=str(model)
        case=d.Case(**metadata);threads=args.threads or item['threads']
        cmd=list(item['command']);cmd[0]=str(d.BINARY)
        for key,value in (('--model',model),('--benchmark_csv',output/'raw'/f'{case.label}.csv'),
                          ('--convergence_csv',output/'convergence'/f'{case.label}.csv')):
            cmd[cmd.index(key)+1]=str(value)
        if args.repeats:cmd[cmd.index('--num_run')+1]=str(args.repeats)
        specs.append((case,threads,item['local_rank'],'selected',item['block'],item['backend'],item['extra']))
        commands[case.label]=cmd
    if args.labels and set(args.labels)!=set(commands):raise ValueError('Unknown case label in --case')
    if args.dry_run:
        print(json.dumps(dict(model_hashes='PASS',commands=[dict(label=s[0].label,threads=s[1],command=commands[s[0].label]) for s in specs]),indent=2));return
    # The runner supplies affinity and scalar BLAS settings on top of this loader.
    d.runtime_environment=lambda threads:runtime_environment(threads,args.onnxruntime_root)
    output.parent.mkdir(parents=True,exist_ok=True);u.OUT=output.parent
    u.specifications=lambda stage:specs
    signal.signal(signal.SIGTERM,u.interrupted);signal.signal(signal.SIGINT,u.interrupted)
    u.run(output.name,args.repeats or manifest['repeats'],frozen_commands=commands)


if __name__=='__main__':main()
