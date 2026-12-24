#!/usr/bin/env python3
"""Portable replay of the one-strategy, six-method frozen comparison."""
import argparse
import copy
import json
import signal
from pathlib import Path
import run_focused_solver_comparison as f
from replay_final_validation import rebase_model,runtime_environment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--case',action='append',dest='labels');parser.add_argument('--repeats',type=int)
    parser.add_argument('--threads',type=int);parser.add_argument('--onnxruntime-root',type=Path)
    parser.add_argument('--dry-run',action='store_true');args=parser.parse_args()
    output=args.output.resolve()
    obj=json.loads((args.source/'manifest.json').read_text());manifest=copy.deepcopy(obj)
    cases=[]
    for case in manifest['cases']:
        if args.labels and case['label'] not in args.labels:continue
        original=case['model'];model=rebase_model(original)
        assert f.d.sha256(model)==manifest['models'][original],model
        for name,expected in manifest['models'].items():
            if name.startswith(original+'.'):assert f.d.sha256(model.parent/Path(name).name)==expected
        case['model']=str(model);manifest['models'][str(model)]=manifest['models'][original]
        case['command'][0]=str(f.d.BINARY)
        case['command'][case['command'].index('--model')+1]=str(model)
        if case.get('global_command'):case['global_command'][0]=str(f.GLOBAL)
        for kind,command in (('interface',case['command']),('global',case.get('global_command',[]))):
            if not command:continue
            command[command.index('--benchmark_csv')+1]=str(output/kind/(case['label']+'.csv'))
            command[command.index('--num_run')+1]=str(args.repeats or manifest['repeats'])
            if '--convergence_csv' in command:
                command[command.index('--convergence_csv')+1]=str(output/'convergence'/(case['label']+'.csv'))
        if args.threads:case['threads']=args.threads
        cases.append(case)
    if args.labels and {c['label'] for c in cases}!=set(args.labels):raise ValueError('Unknown --case label')
    manifest['cases']=cases
    if args.dry_run:
        print(json.dumps(dict(model_and_external_hashes='PASS',case_count=len(cases),cases=cases),indent=2));return
    f.d.runtime_environment=lambda threads:runtime_environment(threads,args.onnxruntime_root)
    output.parent.mkdir(parents=True,exist_ok=True)
    f.OUT=output.parent;f.SOURCE=args.source.parent
    signal.signal(signal.SIGTERM,f.interrupted);signal.signal(signal.SIGINT,f.interrupted)
    f.run(output.name,args.repeats or manifest['repeats'],source_manifest=manifest)


if __name__=='__main__':main()
