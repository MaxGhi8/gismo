#!/usr/bin/env python3
"""Freeze one six-worker neural deployment and its five vanilla controls."""
import argparse
import copy
import json
import signal
from pathlib import Path
import run_neural_acceleration_study as study
import run_focused_solver_comparison as focused

def specifications():
    selected=json.loads((study.OUT/'selection.json').read_text())
    source=json.loads((study.SOURCE/'manifest.json').read_text())
    cases=[]
    for original in source['cases']:
        if original['threads']!=6:continue
        case=copy.deepcopy(original);item=selected['cases'][case['label']]
        case['candidate_overrides']=item['overrides']
        if item.get('model'):
            case['model']=item['model'];case['candidate_overrides']['--model']=item['model']
        case['local_rank']=int(case['candidate_overrides'].get('--SpectralCorrectionRank',case['local_rank']))
        _,cmd=study.command(case,study.OUT/'deployment/final','fast',100)
        cmd[cmd.index('--benchmark_label')+1]=case['label'];case['command']=cmd
        cases.append(case)
    return cases

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('smoke','final'),required=True);parser.add_argument('--repeats',type=int)
    args=parser.parse_args();cases=specifications()
    if args.stage=='smoke':cases=[c for c in cases if c['label'] in ('yeti_p2r2_t6','teapot_p2r2_t6')]
    signal.signal(signal.SIGINT,study.interrupted);signal.signal(signal.SIGTERM,study.interrupted)
    frozen=json.loads((study.OUT/'baseline/sha256.json').read_text())
    for name in ('build/lib/libgismo.so.25.7.0','build/bin/solver_benchmark_example'):
        assert study.d.sha256(study.ROOT/name)==frozen[name],name
    models={c['model']:study.d.sha256(Path(c['model'])) for c in cases}
    focused.OUT=study.OUT/'deployment'
    additional=[study.ROOT/'examples'/name for name in (
        'gsTraceCachedIetiOp.h','gsAssembledInterfaceOp.h','gsNeuralArithmetic.h',
        'run_neural_acceleration_study.py','run_neural_acceleration_rank_sweep.py',
        'run_neural_acceleration_deployment.py','plot_neural_acceleration.py')]
    additional += [study.OUT/'selection.json',study.ROOT/'build/examples/CMakeFiles/ieti_nn_example.dir/flags.make']
    focused.run(args.stage,args.repeats or (3 if args.stage=='smoke' else 100),
                source_manifest=dict(cases=cases,models=models),additional_artifacts=additional)
    out=focused.OUT/args.stage
    (out/'selected_configuration.json').write_bytes((study.OUT/'selection.json').read_bytes())
    manifest=json.loads((out/'manifest.json').read_text())
    manifest.update(threads=6,selection_sha256=study.d.sha256(study.OUT/'selection.json'),
        cache_policy='Vanilla G+Smo F/SD controls; neural uses exact local trace responses, SIMD and fused products. Matched-cache SD remains an attribution diagnostic.',
        classical_core_unchanged=frozen['build/lib/libgismo.so.25.7.0'],
        classical_driver_unchanged=frozen['build/bin/solver_benchmark_example'])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
