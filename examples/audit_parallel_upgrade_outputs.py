#!/usr/bin/env python3
"""Recover every operator diagnostic from immutable logs and audit coverage.

Writes derived reports only. Earlier CSV parsers missed diagnostics following
a progress message on the same line; the original logs retain these checks.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'latex_experiments/neural_results/parallel_upgrade_20261005'


def read(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output
    out.mkdir(parents=True,exist_ok=False)
    stages={};operators=[];sources={};weights={};total_cases=total_solutions=old_exported=0
    for manifest_path in sorted(args.root.glob('*/manifest.json')):
        stage=manifest_path.parent
        if not (stage/'all_methods.csv').is_file():continue
        manifest=json.loads(manifest_path.read_text())
        assert not manifest['failures'],stage
        for name,expected in manifest['models'].items():
            for marker in ('hypernos/runs/','filedata/onnx_models/'):
                if marker in name:
                    path=ROOT/marker/name.split(marker,1)[1]
                    assert path.is_file() and sha(path)==expected,(stage,path)
                    key=str(path.relative_to(ROOT))
                    assert key not in weights or weights[key]==expected,path
                    weights[key]=expected
                    break
        rows=read(stage/'all_methods.csv');checks=read(stage/'verification.csv')
        assert len(rows)==len(checks)==4*len(manifest['cases']),stage
        assert {r['benchmark_label'] for r in rows}=={c['label'] for c in manifest['cases']}
        for check in checks:
            for key,limit in (('global_residual',1e-6),('relative_solution_error',1e-6),
                              ('continuity_defect',1e-6),('true_dual_residual',1e-8),('direct_residual',1e-10)):
                assert 0<=float(check[key])<limit,(stage,check,key)
        for name,relpath in manifest.get('source_snapshots',{}).items():
            path=ROOT/relpath
            if not path.is_file():path=stage/'snapshot'/('configuration.json' if name=='configuration.json' else name)
            assert path.is_file(),path
            candidates=[v for k,v in manifest['models'].items() if k.endswith('/'+name)]
            if candidates:assert sha(path) in candidates,path
        stage_ops=[]
        for case in manifest['cases']:
            path=stage/'logs'/f"{case['label']}.log";sources[str(path.relative_to(args.root))]=sha(path)
            text=path.read_text()
            matches=re.findall(r'OP_VERIFY_CSV,([^,\n]+),([^,\n]+),([^,\n]+),([^\s,]+)',text)
            expected=0 if case['variant']=='baseline' else 4
            assert len(matches)==expected,(stage,case['label'],matches)
            for method,block,symmetry,reference in matches:
                assert max(map(float,(block,symmetry,reference)))<1e-10,(case,method)
                stage_ops.append(dict(stage=stage.name,label=case['label'],method=method,
                                      block_error=block,symmetry_defect=symmetry,reference_error=reference))
        events=json.loads((stage/'process_events.json').read_text())
        pauses={(e['pid'],e['start']) for e in events if e['action']=='pause'}
        resumes={(e['pid'],e['start']) for e in events if e['action']=='resume'}
        assert resumes==pauses,(stage,pauses-resumes)
        exported=len(read(stage/'operator_checks.csv')) if (stage/'operator_checks.csv').is_file() else 0
        stages[stage.name]=dict(cases=len(manifest['cases']),solution_checks=len(checks),
                               operator_checks=len(stage_ops),previously_exported=exported,
                               process_identities_restored=len(resumes),repeats=manifest['repeats'])
        total_cases+=len(manifest['cases']);total_solutions+=len(checks);old_exported+=exported;operators+=stage_ops
    final=json.loads((args.root/'final/manifest.json').read_text())
    assert len(final['cases'])==32
    assert {c['threads'] for c in final['cases']}=={6,12}
    cfg=json.loads((args.root/'configuration.json').read_text())
    assert sha(args.root/'configuration.json')==sha(args.root/'final/snapshot/configuration.json')
    for case in final['cases']:
        override=cfg['case_overrides'][case['label'].rsplit('_t',1)[0]]
        assert case['model']==override['model'],case['label']
    fields=['stage','label','method','block_error','symmetry_defect','reference_error']
    with (out/'operator_audit_recovery.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(operators)
    report=dict(status='PASS',completed_cases=total_cases,independent_solution_checks=total_solutions,
                operator_checks=len(operators),previously_exported=old_exported,
                recovered_checks=len(operators)-old_exported,stages=stages,log_sha256=sources,
                retained_model_and_configuration_sha256=weights,
                exclusion='final_unfrozen_aborted is incomplete and excluded; no completed stage is edited.',
                scope='Counts are executions and method checks, not independent PDE problems.')
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('stages','log_sha256','retained_model_and_configuration_sha256')},indent=2))
    print(f'PASS: {len(weights)} retained model/data/configuration files')


if __name__=='__main__':main()
