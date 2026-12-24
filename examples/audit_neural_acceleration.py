#!/usr/bin/env python3
"""Check immutable acceleration evidence, snapshots and physical solutions."""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'latex_experiments/neural_results/neural_acceleration_20261005'
METHODS={'Neural IETI','AF-IETI (None)','AF-IETI + SD','PCG + SGS','GMRES(50) + SGS','Direct LDLT'}

def read(path):
    with path.open() as stream:return list(csv.DictReader(stream))

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def relative(name):
    markers=[marker for marker in ('/examples/','/build/','/hypernos/','/filedata/','/latex_experiments/') if marker in name]
    if not markers:raise ValueError(name)
    marker=min(markers,key=name.index)
    return marker[1:]+name.split(marker,1)[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deployment-only',action='store_true')
    parser.add_argument('--check-working-binaries',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    inputs={};stages={};total_solutions=total_ops=total_executions=total_certificates=0
    baseline=json.loads((args.root/'baseline/sha256.json').read_text())
    for name,expected in baseline.items():
        path=args.root/'baseline'/name;assert path.is_file() and sha(path)==expected,name
        inputs[str(path.relative_to(ROOT))]=expected
    controls=('build/lib/libgismo.so.25.7.0','build/bin/solver_benchmark_example','examples/solver_benchmark_example.cpp','examples/gsBenchRightGMRES.h')
    if args.check_working_binaries:
        for name in controls:assert sha(ROOT/name)==baseline[name],name
    manifests=[p for p in args.root.rglob('manifest.json') if (p.parent/'benchmark.csv').is_file()]
    if args.deployment_only:manifests=[p for p in manifests if p.parent.parent.name=='deployment']
    for path in sorted(manifests):
        stage=path.parent;m=json.loads(path.read_text());deployment=stage.parent.name=='deployment'
        assert not m['failures'] and m['warmup']==1,path
        assert all(c['threads']==6 for c in m['cases']),path
        for original,expected in m['models'].items():
            name=relative(original);snapshot=stage/'snapshot'/name
            actual=snapshot if snapshot.is_file() else ROOT/name
            assert actual.is_file() and sha(actual)==expected,(path,name)
            if name in controls:assert expected==baseline[name],(path,name)
            inputs[str(actual.relative_to(ROOT))]=expected
        rows=read(stage/'all_methods.csv');checks=read(stage/'verification.csv')
        assert len(rows)==len(checks)==sum(4 if deployment or c['variant']!='previous' else 3 for c in m['cases'])
        for row in rows:
            assert row['converged']=='1' and 0<=float(row['final_residual'])<1e-8,row
            assert float(row['solve_mean_s'])>0 and math.isfinite(float(row['solve_mean_s']))
            assert 0<=float(row['solve_std_s']) and math.isfinite(float(row['solve_std_s']))
        for row in checks:
            for key,limit in (('global_residual',1e-6),('relative_solution_error',1e-6),('continuity_defect',1e-6),('true_dual_residual',1e-8),('direct_residual',1e-10)):
                assert 0<=float(row[key])<limit,(path,row,key)
        count_ops=count_certificates=0
        for case in m['cases']:
            label=case['label'];cmd=case['command'];env=case['environment']
            assert env['OMP_NUM_THREADS']=='6' and env['OMP_DYNAMIC']=='FALSE' and env['OMP_MAX_ACTIVE_LEVELS']=='1'
            assert env['MKL_NUM_THREADS']==env['OPENBLAS_NUM_THREADS']=='1'
            assert '--VerifySolution' in cmd and '--VerifyOperators' in cmd
            assert float(cmd[cmd.index('--Solver.Tolerance')+1])==1e-8
            assert int(cmd[cmd.index('--Solver.MaxIterations')+1])==1000
            assert int(cmd[cmd.index('--num_run')+1])==m['repeats']
            candidate=deployment or case['variant']!='previous'
            if candidate:
                assert '--VanillaControls' in cmd and '--DenseExactCache' not in cmd
                assert '--NeuralTraceCache' in cmd and '--MatchedTraceControl' in cmd
            log=stage/'logs'/f'{label}{"_interface" if deployment else ""}.log';text=log.read_text()
            ops=re.findall(r'OP_VERIFY_CSV,([^,\n]+),([^,\n]+),([^,\n]+),([^\s,]+)',text)
            assert len(ops)==(6 if candidate else 4),(path,label)
            assert all(max(map(float,v[1:]))<1e-10 for v in ops)
            count_ops+=len(ops)
            rank=int(cmd[cmd.index('--GlobalSpectralCorrectionRank')+1])
            certs=re.findall(r'SPD_CERT_CSV,([^,\n]+),([^,\n]+),([^\s,]+)',text)
            assert len(certs)==(1 if rank else 0),(path,label,certs)
            assert all(float(margin)>0 and 0<=float(pair)<1e-8 for _,margin,pair in certs)
            count_certificates+=len(certs)
            grams=re.findall(r'RITZ_METRIC_CSV,([^,\n]+),([^\s,]+)',text)
            assert all(0<=float(defect)<1e-8 for _,defect in grams)
            history=read(stage/'convergence'/f'{label}.csv')
            selected=[r for r in rows if r['benchmark_label']==label]
            for row in selected:
                residuals=[r for r in history if r['method']==row['method']]
                assert residuals and int(residuals[-1]['iteration'])==int(row['iterations']),(label,row)
                assert float(residuals[-1]['residual'])<1e-8
            if deployment:
                global_log=(stage/'logs'/f'{label}_global.log').read_text()
                assembly=re.search(r'Assembly audit: relative matrix difference = (\S+), relative RHS difference = (\S+)',global_log)
                assert assembly and max(map(float,assembly.groups()))<1e-10,label
                assert len(re.findall('GLOBAL_VERIFY_CSV,',global_log))==4
                assert case['global_command'][case['global_command'].index('--GMRESRestart')+1]=='50'
        global_count=0
        if deployment:
            global_rows=read(stage/'global_methods.csv');comparison=read(stage/'comparison.csv')
            assert len(global_rows)==4*len(m['cases']) and len(comparison)==6*len(m['cases'])
            for row in global_rows:
                assert row['converged']=='1'
                assert 0<=float(row['true_global_residual'])<1e-6 and 0<=float(row['relative_direct_difference'])<1e-6
                if row['method'].startswith('GMRES'):
                    assert int(row['gmres_restart'])==50 and float(row['true_global_residual'])<1e-8
            for c in m['cases']:assert {r['method'] for r in comparison if r['benchmark_label']==c['label']}==METHODS
            global_count=len(global_rows)
        events=json.loads((stage/'process_events.json').read_text())
        pauses={(e['pid'],e['start']) for e in events if e['action']=='pause'}
        resumes={(e['pid'],e['start']) for e in events if e['action']=='resume'}
        assert pauses==resumes,(path,pauses-resumes)
        for file in stage.iterdir():
            if file.is_file() and file.suffix in ('.json','.csv','.log'):inputs[str(file.relative_to(ROOT))]=sha(file)
        executions=len(m['cases'])*(2 if deployment else 1)
        stages[str(stage.relative_to(args.root))]=dict(executions=executions,solution_checks=len(checks)+global_count,
            operator_checks=count_ops,positivity_certificates=count_certificates,repeats=m['repeats'],restored_processes=len(resumes))
        total_executions+=executions;total_solutions+=len(checks)+global_count;total_ops+=count_ops;total_certificates+=count_certificates
    fixtures=0
    fixture=args.root/'deployment/smoke/logs/gmres_algebra.log'
    if fixture.is_file():assert 'GMRES_ALGEBRA_PASS,14' in fixture.read_text();fixtures=14
    report=dict(status='PASS',threads=6,solver_executions=total_executions,independent_solution_checks=total_solutions,
                operator_checks=total_ops,positivity_certificates=total_certificates,gmres_algebra_fixtures=fixtures,
                stages=stages,input_sha256=inputs,
                scope='Development-grid optimization and independent repeated timing; true original F and conforming direct solution are used to audit the cached neural implementation. Different kernels have separate immutable snapshots.')
    (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('input_sha256','stages')},indent=2))

if __name__=='__main__':main()
