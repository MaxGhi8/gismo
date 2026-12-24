#!/usr/bin/env python3
"""Audit the frozen six-method comparison without editing its stages."""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'latex_experiments/neural_results/focused_comparison_20261005'
METHODS={'Neural IETI','AF-IETI (None)','AF-IETI + SD','PCG + SGS','GMRES(50) + SGS','Direct LDLT'}


def read(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(name):
    for marker in ('/examples/','/build/','/hypernos/','/filedata/','/latex_experiments/'):
        if marker in name:return marker[1:]+name.split(marker,1)[1]
    raise ValueError(name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    stages={};inputs={};operator_rows=[];certificates=[];total_pairs=total_checks=0
    measured={}
    for stage_name,expected_cases,repeats,workers in (('smoke',2,3,{6}),('final',32,100,{6,12}),('parallel',18,40,{1,6,12})):
        stage=args.root/stage_name;manifest=json.loads((stage/'manifest.json').read_text())
        assert not manifest['failures'] and manifest['warmup']==1
        assert len(manifest['cases'])==expected_cases and manifest['repeats']==repeats
        assert {c['threads'] for c in manifest['cases']}==workers
        inputs[str((stage/'manifest.json').relative_to(ROOT))]=sha(stage/'manifest.json')
        for original,expected in manifest['models'].items():
            name=relative(original);path=ROOT/name
            if name in manifest['source_snapshots']:path=stage/'snapshot'/name
            elif name.endswith('/configuration.json'):path=stage/'selected_configuration.json'
            assert path.is_file() and sha(path)==expected,(stage_name,name)
            inputs[str(path.relative_to(ROOT))]=expected
            if name.endswith(('.cpp','.h')) or name.startswith('build/'):
                assert name not in measured or measured[name]==expected,(stage_name,name)
                measured[name]=expected
        interface=read(stage/'all_methods.csv');global_rows=read(stage/'global_methods.csv')
        checks=read(stage/'verification.csv');comparison=read(stage/'comparison.csv')
        assert len(interface)==len(global_rows)==len(checks)==4*expected_cases
        assert len(comparison)==6*expected_cases
        for r in interface:
            assert r['converged']=='1' and 0<=float(r['final_residual'])<1e-8,r
        for r in global_rows:
            assert r['converged']=='1',r
            for key in ('true_global_residual','relative_direct_difference'):
                assert 0<=float(r[key])<1e-6,r
            if r['method'].startswith('GMRES'):
                assert int(r['gmres_restart'])==50 and float(r['true_global_residual'])<1e-8,r
        for r in checks:
            for key,limit in (('global_residual',1e-6),('relative_solution_error',1e-6),('continuity_defect',1e-6),('true_dual_residual',1e-8),('direct_residual',1e-10)):
                assert 0<=float(r[key])<limit,(r,key)
        for case in manifest['cases']:
            label=case['label'];selected=[r for r in comparison if r['benchmark_label']==label]
            assert {r['method'] for r in selected}==METHODS and len(selected)==6
            assert all(r['converged']=='1' and int(r['threads'])==case['threads'] for r in selected)
            assert all(math.isfinite(float(r['solve_mean_s'])) and float(r['solve_mean_s'])>0 and math.isfinite(float(r['solve_std_s'])) for r in selected)
            env=case['environment']
            assert int(env['OMP_NUM_THREADS'])==case['threads']
            assert env['OMP_DYNAMIC']=='FALSE' and env['OMP_MAX_ACTIVE_LEVELS']=='1'
            assert env['MKL_NUM_THREADS']==env['OPENBLAS_NUM_THREADS']=='1'
            assert '--VerifySolution' in case['command'] and '--VerifyOperators' in case['command']
            assert case['global_command'][case['global_command'].index('--GMRESRestart')+1]=='50'
            log=stage/'logs'/f'{label}_interface.log';text=log.read_text();inputs[str(log.relative_to(ROOT))]=sha(log)
            matches=re.findall(r'OP_VERIFY_CSV,([^,\n]+),([^,\n]+),([^,\n]+),([^\s,]+)',text)
            assert len(matches)==4,(label,matches)
            for method,block,symmetry,reference in matches:
                assert max(map(float,(block,symmetry,reference)))<1e-10
                operator_rows.append(dict(stage=stage_name,label=label,method=method,block_error=block,symmetry_defect=symmetry,reference_error=reference))
            certs=re.findall(r'SPD_CERT_CSV,([^,\n]+),([^,\n]+),([^\s,]+)',text)
            grams=re.findall(r'RITZ_METRIC_CSV,([^,\n]+),([^\s,]+)',text)
            assert len(certs)==len(grams)==2,(label,certs,grams)
            for rank,margin,pair in certs:
                assert int(rank)>0 and float(margin)>0 and 0<=float(pair)<1e-8
                certificates.append(dict(stage=stage_name,label=label,rank=rank,scaled_margin=margin,pair_defect=pair))
            assert all(0<=float(defect)<1e-8 for rank,defect in grams)
            global_log=stage/'logs'/f'{label}_global.log';text=global_log.read_text();inputs[str(global_log.relative_to(ROOT))]=sha(global_log)
            assembly=re.search(r'Assembly audit: relative matrix difference = (\S+), relative RHS difference = (\S+)',text)
            assert assembly and max(map(float,assembly.groups()))<1e-10,label
            assert len(re.findall('GLOBAL_VERIFY_CSV,',text))==4,label
        events=json.loads((stage/'process_events.json').read_text())
        pauses={(e['pid'],e['start']) for e in events if e['action']=='pause'}
        resumes={(e['pid'],e['start']) for e in events if e['action']=='resume'}
        assert pauses==resumes,(stage_name,pauses-resumes)
        stages[stage_name]=dict(paired_cases=expected_cases,executions=2*expected_cases,solution_checks=8*expected_cases,operator_checks=4*expected_cases,repeats=repeats,restored_process_identities=len(resumes))
        total_pairs+=expected_cases;total_checks+=8*expected_cases
        for name in ('all_methods.csv','global_methods.csv','comparison.csv','verification.csv','process_events.json','selected_configuration.json'):
            path=stage/name;inputs[str(path.relative_to(ROOT))]=sha(path)
    assert 'GMRES_ALGEBRA_PASS,14' in (args.root/'smoke/logs/gmres_algebra.log').read_text()
    final=json.loads((args.root/'final/manifest.json').read_text())
    parallel=json.loads((args.root/'parallel/manifest.json').read_text())
    frozen={c['label'].rsplit('_t',1)[0]:c for c in final['cases'] if c['threads']==6}
    keys=('model','local_rank','degree','refinements','split')
    flags=('--GlobalSpectralCorrectionRank','--GlobalSpectralCorrectionOversampling','--GlobalSpectralCorrectionPower','--GlobalSpectralCorrectionResidualTolerance','--SpectralCorrectionRank')
    for case in final['cases']+parallel['cases']:
        ref=frozen[case['label'].rsplit('_t',1)[0]]
        assert all(case[k]==ref[k] for k in keys),case['label']
        assert all(case['command'][case['command'].index(k)+1]==ref['command'][ref['command'].index(k)+1] for k in flags),case['label']
    for name,rows in (('operator_checks.csv',operator_rows),('positivity_certificates.csv',certificates)):
        with (args.output/name).open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report=dict(status='PASS',paired_cases=total_pairs,solver_executions=2*total_pairs,independent_solution_checks=total_checks,operator_checks=len(operator_rows),gmres_algebra_fixtures=14,stages=stages,input_sha256=inputs,measured_source_and_binary_sha256=measured,
                scope='Counts are executions and method checks; the paper has sixteen distinct PDE configurations. Smoke is excluded from paper timings. AF-IETI labels in permanent CSVs are legacy keys; the implementation and manuscript use IETI-DP with strongly imposed Dirichlet data.')
    (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('input_sha256','measured_source_and_binary_sha256','stages')},indent=2))


if __name__=='__main__':main()
