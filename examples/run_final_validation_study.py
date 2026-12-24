#!/usr/bin/env python3
"""Revalidate correctness and compare frozen candidate recipes on all CPU workers.

Screening chooses a checkpoint; confirmation and the fixed suite are separate
processes. All candidates include none, scaled Dirichlet, and the identical
global correction on scaled Dirichlet. Historical bundles remain immutable.
"""
import argparse
import csv
import json
import math
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import run_dominance_preconditioner_study as d

ROOT = d.REPO
OUT = ROOT/'latex_experiments/neural_results/final_validation_20261005'


def read(path):
    with path.open() as stream: return list(csv.DictReader(stream))


def write(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def environment(threads):
    env = d.runtime_environment(threads)
    env.update(OMP_DYNAMIC='FALSE', OMP_PROC_BIND='close', OMP_PLACES=','.join('{'+str(cpu)+'}' for cpu in sorted(os.sched_getaffinity(0))),
               OMP_MAX_ACTIVE_LEVELS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    return env


def run(stage, specifications, repeats):
    out = OUT/stage
    out.mkdir(parents=True,exist_ok=False)
    for folder in ('raw','logs','convergence','figures'): (out/folder).mkdir()
    models = sorted({Path(case.model) for case,_,_,_ in specifications})
    artifacts = [ROOT/'filedata/domain2d/yeti_mp2.xml',ROOT/'filedata/ieti_geom/teapot.xml',ROOT/'build/examples/CMakeFiles/ieti_nn_example.dir/flags.make',d.BINARY,ROOT/'examples/ieti_nn_example.cpp',ROOT/'examples/gsNeuralPrec.h',
                 ROOT/'examples/gsBenchDiscretization.h',ROOT/'src/gsSolver/gsAdditiveOp.hpp',
                 Path(__file__),*models,*[p for m in models for p in m.parent.glob(m.name+'.*')]]
    manifest = {'created':datetime.now().astimezone().isoformat(),'repeats':repeats,
                'warmup':1,'threads':sorted({s[1] for s in specifications}),
                'hardware':platform.uname()._asdict(),'available_logical_cpus':os.cpu_count(),'cpu_topology':subprocess.check_output(['lscpu','-J'],text=True),'cpu_affinity':sorted(os.sched_getaffinity(0)),
                'environment':{k:environment(12)[k] for k in ('OMP_DYNAMIC','OMP_PROC_BIND','OMP_PLACES','OMP_MAX_ACTIVE_LEVELS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
                'binary':{'path':str(d.BINARY),'sha256':d.sha256(d.BINARY)},
                'models':{str(p):d.sha256(p) for p in artifacts if p.is_file()},
                'cases':[],'failures':[],
                'timing_definition':'Complete warmed PCG solve, all low-rank products included; setup and independent direct-solution audits excluded.',
                'selection_scope':'Retained native checkpoints and explicitly recorded local/global correction recipes; no universal optimality claim.'}
    allrows,verification = [],[]
    for case,threads,local,global_on in specifications:
        cmd = d.command_for(case,repeats,100,out,True,local)
        cmd.append('--VerifySolution')
        if not global_on:
            cmd[cmd.index('--GlobalSpectralCorrectionRank')+1]='0'
            cmd[cmd.index('--GlobalSpectralCorrectionOversampling')+1]='0'
            cmd.remove('--ClassicalGlobalCorrection')
        manifest['cases'].append({**asdict(case),'threads':threads,'local_rank':local,'global_on':global_on,'command':cmd})
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        log = out/'logs'/f'{case.label}.log'
        with log.open('w') as stream:
            stream.write('COMMAND '+' '.join(cmd)+'\n');stream.flush()
            result = subprocess.run(cmd,cwd=ROOT,env=environment(threads),stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            manifest['failures'].append({'label':case.label,'exit':result.returncode,'expected':False})
            (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
            raise RuntimeError(f'{case.label}: exit {result.returncode}, see {log}')
        rows = read(out/'raw'/f'{case.label}.csv')
        for row in rows:
            assert row['converged']=='1' and float(row['final_residual'])<1e-8,row
            assert math.isfinite(float(row['solve_mean_s'])) and float(row['solve_mean_s'])>0,row
        checks = [next(csv.reader([line])) for line in log.read_text().splitlines() if line.startswith('VERIFY_CSV,')]
        assert len(checks)==len(rows),(case.label,checks)
        for check in checks:
            verification.append(dict(label=case.label,method=check[1],global_residual=check[2],
                                     relative_solution_error=check[3],continuity_defect=check[4],
                                     true_dual_residual=check[5],direct_residual=check[6]))
        allrows.extend({**r,'threads':threads,'local_rank':local,'global_on':int(global_on)} for r in rows)
        shutil.copyfile(log,out/f'{case.label}.log')
        histories = [r for r in read(out/'convergence'/f'{case.label}.csv') if not r['method'].startswith('scaled Dirichlet +')]
        write(out/f'{case.label}__convergence.csv',histories)
        n = rows[0]
        print(case.label,'N',n['iterations'],f"{1000*float(n['solve_mean_s']):.3f} ms",flush=True)
    write(out/'all_methods.csv',allrows)
    write(out/'benchmark.csv',[{k:v for k,v in r.items() if k not in ('threads','local_rank','global_on')}
                                for r in allrows if not r['method'].startswith('scaled Dirichlet +')])
    write(out/'verification.csv',verification)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    subprocess.run(['python3',str(ROOT/'.agents/skills/preconditioner-experiments/scripts/audit_experiment_bundle.py'),str(out),'--strict'],check=True)


def screen_specs():
    audit=json.loads((OUT/'historical_audit.json').read_text())
    result=[]
    for domain,base in [('yeti',d.CASES[1]),('teapot',d.CASES[9])]:
        pool=[x['model'] for x in audit['candidates'][domain][:6]]
        for cell in ('L0D1','L1D1','L0D0'):
            name='shared_L0D0' if cell=='L0D0' else f'{domain}_{cell}'
            pool.append(str(ROOT/f'hypernos/runs/technique_ablation_20260904/{name}/{name}.onnx'))
        pool.append(base.model)
        for index,model in enumerate(dict.fromkeys(pool)):
            for local in (0,4):
                for global_on in (False,True):
                    label=f'{domain}_m{index}_c{local}_g{int(global_on)}_t12'
                    result.append((replace(base,label=label,model=model),12,local,global_on))
    return result


def winners():
    rows=read(OUT/'screen/all_methods.csv')
    chosen={}
    for domain in ('yeti','teapot'):
        candidates=[r for r in rows if r['benchmark_label'].startswith(domain) and r['method'].startswith('neural')]
        # Normalize by the same-process exact baseline to reduce system drift.
        def score(r):
            baseline=next(x for x in rows if x['benchmark_label']==r['benchmark_label'] and x['method']=='scaled Dirichlet')
            return float(r['solve_mean_s'])/float(baseline['solve_mean_s'])
        chosen[domain]=min(candidates,key=score)
    (OUT/'screen_selection.json').write_text(json.dumps(chosen,indent=2)+'\n')
    return chosen


def coverage_specs():
    """Complete model/domain coverage without deduplicating across domains."""
    audit=json.loads((OUT/'historical_audit.json').read_text());specs=[]
    for domain,base in [('yeti',d.CASES[1]),('teapot',d.CASES[9])]:
        tested={x['model'] for p in OUT.glob('*/manifest.json')
                if p.parent.name!='coverage_completion'
                for x in json.loads(p.read_text()).get('cases',[])
                if x.get('domain')==domain and x['degree']==2 and
                x['refinements']==2 and x['split']==0}
        for index,item in enumerate(audit['candidates'][domain]):
            if item['model'] in tested:continue
            for rank in ((0,4) if domain=='yeti' else (0,4,8)):
                specs.append((replace(base,label=f'{domain}_coverage{index}_c{rank}_t6',model=item['model']),6,rank,True))
        selected=json.loads((OUT/('final' if domain=='yeti' else 'final_revision')/'manifest.json').read_text())
        anchor=next(x for x in selected['cases'] if x['label']==base.label+'_t6')
        specs.append((replace(base,label=base.label+'_coverage_anchor_t6',model=anchor['model']),6,anchor['local_rank'],True))
    return specs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('screen','screen_extra','coverage_completion','confirm','suite','selected','physical','local_budget','surface_budget','final','final_parallel','final_revision','final_parallel_revision','parallel','classical'),required=True)
    args=parser.parse_args()
    if args.stage=='screen': run('screen',screen_specs(),10)
    elif args.stage=='screen_extra':
        audit=json.loads((OUT/'historical_audit.json').read_text());specs=[]
        prior={(item['domain'],item['model']) for item in json.loads((OUT/'screen/manifest.json').read_text())['cases']}
        for domain,base in [('yeti',d.CASES[1]),('teapot',d.CASES[9])]:
            for index,item in enumerate(audit['candidates'][domain]):
                if (domain,item['model']) in prior:continue
                for local in (0,4):
                    specs.append((replace(base,label=f'{domain}_extra{index}_c{local}_t12',model=item['model']),12,local,True))
        run('screen_extra',specs,20)
    elif args.stage=='coverage_completion':run('coverage_completion',coverage_specs(),100)
    elif args.stage=='selected':
        rows=read(OUT/'suite/all_methods.csv');specs=[];choice={}
        for case in d.CASES:
            pool=[r for r in rows if r['benchmark_label'].startswith(case.label+'_m') and r['method'].startswith('neural') and r['local_rank']=='4']
            best=min(pool,key=lambda r:float(r['solve_mean_s']))
            choice[case.label]=best
            specs.append((replace(case,label=case.label+'_t12',model=best['model']),12,4,True))
        (OUT/'selected_configuration.json').write_text(json.dumps(choice,indent=2)+'\n')
        run('selected',specs,100)
    elif args.stage=='confirm':
        chosen=winners(); specs=[]
        for domain,base in [('yeti',d.CASES[1]),('teapot',d.CASES[9])]:
            top=[r for r in read(OUT/'screen/all_methods.csv') if r['benchmark_label'].startswith(domain) and r['method'].startswith('neural')]
            top=sorted(top,key=lambda r:float(r['solve_mean_s']))[:3]
            for i,r in enumerate(top):
                specs.append((replace(base,label=f'{domain}_confirm{i}_t12',model=r['model']),12,int(r['local_rank']),bool(int(r['global_on']))))
        run('confirm',specs,100)
    elif args.stage=='suite':
        chosen=json.loads((OUT/'screen_selection.json').read_text()); specs=[]
        for case in d.CASES:
            r=chosen[case.domain]
            model=r['model'] if case.degree==2 and case.refinements==2 and case.split==0 else case.model
            pool=[model]
            alternative=ROOT/f'hypernos/runs/journal_native_20260722/general_p{case.degree}r{case.refinements}/general_p{case.degree}r{case.refinements}.onnx'
            if alternative.is_file() and (case.domain=='teapot' or case.split>0) and str(alternative)!=model:
                pool.append(str(alternative))
            for index,candidate in enumerate(pool):
                for local in (0,4):
                    specs.append((replace(case,label=case.label+f'_m{index}_c{local}_t12',model=candidate),12,local,True))
        run('suite',specs,40)
    elif args.stage=='physical':
        chosen=json.loads((OUT/'selected_configuration.json').read_text())
        run('physical',[(replace(case,label=case.label+'_t6',model=chosen[case.label]['model']),6,4,True) for case in d.CASES],100)
    elif args.stage=='local_budget':
        chosen=json.loads((OUT/'selected_configuration.json').read_text())
        smoke=d.CASES[12]
        run('local_budget_smoke',[(replace(smoke,label='teapot_p3r2_c8_smoke',model=chosen[smoke.label]['model']),6,8,True)],3)
        specs=[]
        for case in (d.CASES[1],d.CASES[12],d.CASES[13]):
            for rank in (4,8,12):specs.append((replace(case,label=case.label+f'_c{rank}_t6',model=chosen[case.label]['model']),6,rank,True))
        run('local_budget',specs,100)
    elif args.stage=='surface_budget':
        chosen=json.loads((OUT/'selected_configuration.json').read_text());specs=[]
        for case in d.CASES[8:]:
            if case.degree>=3:continue
            for rank in (4,8,12):specs.append((replace(case,label=case.label+f'_c{rank}_t6',model=chosen[case.label]['model']),6,rank,True))
        run('surface_budget',specs,60)
    elif args.stage=='final':
        choice=json.loads((OUT/'selected_configuration.json').read_text())
        surface=read(OUT/'surface_budget/all_methods.csv')+read(OUT/'local_budget/all_methods.csv');specs=[];frozen={}
        for case in d.CASES:
            model=choice[case.label]['model'];local=4
            if case.domain=='teapot':
                pool=[r for r in surface if r['benchmark_label'].startswith(case.label+'_c') and r['method'].startswith('neural')]
                best=min(pool,key=lambda r:float(r['solve_mean_s']))
                local=int(best['local_rank'])
            frozen[case.label]={'model':model,'local_rank':local}
            for threads in (6,12):specs.append((replace(case,label=case.label+f'_t{threads}',model=model),threads,local,True))
        (OUT/'final_configuration.json').write_text(json.dumps(frozen,indent=2)+'\n')
        run('final',specs,100)
    elif args.stage=='final_revision':
        chosen=json.loads((OUT/'final_configuration.json').read_text());specs=[]
        for case in (d.CASES[9],d.CASES[11],d.CASES[14]):
            item=chosen[case.label]
            for threads in (6,12):specs.append((replace(case,label=case.label+f'_t{threads}',model=item['model']),threads,item['local_rank'],True))
        run('final_revision',specs,100)
    elif args.stage=='final_parallel_revision':
        chosen=json.loads((OUT/'final_configuration.json').read_text());case=d.CASES[9];item=chosen[case.label]
        run('final_parallel_revision',[(replace(case,label=case.label+f'_t{threads}',model=item['model']),threads,item['local_rank'],True) for threads in (1,6,12)],40)
    elif args.stage=='final_parallel':
        chosen=json.loads((OUT/'final_configuration.json').read_text());specs=[]
        for case in (d.CASES[1],d.CASES[2],d.CASES[7],d.CASES[9],d.CASES[10],d.CASES[15]):
            item=chosen[case.label]
            for threads in (1,6,12):specs.append((replace(case,label=case.label+f'_t{threads}',model=item['model']),threads,item['local_rank'],True))
        run('final_parallel',specs,40)
    elif args.stage=='parallel':
        chosen=json.loads((OUT/'selected_configuration.json').read_text());specs=[]
        for case in (d.CASES[1],d.CASES[2],d.CASES[7],d.CASES[9],d.CASES[10],d.CASES[15]):
            model=chosen[case.label]['model']
            for threads in (1,6,12):specs.append((replace(case,label=f'{case.label}_t{threads}',model=model),threads,4,True))
        run('parallel',specs,40)
    else:
        out=OUT/'classical';out.mkdir(exist_ok=False)
        manifest={'created':datetime.now().astimezone().isoformat(),'repeats':40,'cases':[],'failures':[],
                  'binary_sha256':d.sha256(ROOT/'build/bin/solver_benchmark_example')}
        for domain,geo in [('yeti','domain2d/yeti_mp2.xml'),('teapot','ieti_geom/teapot.xml')]:
            for refinement,threads in [(r,t) for r in (2,3,4) for t in (6,12)]:
                label=f'{domain}_r{refinement}_t{threads}'
                cmd=[str(ROOT/'build/bin/solver_benchmark_example'),'--Geometry',geo,'--SplitPatches','0','--Degree','2','--Refinements',str(refinement),'--num_run','40','--PaperControls','--Solvers','CG,GMRES,Multigrid','--Preconditioners','no prec,Jacobi,symm. Gauss-Seidel,ILU,multigrid','--benchmark_csv',str(out/f'{label}.csv')]
                manifest['cases'].append({'label':label,'command':cmd,'threads':threads})
                with (out/f'{label}.log').open('w') as f:
                    f.write('COMMAND '+' '.join(cmd)+'\n');f.flush()
                    p=subprocess.run(cmd,env=environment(threads),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
                if p.returncode:raise RuntimeError(label)
                print(label,'complete',flush=True)
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
