#!/usr/bin/env python3
"""One frozen neural strategy against the five requested classical controls.

Each PDE is run sequentially with identical worker settings. The interface
driver also records the pre-existing attribution control; it is not another
proposed strategy in the focused manuscript. No screening is performed here.
"""
import argparse
import csv
import json
import math
import os
import shutil
import signal
import subprocess
from datetime import datetime
from pathlib import Path

import run_dominance_preconditioner_study as d
from run_final_validation_study import environment,read,write
from run_parallel_upgrade_study import ComputeGuard,interrupted

ROOT=d.REPO
SOURCE=ROOT/'latex_experiments/neural_results/parallel_upgrade_20261005'
OUT=ROOT/'latex_experiments/neural_results/focused_comparison_20261005'
GLOBAL=ROOT/'build/bin/solver_benchmark_example'


def execute(cmd,path,env):
    with path.open('w') as stream:
        stream.write('COMMAND '+json.dumps(cmd)+'\n');stream.flush()
        child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:code=child.wait()
        finally:
            if child.poll() is None:os.killpg(child.pid,signal.SIGTERM);child.wait()
    if code:raise RuntimeError(f'Exit {code}; see {path}')


def run(stage,repeats,source_manifest=None,additional_artifacts=()):
    out=OUT/stage;out.mkdir(parents=True,exist_ok=False)
    for name in ('interface','global','logs','convergence','figures','snapshot'):(out/name).mkdir()
    source=source_manifest or json.loads((SOURCE/'final/manifest.json').read_text())
    if source_manifest is not None:cases=source['cases']
    elif stage=='smoke':cases=[x for x in source['cases'] if x['label'] in ('yeti_p2r2_t6','teapot_p2r2_t6')]
    elif stage=='final':cases=source['cases']
    elif stage=='parallel':
        labels={x.label for x in (d.CASES[i] for i in (1,2,7,9,10,15))}
        parallel=json.loads((SOURCE/'parallel/manifest.json').read_text())
        cases=[x for x in parallel['cases'] if x['label'].rsplit('_t',1)[0] in labels]
    else:raise ValueError(stage)
    artifacts=[ROOT/'examples/solver_benchmark_example.cpp',ROOT/'examples/gsBenchRightGMRES.h',
               ROOT/'examples/ieti_nn_example.cpp',ROOT/'examples/gsParallelPatchOp.h',ROOT/'examples/gsNeuralPrec.h',
               ROOT/'examples/gsBenchDiscretization.h',Path(__file__),ROOT/'examples/plot_focused_solver_comparison.py',
               ROOT/'examples/replay_focused_solver_comparison.py',
               ROOT/'filedata/domain2d/yeti_mp2.xml',ROOT/'filedata/ieti_geom/teapot.xml',
               ROOT/'build/lib/libgismo.so.25.7.0',GLOBAL,d.BINARY,*additional_artifacts]
    for case in cases:
        model=Path(case['model']);assert d.sha256(model)==source['models'][case['model']]
        artifacts.extend([model,model.parent/'config.json',*model.parent.glob(model.name+'.*')])
    snapshots={}
    for path in artifacts:
        if path.is_file() and ('examples' in path.parts or path in (GLOBAL,d.BINARY)):
            target=out/'snapshot'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target);snapshots[str(path.relative_to(ROOT))]=str(target.relative_to(ROOT))
    configuration=out/'selected_configuration.json'
    original_configuration=SOURCE/'configuration.json'
    if not original_configuration.is_file():original_configuration=SOURCE/'final/selected_configuration.json'
    if original_configuration.is_file():configuration.write_bytes(original_configuration.read_bytes())
    else:configuration.write_text(json.dumps(dict(cases=cases),indent=2)+'\n')
    manifest=dict(created=datetime.now().astimezone().isoformat(),repeats=repeats,warmup=1,
                  cpu_topology=subprocess.check_output(['lscpu','-J'],text=True),cpu_affinity=sorted(os.sched_getaffinity(0)),
                  source_snapshots=snapshots,models={str(p):d.sha256(p) for p in artifacts if p.is_file()},
                  cases=[],failures=[],timing_definition='Complete warmed solve; assembly/factorization/cache/inference/spectral construction and independent audits excluded.',
                  gmres='Right-preconditioned restarted GMRES(50), incremental Givens, selective reorthogonalization, true residual at restart/termination.',
                  active_methods=['Neural IETI','AF-IETI (None)','AF-IETI + SD','PCG + SGS','GMRES(50) + SGS','Direct LDLT'])
    def save():(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    interface_rows=[];global_rows=[];checks=[];comparisons=[]
    save()
    with ComputeGuard(out/'process_events.json') as guard:
        if stage=='smoke':
            execute([str(GLOBAL),'--GMRESSelfTest'],out/'logs/gmres_algebra.log',environment(6))
            assert 'GMRES_ALGEBRA_PASS,14' in (out/'logs/gmres_algebra.log').read_text()
        for position,case in enumerate(cases):
            guard.refresh();label=case['label'];threads=case['threads'];env=environment(threads)
            interface=list(case['command'])
            for key,value in (('--benchmark_csv',out/'interface'/f'{label}.csv'),
                              ('--convergence_csv',out/'convergence'/f'{label}.csv'),('--num_run',repeats)):
                interface[interface.index(key)+1]=str(value)
            global_cmd=[str(GLOBAL),'--Geometry',case['geometry'],'--SplitPatches',str(case['split']),
                        '--Degree',str(case['degree']),'--Refinements',str(case['refinements']),
                        '--SquareDiscretization','global','--BoundaryConditions','d','--Primals','c',
                        '--Solver.Tolerance','1e-8','--Solver.MaxIterations','1000','--num_run',str(repeats),
                        '--FocusedControls','--GMRESRestart','50','--benchmark_csv',str(out/'global'/f'{label}.csv')]
            if case.get('global_command'):
                global_cmd=list(case['global_command']);global_cmd[0]=str(GLOBAL)
                for key,value in (('--benchmark_csv',out/'global'/f'{label}.csv'),('--num_run',repeats)):
                    global_cmd[global_cmd.index(key)+1]=str(value)
            item={**case,'command':interface,'global_command':global_cmd,
                  'execution_order':'global then interface' if position%2==0 else 'interface then global',
                  'environment':{k:v for k,v in env.items() if k.startswith('OMP_') or k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','LD_LIBRARY_PATH')}}
            manifest['cases'].append(item);save()
            commands=[('global',global_cmd),('interface',interface)]
            if position%2:commands.reverse()
            for kind,cmd in commands:execute(cmd,out/'logs'/f'{label}_{kind}.log',env)
            nrows=read(out/'interface'/f'{label}.csv');grows=read(out/'global'/f'{label}.csv')
            assert len(nrows)==4 and len(grows)==4,(label,len(nrows),len(grows))
            global_rows.extend({**x,'benchmark_label':label,'threads':threads} for x in grows)
            interface_rows.extend({**x,'threads':threads} for x in nrows)
            text=(out/'logs'/f'{label}_interface.log').read_text()
            verified=[next(csv.reader([s])) for s in text.splitlines() if s.startswith('VERIFY_CSV,')]
            assert len(verified)==4
            solution_checks={}
            for x in verified:
                row=dict(label=label,method=x[1],global_residual=x[2],relative_solution_error=x[3],
                         continuity_defect=x[4],true_dual_residual=x[5],direct_residual=x[6])
                checks.append(row);solution_checks[x[1]]=row
                assert max(float(row[k]) for k in ('global_residual','relative_solution_error','continuity_defect'))<1e-6,row
                assert float(row['true_dual_residual'])<1e-8,row
            global_text=(out/'logs'/f'{label}_global.log').read_text()
            assert 'Assembly audit:' in global_text and 'Solution audit:' in global_text
            selected=[]
            for row in nrows:
                assert row['converged']=='1' and float(row['final_residual'])<1e-8,row
                name=('Neural IETI' if row['method'].startswith('neural') else
                      'AF-IETI + SD' if row['method']=='scaled Dirichlet' else
                      'AF-IETI (None)' if row['method']=='none' else None)
                if name:selected.append((name,row,solution_checks[row['method']]))
            for row in grows:
                if row['method'].startswith('IETI'):continue
                assert row['converged']=='1',(label,row)
                assert float(row['true_global_residual'])<1e-6 and float(row['relative_direct_difference'])<1e-6,row
                name=('Direct LDLT' if row['method'].startswith('Direct') else
                      'PCG + SGS' if row['method'].startswith('CG') else 'GMRES(50) + SGS')
                selected.append((name,row,dict(global_residual=row['true_global_residual'],relative_solution_error=row['relative_direct_difference'])))
            for name,row,audit in selected:
                assert math.isfinite(float(row['solve_mean_s'])) and float(row['solve_mean_s'])>0,row
                comparisons.append(dict(benchmark_label=label,domain=case['domain'],degree=case['degree'],refinements=case['refinements'],
                                        split=case['split'],threads=threads,patches=nrows[0]['patches'],lagrange_dofs=case['lagrange_dofs'],
                                        global_dofs=grows[0]['global_dofs'],method=name,model=case['model'] if name=='Neural IETI' else '',
                                        solve_mean_s=row['solve_mean_s'],solve_std_s=row['solve_std_s'],iterations=row['iterations'],
                                        global_residual=audit['global_residual'],relative_solution_error=audit['relative_solution_error'],
                                        converged=row['converged']))
            neural=next(x for x in nrows if x['method'].startswith('neural'))
            direct=next(x for x in grows if x['method'].startswith('Direct'))
            print(label,f"Neural {1e3*float(neural['solve_mean_s']):.3f} ms; direct {1e3*float(direct['solve_mean_s']):.3f} ms",flush=True)
    write(out/'all_methods.csv',interface_rows);write(out/'global_methods.csv',global_rows)
    write(out/'comparison.csv',comparisons);write(out/'verification.csv',checks)
    write(out/'benchmark.csv',[x for x in interface_rows if not x['method'].startswith('scaled Dirichlet +')])
    for case in cases:
        label=case['label'];shutil.copy2(out/'logs'/f'{label}_interface.log',out/f'{label}.log')
        write(out/f'{label}__convergence.csv',[x for x in read(out/'convergence'/f'{label}.csv') if not x['method'].startswith('scaled Dirichlet +')])
    save()
    subprocess.run(['python3',str(ROOT/'examples/plot_focused_solver_comparison.py'),str(out)],check=True)
    subprocess.run(['python3',str(ROOT/'.agents/skills/preconditioner-experiments/scripts/audit_experiment_bundle.py'),str(out),'--strict'],check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=('smoke','final','parallel'),required=True)
    parser.add_argument('--repeats',type=int);args=parser.parse_args()
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    run(args.stage,args.repeats or (3 if args.stage=='smoke' else 100 if args.stage=='final' else 40))
