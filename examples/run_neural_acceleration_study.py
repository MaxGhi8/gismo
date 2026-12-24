#!/usr/bin/env python3
"""Six-worker neural optimization with frozen, vanilla and matched controls."""
import argparse
import csv
import json
import math
import re
import shutil
import signal
import subprocess
from datetime import datetime
from pathlib import Path
import run_dominance_preconditioner_study as d
from run_final_validation_study import environment,read,write
from run_parallel_upgrade_study import ComputeGuard,interrupted
from run_focused_solver_comparison import execute

ROOT=d.REPO
OUT=ROOT/'latex_experiments/neural_results/neural_acceleration_20261005'
SOURCE=ROOT/'latex_experiments/neural_results/focused_comparison_20261005/final'


def command(case,out,variant,repeats):
    cmd=list(case['command']);label=case['label'].rsplit('_t',1)[0]+'__'+variant+'_t6'
    if '--ClassicalGlobalCorrection' in cmd:cmd.remove('--ClassicalGlobalCorrection')
    if variant=='previous':cmd[0]=str(OUT/'baseline/build/bin/ieti_nn_example')
    else:
        cmd[0]=str(d.BINARY)
        if '--DenseExactCache' in cmd:cmd.remove('--DenseExactCache')
        cmd+=['--VanillaControls','--NeuralTraceCache','--MatchedTraceControl']
        if variant=='assembled':cmd.append('--NeuralAssemblyCache')
        if variant=='simd':cmd.append('--NeuralSIMD')
        if variant=='fast':cmd+=['--NeuralSIMD','--ParallelPrimalTrace','--FuseNeuralProducts']
        for key,value in case.get('candidate_overrides',{}).items():
            if key in cmd:cmd[cmd.index(key)+1]=str(value)
            else:cmd.extend([key,str(value)])
    for key,value in (('--num_run',repeats),('--apply_repeats',1000),('--benchmark_label',label),
                      ('--benchmark_csv',out/'raw'/f'{label}.csv'),('--convergence_csv',out/'convergence'/f'{label}.csv')):
        cmd[cmd.index(key)+1]=str(value)
    return label,cmd


def run(stage,repeats,specifications=None,candidate_override=None):
    out=OUT/stage;out.mkdir(parents=True,exist_ok=False)
    for name in ('raw','logs','convergence','figures','snapshot'):(out/name).mkdir()
    source=json.loads((SOURCE/'manifest.json').read_text())
    cases=specifications or [c for c in source['cases'] if c['threads']==6]
    ids=({'smoke':(1,2,9,15),'screen':(1,2,7,9,10,15),
          'assembly_smoke':(1,2,9,15),'assembly_screen':(1,2,7,9,10,15)}).get(stage)
    if stage in ('simd_smoke','simd_screen','fast_smoke','fast_screen'):ids=(1,2,9,15) if stage.endswith('smoke') else (1,2,7,9,10,15)
    if stage in ('kernel_smoke','kernel_screen','transfer_smoke','transfer_screen'):ids=(1,2,9,15) if stage.endswith('smoke') else (1,2,7,9,10,15)
    if ids is not None and specifications is None:cases=[cases[i] for i in ids]
    candidate='assembled' if stage.startswith('assembly_') else 'simd' if stage.startswith('simd_') else 'trace'
    if candidate_override:candidate=candidate_override
    elif stage.startswith('fast_'):candidate='fast'
    elif stage.startswith('kernel_'):candidate='fast'
    elif stage.startswith('transfer_'):candidate='fast'
    variants=['previous',candidate]
    files=[ROOT/'examples/ieti_nn_example.cpp',ROOT/'examples/gsTraceCachedIetiOp.h',ROOT/'examples/gsAssembledInterfaceOp.h',ROOT/'examples/gsNeuralArithmetic.h',ROOT/'examples/gsParallelPatchOp.h',ROOT/'examples/gsNeuralPrec.h',ROOT/'examples/gsBenchDiscretization.h',Path(__file__),ROOT/'examples/run_neural_acceleration_rank_sweep.py',ROOT/'examples/build_neural_acceleration.py',ROOT/'examples/plot_neural_acceleration.py',ROOT/'examples/solver_benchmark_example.cpp',ROOT/'examples/gsBenchRightGMRES.h',ROOT/'build/examples/CMakeFiles/ieti_nn_example.dir/flags.make',ROOT/'filedata/domain2d/yeti_mp2.xml',ROOT/'filedata/ieti_geom/teapot.xml',d.BINARY,ROOT/'build/bin/solver_benchmark_example',ROOT/'build/lib/libgismo.so.25.7.0']
    files += [ROOT/'examples'/name for name in ('run_neural_acceleration_target_sweep.py','run_neural_acceleration_checkpoint_sweep.py','run_neural_acceleration_rank_extension.py','run_neural_acceleration_local_sweep.py','run_neural_acceleration_deployment.py') if (ROOT/'examples'/name).is_file()]
    files += [SOURCE/'manifest.json']
    for path in files:
        target=out/'snapshot'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    baseline=json.loads((OUT/'baseline/sha256.json').read_text())
    assert d.sha256(ROOT/'build/lib/libgismo.so.25.7.0')==baseline['build/lib/libgismo.so.25.7.0']
    assert d.sha256(ROOT/'build/bin/solver_benchmark_example')==baseline['build/bin/solver_benchmark_example']
    model_files=set()
    for c in cases:
        models={c['model'],c['command'][c['command'].index('--model')+1],c.get('candidate_overrides',{}).get('--model',c['model'])}
        for name in models:
            model=Path(name);model_files.add(model)
            model_files.update(p for p in [*model.parent.glob('*.json'),*model.parent.glob(model.name+'.*')] if p.is_file())
    manifest=dict(created=datetime.now().astimezone().isoformat(),threads=6,repeats=repeats,warmup=1,
                  cpu_topology=subprocess.check_output(['lscpu','-J'],text=True),cases=[],failures=[],
                  models={str(p):d.sha256(p) for p in files+list(model_files)},baseline_sha256=baseline,
                  timing_definition='Complete warmed PCG with exact interface action and all preconditioner products; setup and audits excluded.',
                  hypotheses='Jump-supported local inverse caching preserves F and removes full-local back-solves. Frozen previous neural and matched-cache SD distinguish implementation from learning.',
                  controls='Classical controls use unmodified G+Smo Schur/SD applications; prior controls retain the frozen optimized cache policy for a stronger additional time reference.')
    def save():(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[];checks=[];operators=[];summary=[]
    save()
    with ComputeGuard(out/'process_events.json') as guard:
        for position,case in enumerate(cases):
            order=variants if position%2==0 else list(reversed(variants))
            group={}
            for variant in order:
                guard.refresh();label,cmd=command(case,out,variant,repeats);env=environment(6)
                manifest['cases'].append({**case,'label':label,'model':cmd[cmd.index('--model')+1],'variant':variant,'command':cmd,'threads':6,
                    'environment':{k:v for k,v in env.items() if k.startswith('OMP_') or k in ('LD_LIBRARY_PATH','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}});save()
                log=out/'logs'/f'{label}.log'
                execute(cmd,log,env)
                data=read(out/'raw'/f'{label}.csv');text=log.read_text()
                assert len(data)==(3 if variant=='previous' else 4),label
                for r in data:
                    assert r['converged']=='1' and float(r['final_residual'])<1e-8,r
                    assert math.isfinite(float(r['solve_mean_s'])) and float(r['solve_mean_s'])>0,r
                    r.update(threads=6,variant=variant);rows.append(r)
                verified=[next(csv.reader([s])) for s in text.splitlines() if s.startswith('VERIFY_CSV,')]
                assert len(verified)==len(data),label
                for v in verified:
                    assert max(map(float,v[2:5]))<1e-6 and float(v[5])<1e-8,(label,v)
                    checks.append(dict(label=label,method=v[1],global_residual=v[2],relative_solution_error=v[3],continuity_defect=v[4],true_dual_residual=v[5],direct_residual=v[6]))
                ops=re.findall(r'OP_VERIFY_CSV,([^,\n]+),([^,\n]+),([^,\n]+),([^\s,]+)',text)
                assert len(ops)==(4 if variant=='previous' else 6),label
                for m,b,s,r in ops:
                    assert max(map(float,(b,s,r)))<1e-10,(label,m)
                    operators.append(dict(label=label,method=m,block_error=b,symmetry_defect=s,reference_error=r))
                cert=re.findall(r'SPD_CERT_CSV,([^,\n]+),([^,\n]+),([^\s,]+)',text)
                rank=int(cmd[cmd.index('--GlobalSpectralCorrectionRank')+1])
                assert len(cert)==(1 if rank else 0),label
                if rank:assert float(cert[0][1])>0 and float(cert[0][2])<1e-8,label
                shutil.copy2(log,out/f'{label}.log')
                write(out/f'{label}__convergence.csv',[r for r in read(out/'convergence'/f'{label}.csv') if 'matched caches' not in r['method']])
                group[variant]=data
                n=next(r for r in data if r['method'].startswith('neural'))
                print(label,n['iterations'],f"{1e3*float(n['solve_mean_s']):.4f} ms",flush=True)
            old=next(r for r in group['previous'] if r['method'].startswith('neural'))
            oldsd=next(r for r in group['previous'] if r['method']=='scaled Dirichlet')
            new=next(r for r in group[candidate] if r['method'].startswith('neural'))
            sd=next(r for r in group[candidate] if r['method']=='scaled Dirichlet')
            matched=next(r for r in group[candidate] if 'matched caches' in r['method'])
            trace=re.search(r'TRACE_CACHE_CSV,([^,]+),([^,]+),([^\s,]+)',(out/'logs'/f"{case['label'].rsplit('_t',1)[0]}__{candidate}_t6.log").read_text())
            summary.append(dict(case=case['label'],neural_previous_s=old['solve_mean_s'],neural_s=new['solve_mean_s'],vanilla_sd_s=sd['solve_mean_s'],matched_sd_s=matched['solve_mean_s'],
                                improvement=float(old['solve_mean_s'])/float(new['solve_mean_s']),speedup_vs_vanilla_sd=float(sd['solve_mean_s'])/float(new['solve_mean_s']),
                                speedup_vs_frozen_sd=float(oldsd['solve_mean_s'])/float(new['solve_mean_s']),speedup_vs_matched_sd=float(matched['solve_mean_s'])/float(new['solve_mean_s']),
                                iterations=new['iterations'],trace_cache_bytes=trace[2],trace_cache_setup_s=trace[3],neural_setup_s=new['prec_setup_s']))
    write(out/'all_methods.csv',rows);write(out/'benchmark.csv',[r for r in rows if 'matched caches' not in r['method']])
    write(out/'verification.csv',checks);write(out/'operator_checks.csv',operators);write(out/'summary.csv',summary);save()
    subprocess.run(['python3',str(ROOT/'.agents/skills/preconditioner-experiments/scripts/audit_experiment_bundle.py'),str(out),'--strict'],check=True)
    print('PASS; speedup vs frozen SD:',[round(float(r['speedup_vs_frozen_sd']),2) for r in summary],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=('smoke','screen','final','assembly_smoke','assembly_screen','simd_smoke','simd_screen','fast_smoke','fast_screen','kernel_smoke','kernel_screen','transfer_smoke','transfer_screen'),required=True);p.add_argument('--repeats',type=int)
    a=p.parse_args();signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    run(a.stage,a.repeats or (3 if a.stage.endswith('smoke') else 40 if a.stage.endswith('screen') else 100))
