#!/usr/bin/env python3
"""Controlled block/backend/spectral improvements; suspend competing compute jobs.

Every stage is immutable. All candidates retain the exact, unpreconditioned,
and identically enriched classical controls, plus independent direct audits.
"""
import argparse
import csv
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import run_dominance_preconditioner_study as d
from run_final_validation_study import environment, read, write

ROOT=d.REPO
OUT=ROOT/'latex_experiments/neural_results/parallel_upgrade_20261005'
OLD=ROOT/'latex_experiments/neural_results/final_validation_20261005'


def process(pid):
    try:
        root=Path('/proc')/str(pid)
        raw=(root/'stat').read_text(); tail=raw[raw.rfind(')')+2:].split()
        return dict(pid=pid,ppid=int(tail[1]),state=tail[0],start=tail[19],
                    comm=(root/'comm').read_text().strip(),uid=root.stat().st_uid)
    except (OSError,ValueError):return None


class ComputeGuard:
    """Pause user compute jobs, never resume jobs already stopped on entry."""
    def __init__(self,path):self.path=path;self.stopped={};self.events=[]
    def save(self):self.path.write_text(json.dumps(self.events,indent=2)+'\n')
    def refresh(self):
        ancestor=set(); p=os.getpid()
        while p and p not in ancestor:
            ancestor.add(p); info=process(p);p=info['ppid'] if info else 0
        table={int(p.name):process(int(p.name)) for p in Path('/proc').iterdir() if p.name.isdigit()}
        table={p:x for p,x in table.items() if x and x['uid']==os.getuid()}
        selected={p for p,x in table.items() if p not in ancestor and
                  (re.match(r'^(python[0-9.]*|ieti_.*|solver_bench.*|cc1plus|nvcc)$',x['comm']))}
        # Interactive Claude sessions are no longer frozen (2026-11-10); their
        # compute children (python, ieti_*, ...) are still paused above.
        # Stop launchers before their descendants to avoid new competing tasks.
        while True:
            extra={p for p,x in table.items() if x['ppid'] in selected and p not in ancestor}
            if extra<=selected:break
            selected|=extra
        for p in sorted(selected,key=lambda p:table[p]['comm']!='claude'):
            info=process(p)
            if not info or info['state'] in ('T','t','Z','X') or p in self.stopped:continue
            os.kill(p,signal.SIGSTOP)
            self.stopped[p]=info
            self.events.append(dict(action='pause',time=datetime.now().astimezone().isoformat(),**info))
        self.save()
    def __enter__(self):
        self.refresh();print('Paused competing jobs:',len(self.stopped),flush=True);return self
    def __exit__(self,*unused):
        for p,info in self.stopped.items():
            now=process(p)
            if now and now['start']==info['start'] and now['state'] in ('T','t'):
                os.kill(p,signal.SIGCONT)
                self.events.append(dict(action='resume',time=datetime.now().astimezone().isoformat(),**info))
        self.save();print('Competing jobs restored.',flush=True)


def interrupted(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')


def specifications(stage):
    frozen=json.loads((OLD/'final_configuration.json').read_text())
    def specs(indices,variants,threads):
        for index in indices:
            base=d.CASES[index]; item=frozen[base.label]
            for variant,block,backend,extra in variants:
                for workers in threads:
                    yield (replace(base,label=base.label+f'__{variant}_t{workers}',model=item['model']),
                           workers,item['local_rank'],variant,block,backend,extra)
    technical=[('baseline',1,'generic',[]),('generic1',1,'generic',[]),
               ('generic32',32,'generic',[]),('gather1',1,'gather',[]),('gather32',32,'gather',[])]
    if stage=='smoke':return list(specs((1,2,12,15),[technical[-1]],(6,)))
    if stage=='technical':return list(specs((1,2,7,9,12,15),technical,(6,)))
    if stage=='technical_confirm':return list(specs((1,2,7,9,12,15),[technical[0],technical[-1]],(6,12)))
    if stage=='previous_best':
        configuration=json.loads((OUT/'configuration.json').read_text());result=[]
        for index in (1,2,7,9,12,15):
            base=d.CASES[index];item=frozen[base.label];override=configuration['case_overrides'][base.label]
            result.append((replace(base,label=base.label+'__baseline_t6',model=item['model']),6,item['local_rank'],'baseline',1,'generic',[]))
            result.append((replace(base,label=base.label+'__selected_t6',model=override['model']),6,item['local_rank'],
                           'selected',configuration['block'],configuration['backend'],[*configuration['extra'],*override['extra']]))
        return result
    if stage=='checkpoint':
        configuration=json.loads((OUT/'configuration.json').read_text())
        result=[]
        for domain,index in (('yeti',1),('teapot',9)):
            base=d.CASES[index];item=frozen[base.label]
            for k,candidate in enumerate(json.loads((OLD/'historical_audit.json').read_text())['candidates'][domain]):
                result.append((replace(base,label=f'{domain}_recheck{k}_t6',model=candidate['model']),6,
                               item['local_rank'],'selected',configuration['block'],configuration['backend'],configuration['extra']))
        return result
    if stage=='checkpoint_confirm':
        configuration=json.loads((OUT/'configuration.json').read_text());rows=read(OUT/'checkpoint/all_methods.csv');result=[]
        for domain,index in (('yeti',1),('teapot',9)):
            base=d.CASES[index];item=frozen[base.label]
            pool=[r for r in rows if r['benchmark_label'].startswith(domain) and r['method'].startswith('neural')]
            def score(row):
                sd=next(r for r in rows if r['benchmark_label']==row['benchmark_label'] and r['method']=='scaled Dirichlet')
                return float(row['solve_mean_s'])/float(sd['solve_mean_s'])
            models=list(dict.fromkeys([r['model'] for r in sorted(pool,key=score)[:2]]+[item['model']]))
            for k,model in enumerate(models):
                result.append((replace(base,label=f'{domain}_confirm_model{k}_t6',model=model),6,item['local_rank'],
                               'selected',configuration['block'],configuration['backend'],configuration['extra']))
        return result
    if stage=='budget_suite':
        configuration=json.loads((OUT/'configuration.json').read_text());result=[]
        for base in d.CASES:
            item=frozen[base.label];model=configuration.get('case_overrides',{}).get(base.label,{}).get('model',item['model'])
            seen=set();default=min(224,math.ceil(.30*base.lagrange_dofs)+2,base.lagrange_dofs//2)
            for cap in (0,32,64,96,128,160,224):
                rank=min(cap,default)
                if rank in seen:continue
                seen.add(rank)
                result.append((replace(base,label=base.label+f'__cap{rank}_t6',model=model),6,item['local_rank'],
                               'selected',configuration['block'],configuration['backend'],
                               [*configuration['extra'],'--UpgradeRankCap',str(rank)]))
        return result
    if stage in ('final','parallel'):
        config=json.loads((OUT/'configuration.json').read_text())
        variants=[('selected',config['block'],config['backend'],config.get('extra',[]))]
        result=list(specs(range(16) if stage=='final' else (1,2,7,9,10,15),variants,(6,12) if stage=='final' else (1,6,12)))
        overrides=config.get('case_overrides',{})
        result=[(replace(c,model=overrides.get(c.label.split('__')[0],{}).get('model',c.model)),t,l,v,b,k,
                 [*e,*overrides.get(c.label.split('__')[0],{}).get('extra',[])]) for c,t,l,v,b,k,e in result]
        # Paper labels preserve the original portable case names.
        return [(replace(c,label=c.label.replace('__selected','')),t,l,v,b,k,e) for c,t,l,v,b,k,e in result]
    custom=json.loads((OUT/(stage+'_specs.json')).read_text())
    return list(specs(custom['indices'],[(v['name'],v.get('block',32),v.get('backend','gather'),v.get('extra',[])) for v in custom['variants']],tuple(custom.get('threads',[6]))))


def run(stage,repeats,frozen_commands=None):
    out=OUT/stage;out.mkdir(parents=True,exist_ok=False)
    for folder in ('raw','logs','convergence','figures'):(out/folder).mkdir()
    specs=specifications(stage)
    artifacts=[ROOT/'examples/ieti_nn_example.cpp',ROOT/'examples/gsParallelPatchOp.h',
               ROOT/'examples/gsNeuralPrec.h',ROOT/'examples/gsBenchDiscretization.h',Path(__file__),
               ROOT/'examples/run_dominance_preconditioner_study.py',ROOT/'examples/run_final_validation_study.py',
               ROOT/'examples/select_parallel_upgrade_configuration.py',ROOT/'examples/replay_parallel_upgrade.py',
               OUT/'configuration.json',
               ROOT/'filedata/domain2d/yeti_mp2.xml',ROOT/'filedata/ieti_geom/teapot.xml',
               ROOT/'build/examples/CMakeFiles/ieti_nn_example.dir/flags.make',ROOT/'build/lib/libgismo.so.25.7.0',
               OUT/'baseline/build/bin/ieti_nn_example',OUT/'baseline/build/lib/libgismo.so.25.7.0',d.BINARY]
    for model in {Path(c.model) for c,*_ in specs}:
        artifacts.extend([model,model.parent/'config.json',*model.parent.glob(model.name+'.*')])
    snapshots={}
    for name in ('examples/ieti_nn_example.cpp','examples/gsParallelPatchOp.h',
                 'examples/run_parallel_upgrade_study.py','build/bin/ieti_nn_example'):
        target=out/'snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,target);snapshots[name]=str(target.relative_to(ROOT))
    if (OUT/'configuration.json').is_file():
        target=out/'snapshot/configuration.json';shutil.copy2(OUT/'configuration.json',target)
        snapshots['configuration.json']=str(target.relative_to(ROOT))
    manifest=dict(created=datetime.now().astimezone().isoformat(),repeats=repeats,warmup=1,
                  hardware=platform.uname()._asdict(),topology=subprocess.check_output(['lscpu','-J'],text=True),
                  cpu_affinity=sorted(os.sched_getaffinity(0)),models={str(p):d.sha256(p) for p in artifacts if p.is_file()},
                  source_snapshots=snapshots,
                  cases=[],failures=[],timing_definition='Complete warmed PCG, including all corrections; setup and direct audits excluded.',
                  suspension='SIGSTOP/SIGCONT for user compute jobs; identity checked, pre-stopped jobs untouched; process_events.json')
    def save():(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    allrows=[];checks=[];opchecks=[];metrics=[]
    save()
    with ComputeGuard(out/'process_events.json') as guard:
        for case,threads,local,variant,block,backend,extra in specs:
            guard.refresh()
            cmd=d.command_for(case,repeats,100,out,True,local)+['--VerifySolution']
            extra=list(extra)
            if '--UpgradeRankCap' in extra:
                position=extra.index('--UpgradeRankCap');cap=int(extra[position+1]);del extra[position:position+2]
                rank=min(cap,int(cmd[cmd.index('--GlobalSpectralCorrectionRank')+1]))
                cmd[cmd.index('--GlobalSpectralCorrectionRank')+1]=str(rank)
                search=min(case.lagrange_dofs//2,rank+192) if rank else 0
                cmd[cmd.index('--GlobalSpectralCorrectionOversampling')+1]=str(search-rank)
            if '--UpgradeClassicalRankCap' in extra:
                position=extra.index('--UpgradeClassicalRankCap');cap=int(extra[position+1]);del extra[position:position+2]
                rank=min(cap,224,math.ceil(.30*case.lagrange_dofs)+2,case.lagrange_dofs//2)
                search=min(case.lagrange_dofs//2,rank+192) if rank else 0
                cmd+=['--ClassicalGlobalCorrectionRank',str(rank),'--ClassicalGlobalCorrectionOversampling',str(search-rank)]
            env=environment(threads)
            if variant=='baseline':
                cmd[0]=str(OUT/'baseline/build/bin/ieti_nn_example')
                env['LD_LIBRARY_PATH']=str(OUT/'baseline/build/lib')+':'+env['LD_LIBRARY_PATH']
            else:
                if variant=='previous_products':cmd[0]=str(OUT/'products/snapshot/build/bin/ieti_nn_example')
                cmd+=['--SetupBlockSize',str(block),'--PatchAssemblyBackend',backend,'--VerifyOperators',*extra]
            if frozen_commands is not None:cmd=frozen_commands[case.label]
            manifest['cases'].append({**asdict(case),'threads':threads,'local_rank':local,'variant':variant,
                                      'block':block,'backend':backend,'extra':extra,'command':cmd,
                                      'environment':{k:v for k,v in env.items() if k.startswith('OMP_') or k in ('LD_LIBRARY_PATH','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}})
            save();log=out/'logs'/f'{case.label}.log'
            with log.open('w') as stream:
                stream.write('COMMAND '+' '.join(cmd)+'\n');stream.flush()
                child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                try:code=child.wait()
                finally:
                    if child.poll() is None:os.killpg(child.pid,signal.SIGTERM);child.wait()
            if code:
                manifest['failures'].append(dict(label=case.label,exit=code,expected=False));save()
                raise RuntimeError(f'{case.label}: exit {code}, see {log}')
            rows=read(out/'raw'/f'{case.label}.csv')
            for row in rows:
                assert row['converged']=='1' and float(row['final_residual'])<1e-8,row
                assert math.isfinite(float(row['solve_mean_s'])) and float(row['solve_mean_s'])>0,row
            text=log.read_text();parsed=[next(csv.reader([s])) for s in text.splitlines() if s.startswith('VERIFY_CSV,')]
            assert len(parsed)==len(rows),(case.label,parsed)
            for x in parsed:checks.append(dict(label=case.label,method=x[1],global_residual=x[2],relative_solution_error=x[3],continuity_defect=x[4],true_dual_residual=x[5],direct_residual=x[6]))
            for line in text.splitlines():
                if 'OP_VERIFY_CSV,' in line:
                    x=line[line.index('OP_VERIFY_CSV,'):].split(',');opchecks.append(dict(label=case.label,method=x[1],block_error=x[2],symmetry_defect=x[3],reference_error=x[4]))
                if 'RITZ_METRIC_CSV,' in line:
                    x=line[line.index('RITZ_METRIC_CSV,'):].split(',');metrics.append(dict(label=case.label,space=x[1],metric_defect=x[2]))
            allrows.extend({**r,'threads':threads,'local_rank':local,'variant':variant,'block':block,'backend':backend} for r in rows)
            shutil.copyfile(log,out/f'{case.label}.log')
            write(out/f'{case.label}__convergence.csv',[r for r in read(out/'convergence'/f'{case.label}.csv') if not r['method'].startswith('scaled Dirichlet +')])
            n=rows[0];print(case.label,'N',n['iterations'],f"{1000*float(n['solve_mean_s']):.3f} ms",'setup',n['prec_setup_s'],flush=True)
    write(out/'all_methods.csv',allrows)
    write(out/'benchmark.csv',[{k:v for k,v in r.items() if k not in ('threads','local_rank','variant','block','backend')} for r in allrows if not r['method'].startswith('scaled Dirichlet +')])
    write(out/'verification.csv',checks)
    if opchecks:write(out/'operator_checks.csv',opchecks)
    if metrics:write(out/'ritz_metrics.csv',metrics)
    save()
    subprocess.run(['python3',str(ROOT/'.agents/skills/preconditioner-experiments/scripts/audit_experiment_bundle.py'),str(out),'--strict'],check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',required=True);parser.add_argument('--repeats',type=int,default=40)
    args=parser.parse_args();signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    run(args.stage,args.repeats)
