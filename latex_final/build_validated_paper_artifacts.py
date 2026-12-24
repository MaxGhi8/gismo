#!/usr/bin/env python3
"""Derive publication artifacts exclusively from independently revalidated runs."""
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
HISTORY=ROOT/'latex_experiments/neural_results/final_validation_20261005'
RUN=ROOT/'latex_experiments/neural_results/parallel_upgrade_20261005'
SOURCES={}
METHODS=('none','scaled Dirichlet','neural','enriched')
DISPLAY={'none':'None','scaled Dirichlet':'SD','neural':'N+G','enriched':'SD+G'}
COLORS=['#9b9b9b','#426ba0','#c77724','#4c8b64']


def record(path):
    SOURCES[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()


def local_model(name):
    """Rebase archived CSV paths to this source snapshot without editing evidence."""
    path=Path(name)
    if not path.is_absolute():return ROOT/path
    for marker in ('hypernos/runs/','filedata/onnx_models/'):
        if marker in name:return ROOT/marker/name.split(marker,1)[1]
    raise ValueError(f'Cannot rebase model path: {name}')


def read(path):
    record(path)
    with path.open() as stream:return list(csv.DictReader(stream))


def group(method):
    return 'neural' if method.startswith('neural') else 'enriched' if method.startswith('scaled Dirichlet +') else method


def load(stage):
    rows=read(RUN/stage/'all_methods.csv');result=defaultdict(dict)
    record(RUN/stage/'manifest.json')
    for r in rows:
        assert r['converged']=='1' and float(r['final_residual'])<1e-8,r
        for column in ('solve_mean_s','solve_std_s','apply_mean_s','prec_setup_s','common_setup_s'):
            assert math.isfinite(float(r[column])) and float(r[column])>=0,r
        result[r['benchmark_label']][group(r['method'])]=r
    checks=read(RUN/stage/'verification.csv')
    assert len(checks)==len(rows)
    for r in checks:
        assert float(r['global_residual'])<1e-6 and float(r['relative_solution_error'])<1e-6
        assert float(r['continuity_defect'])<1e-6 and float(r['true_dual_residual'])<1e-7
    return result,checks


def table(name,columns,header,body):
    (HERE/name).write_text('\n'.join([rf'\begin{{tabular}}{{{columns}}}',r'\toprule',header+r' \\',r'\midrule',
        *[r'\midrule' if s==r'\midrule' else s+r' \\' for s in body],r'\bottomrule',r'\end{tabular}','']))


def cell(r,uncertainty=False):
    time=1000*float(r['solve_mean_s'])
    text=rf'${time:.3f}\pm{1000*float(r["solve_std_s"]):.3f}$' if uncertainty else f'{time:.3f}'
    return f'{text} / '+('--' if int(r['iterations'])<0 else r['iterations'])


def label(case):
    domain='Yeti' if case.startswith('yeti') else 'Teapot';token=case.split('_')[1]
    return domain+' '+(rf'$p={token[1]},r={token[3]}$' if token.startswith('p') else rf'$s={token[1]}$')


def accepted(stage,case):
    path=RUN/stage/'logs'/f'{case}.log';record(path)
    ranks=re.findall(r'Global matrix-free block-Krylov Ritz correction rank (\d+)/(\d+)',path.read_text())
    rows=read(RUN/stage/'raw'/f'{case}.csv')
    requestedN=int(next(r for r in rows if group(r['method'])=='neural')['global_spectral_correction_rank'])
    requestedD=int(re.search(r'global-r(\d+)',next(r for r in rows if group(r['method'])=='enriched')['method']).group(1))
    assert len(ranks)==int(requestedN>0)+int(requestedD>0),(case,ranks)
    # Construction order is classical first, neural second.
    cursor=iter(ranks)
    classical=int(next(cursor)[0]) if requestedD else 0
    neural=int(next(cursor)[0]) if requestedN else 0
    return neural,classical


def save(fig,name):
    fig.savefig(HERE/f'{name}.pdf',bbox_inches='tight');fig.savefig(HERE/f'{name}.png',dpi=200,bbox_inches='tight');plt.close(fig)


def main():
    full,allchecks=load('final')
    primary={k:v for k,v in full.items() if k.endswith('_t6')}
    twelve={k:v for k,v in full.items() if k.endswith('_t12')}
    checks=[r for r in allchecks if r['label'].endswith('_t6')]
    parallel,_=load('parallel')
    body=[];normalized=[];strongest=[];architectures={}
    for case,v in primary.items():
        r=v['neural'];qn,qc=accepted('final',case)
        requestedN=r['global_spectral_correction_rank']
        requestedD=re.search(r'global-r(\d+)',v['enriched']['method']).group(1)
        body.append(f"{'Yeti' if case.startswith('yeti') else 'Teapot'} & {r['degree']} & {r['refinements']} & {r['patches']} & {r['lagrange_dofs']} & {r['local_rank']} & {requestedN}/{requestedD} & {qn}/{qc} & "+' & '.join(cell(v[m]) for m in METHODS))
        normalized.append(float(v['scaled Dirichlet']['solve_mean_s'])/float(r['solve_mean_s']))
        strongest.append(float(v['enriched']['solve_mean_s'])/float(r['solve_mean_s']))
        model=local_model(r['model']);record(model)
        for external in model.parent.glob(model.name+'.*'):record(external)
        config=model.parent/'config.json';record(config);obj=json.loads(config.read_text())
        architectures[model.parent.name]={'cases':[c for c,w in primary.items() if w['neural']['model']==r['model']],
            'model':str(model.relative_to(ROOT)), 'architecture':obj['iganet_transformer_architecture'],'training':obj['training_properties']}
    table('table_suite.tex','lrrrrrrrcccc',r'Domain & $p$ & $r$ & $K$ & $\Lambda$ & $c$ & $q_{\rm req,N}/q_{\rm req,D}$ & $q_N/q_D$ & None & SD & N+G & SD+G',body)
    table('table_reference.tex','lcccc',r'Method & Yeti, 6 & Yeti, 12 & Teapot, 6 & Teapot, 12',[
        DISPLAY[m]+' & '+' & '.join(cell(data[case][m],True) for data,case in
        [(primary,'yeti_p2r2_t6'),(twelve,'yeti_p2r2_t12'),(primary,'teapot_p2r2_t6'),(twelve,'teapot_p2r2_t12')]) for m in METHODS])
    body=[]
    for item in architectures.values():
        a=item['architecture'];t=item['training']
        uses=', '.join(sorted({('Y' if c.startswith('yeti') else 'T')+' '+c.split('_')[1] for c in item['cases']}))
        body.append(uses+f" & {a['n_control_points']} & {a['n_dofs']} & {a['hidden_dim']} & {a['n_layers_geo']} & {a['n_heads']} & "+('Operator' if t.get('operator_matrix_loss') else 'Action'))
    table('table_models.tex','lrrrrrl',r'Configurations & $N_{\max}$ & $S_{\max}$ & $d_v$ & Layers & Heads & Objective',body)
    body=[]
    for case in ('yeti_p2r2_t6','yeti_p2r3_t6','yeti_s2_t6','teapot_p2r2_t6','teapot_p2r3_t6','teapot_s2_t6'):
        v=primary[case];n=v['neural'];sd=v['scaled Dirichlet'];saving=float(sd['solve_mean_s'])-float(n['solve_mean_s'])
        crossover=max(0.,float(n['prec_setup_s'])-float(sd['prec_setup_s']))/saving if saving>0 else math.inf
        crossover_text=f'{crossover:.0f}' if math.isfinite(crossover) else r'$\infty$'
        body.append(label(case)+f" & {float(n['common_setup_s']):.3f}"+' & '+' & '.join(f"{float(v[m]['prec_setup_s']):.3f}" for m in ('scaled Dirichlet','neural','enriched'))+f' & {crossover_text}')
    table('table_setup.tex','lrrrrr',r'Configuration & Shared [s] & SD [s] & N+G [s] & SD+G [s] & $n_{\rm BE}$',body)
    classical_methods=['Direct (Cholesky)','CG + Jacobi','CG + symm. Gauss-Seidel','CG + no prec','CG + multigrid','GMRES + ILU','Multigrid (standalone)']
    classical_checks=[]
    for domain in ('yeti','teapot'):
        blocks={r:read(HISTORY/'classical'/f'{domain}_r{r}_t6.csv') for r in (2,3,4)}
        for r,rows in blocks.items():
            classical_checks.extend(rows)
            for row in rows:assert math.isfinite(float(row['solve_mean_s'])) and float(row['solve_mean_s'])>0
            log=HISTORY/'classical'/f'{domain}_r{r}_t6.log';record(log)
            assert 'Assembly audit:' in log.read_text() and 'Solution audit:' in log.read_text()
        body=[]
        for method in classical_methods:
            entries=[]
            for r in (2,3,4):
                row=next(x for x in blocks[r] if x['method']==method)
                entries.append(cell(row)+('' if row['converged']=='1' else r'$^\dagger$'))
            body.append(method.replace('symm. Gauss-Seidel','SSOR')+' & '+' & '.join(entries))
        table(f'table_classical_{domain}.tex','lccc',r'Method & $r=2$ & $r=3$ & $r=4$',body)
    fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    for row,domain in enumerate(('yeti','teapot')):
        cases=[c for c in primary if c.startswith(domain)];x=np.arange(len(cases));width=.19
        for j,m in enumerate(METHODS):
            axes[row,0].bar(x+(j-1.5)*width,[1000*float(primary[c][m]['solve_mean_s']) for c in cases],width,label=DISPLAY[m],color=COLORS[j])
            axes[row,1].bar(x+(j-1.5)*width,[int(primary[c][m]['iterations']) for c in cases],width,label=DISPLAY[m],color=COLORS[j])
        for ax in axes[row]:ax.set_xticks(x,[c.split('_')[1] for c in cases],rotation=30);ax.set_title(domain.capitalize());ax.grid(axis='y',alpha=.2)
        axes[row,0].set_yscale('log');axes[row,0].set_ylabel('Solve time [ms]');axes[row,1].set_ylabel('PCG iterations')
    axes[0,0].legend(ncol=4,fontsize=8);save(fig,'fig_suite')
    fig,axes=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
    for ax,domain in zip(axes,('yeti','teapot')):
        rows=read(RUN/'final'/'convergence'/f'{domain}_p2r2_t6.csv')
        for m,color in zip(METHODS,COLORS):
            h=[r for r in rows if group(r['method'])==m]
            ax.semilogy([int(r['iteration']) for r in h],[float(r['residual']) for r in h],label=DISPLAY[m],color=color)
        ax.axhline(1e-8,color='black',ls=':',lw=.8);ax.set_title(domain.capitalize());ax.set_xlabel('PCG iteration');ax.grid(alpha=.2)
    axes[0].set_ylabel('Relative dual residual');axes[0].legend(fontsize=9);save(fig,'fig_convergence')
    fig,axes=plt.subplots(3,2,figsize=(9,8),layout='constrained');body=[]
    configurations=['yeti_p2r2','yeti_p2r3','yeti_s2','teapot_p2r2','teapot_p2r3','teapot_s2']
    for ax,case in zip(axes.flat,configurations):
        for m,color in zip(('neural','scaled Dirichlet','enriched'),(COLORS[2],COLORS[1],COLORS[3])):
            reference=float(parallel[case+'_t1'][m]['solve_mean_s'])
            ax.plot([1,6,12],[reference/float(parallel[f'{case}_t{t}'][m]['solve_mean_s']) for t in (1,6,12)],'o-',color=color,label=DISPLAY[m])
        ax.set_title(label(case).replace('$','').replace('\\',''));ax.set_xticks([1,6,12]);ax.set_xlabel('OpenMP workers');ax.set_ylabel('Speedup over one worker');ax.grid(alpha=.25)
        for t in (1,6,12):body.append(label(case)+f' & {t} & '+' & '.join(cell(parallel[f'{case}_t{t}'][m]) for m in ('scaled Dirichlet','neural','enriched')))
    axes[0,0].legend(fontsize=8);save(fig,'fig_parallel')
    table('table_parallel.tex','lrccc',r'Configuration & Workers & SD & N+G & SD+G',body)
    budget=read(RUN/'budget_suite/all_methods.csv')
    fig,axes=plt.subplots(3,2,figsize=(9,8),layout='constrained')
    for ax,case in zip(axes.flat,configurations):
        for m,color in (('neural',COLORS[2]),('enriched',COLORS[3])):
            pool=sorted([r for r in budget if r['benchmark_label'].startswith(case+'__') and group(r['method'])==m],
                        key=lambda r:int(r['global_spectral_correction_rank']))
            ax.errorbar([int(r['global_spectral_correction_rank']) for r in pool],
                        [1000*float(r['solve_mean_s']) for r in pool],
                        yerr=[1000*float(r['solve_std_s']) for r in pool],fmt='o-',capsize=2,color=color,label=DISPLAY[m])
            selected=primary[case+'_t6'][m]
            q=int(selected['global_spectral_correction_rank']) if m=='neural' else int(re.search(r'global-r(\d+)',selected['method']).group(1))
            ax.axvline(q,color=color,ls=':',lw=.8)
        ax.set_title(label(case).replace('$','').replace('\\',''))
        ax.set_xlabel('Requested rank');ax.set_ylabel('Solve time [ms]');ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=8);save(fig,'fig_rank')
    metrics={'baseline_speedup_min':min(normalized),'baseline_speedup_max':max(normalized),
        'enriched_speedup_min':min(strongest),'enriched_speedup_max':max(strongest),
        'baseline_time_wins':sum(x>1 for x in normalized),'enriched_time_wins':sum(x>1 for x in strongest),
        'iteration_wins_vs_sd':sum(int(v['neural']['iterations'])<int(v['scaled Dirichlet']['iterations']) for v in primary.values()),
        'max_global_residual':max(float(r['global_residual']) for r in checks),
        'max_solution_difference':max(float(r['relative_solution_error']) for r in checks),
        'max_continuity_defect':max(float(r['continuity_defect']) for r in checks),
        'max_true_dual_residual':max(float(r['true_dual_residual']) for r in checks),
        'classical_failed_rows':[r for r in classical_checks if r['converged']!='1']}
    record(HISTORY/'historical_audit.json');record(HISTORY/'selected_configuration.json');record(HISTORY/'final_configuration.json');record(RUN/'configuration.json')
    for stage in ('screen','screen_extra','coverage_completion','confirm','suite','local_budget','surface_budget'):record(HISTORY/stage/'manifest.json');record(HISTORY/stage/'all_methods.csv');record(HISTORY/stage/'verification.csv')
    historical=json.loads((HISTORY/'historical_audit.json').read_text())
    for domain,candidates in historical['candidates'].items():
        tested={item['model'] for path in HISTORY.glob('*/manifest.json')
                for item in json.loads(path.read_text()).get('cases',[])
                if item.get('domain')==domain and item['degree']==2 and
                item['refinements']==2 and item['split']==0}
        assert {item['model'] for item in candidates}<=tested,domain
    for stage in ('technical','math','products','adaptive','products_memory','rank','kernel','confirm','checkpoint','checkpoint_confirm','budget_suite','previous_best'):
        for name in ('manifest.json','all_methods.csv','verification.csv','process_events.json'):
            record(RUN/stage/name)
    for name in ('configuration.json','budget_selection.json','checkpoint_selection.json',
                 'output_audit_final/audit.json','output_audit_final/operator_audit_recovery.csv'):
        record(RUN/name)
    margins=[];pairs=[];gram_defects=[]
    for case in primary:
        for line in (RUN/'final'/'logs'/f'{case}.log').read_text().splitlines():
            if line.startswith('SPD_CERT_CSV,'):
                x=line.split(',');margins.append(float(x[2]));pairs.append(float(x[3]))
            if 'RITZ_METRIC_CSV,' in line:
                x=line[line.index('RITZ_METRIC_CSV,'):].split(',');gram_defects.append(float(x[2]))
    assert margins and min(margins)>0 and max(pairs)<1e-8 and max(gram_defects)<1e-8
    metrics.update(min_scaled_spd_margin=min(margins),max_pair_defect=max(pairs),max_ritz_gram_defect=max(gram_defects))
    manifest={'validation_date':'2026-10-05','primary_stage':'parallel_upgrade_20261005/final','threads':6,'physical_cores':6,'logical_cpus':12,
        'metrics':metrics,'selected_checkpoints':architectures,'source_sha256':SOURCES,
        'checks':['Independent global direct solution for every retained interface row','True dual residual and patch continuity outside timed solves',
        'Matched cache, tolerance, warmup, and repetitions','Classical global/patch matrices and loads agree','Historical teapot timing evidence replaced']}
    def sci(value):
        mantissa,exponent=f'{value:.2e}'.split('e');return rf'{mantissa}\times10^{{{int(exponent)}}}'
    macros={'TimeWins':str(metrics['baseline_time_wins']),'IterationWins':str(metrics['iteration_wins_vs_sd']),
            'BaselineSpeedupMin':f"{metrics['baseline_speedup_min']:.2f}",'BaselineSpeedupMax':f"{metrics['baseline_speedup_max']:.2f}",
            'MaxGlobalResidual':sci(metrics['max_global_residual']),'MaxSolutionDifference':sci(metrics['max_solution_difference']),
            'MaxContinuityDefect':sci(metrics['max_continuity_defect'])}
    (HERE/'result_macros.tex').write_text('\n'.join(rf'\newcommand{{\{k}}}{{{v}}}' for k,v in macros.items())+'\n')
    (HERE/'evidence_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(metrics,indent=2))


if __name__=='__main__':main()
