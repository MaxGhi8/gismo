#!/usr/bin/env python3
"""One neural deployment; five classical controls; no screening in the paper."""
import csv
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RUN=ROOT/'latex_experiments/neural_results/focused_comparison_20261005'
METHODS=['AF-IETI (None)','AF-IETI + SD','Neural IETI','PCG + SGS','GMRES(50) + SGS','Direct LDLT']
DISPLAY=['IETI (None)','IETI + SD','N+G','PCG + SGS','GMRES(50) + SGS','Direct']
COLORS=['#999999','#426ba0','#c77724','#71609a','#4d928b','#263f56']
SOURCES={}


def record(path):SOURCES[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    record(path)
    with path.open() as stream:return list(csv.DictReader(stream))


def model_path(name):
    for marker in ('hypernos/runs/','filedata/onnx_models/'):
        if marker in name:return ROOT/marker/name.split(marker,1)[1]
    raise ValueError(name)


def table(name,columns,header,rows):
    (HERE/name).write_text('\n'.join([rf'\begin{{tabular}}{{{columns}}}',r'\toprule',header+r' \\',r'\midrule',
                                    *[s+r' \\' for s in rows],r'\bottomrule',r'\end{tabular}','']))


def cell(row,uncertainty=False):
    time=1e3*float(row['solve_mean_s']);std=1e3*float(row['solve_std_s'])
    text=rf'${time:.3f}\pm{std:.3f}$' if uncertainty else f'{time:.3f}'
    return text+' / '+('--' if int(row['iterations'])<0 else row['iterations'])


def case_label(name):
    tokens=name.split('_');domain='Y' if tokens[0]=='yeti' else 'T';token=tokens[1]
    return domain+' '+(rf'$p={token[1]},r={token[3]}$' if token.startswith('p') else rf'$s={token[1]}$')


def save(fig,name):
    fig.savefig(HERE/f'{name}.pdf',bbox_inches='tight');fig.savefig(HERE/f'{name}.png',dpi=200,bbox_inches='tight');plt.close(fig)


def main():
    audit_path=RUN/'output_audit_verified/audit.json';record(audit_path)
    audit_report=json.loads(audit_path.read_text())
    assert audit_report['status']=='PASS' and audit_report['independent_solution_checks']==416
    rows=read(RUN/'final/comparison.csv');full={}
    for row in rows:
        assert row['converged']=='1' and float(row['global_residual'])<1e-6 and float(row['relative_solution_error'])<1e-6,row
        full.setdefault(row['benchmark_label'],{})[row['method']]=row
    assert len(full)==32 and all(set(v)==set(METHODS) for v in full.values())
    primary={k:v for k,v in full.items() if k.endswith('_t6')}
    parallel_rows=read(RUN/'parallel/comparison.csv');parallel={}
    for row in parallel_rows:
        assert row['converged']=='1' and float(row['global_residual'])<1e-6 and float(row['relative_solution_error'])<1e-6,row
        parallel.setdefault(row['benchmark_label'],{})[row['method']]=row
    assert len(parallel)==18 and all(set(v)==set(METHODS) for v in parallel.values())
    main_manifest=json.loads((RUN/'final/manifest.json').read_text());record(RUN/'final/manifest.json')
    cases={c['label']:c for c in main_manifest['cases']}
    interface=read(RUN/'final/all_methods.csv');checks=read(RUN/'final/verification.csv');global_rows=read(RUN/'final/global_methods.csv')
    assert len(checks)==len(interface)==128 and len(global_rows)==128
    for stage in ('final','parallel','smoke'):
        for name in ('manifest.json','process_events.json','selected_configuration.json'):record(RUN/stage/name)
    record(RUN/'selection.json')
    body=[];architecture={};spd=[];pair=[];metric=[]
    for label,methods in primary.items():
        neural=next(r for r in interface if r['benchmark_label']==label and r['method'].startswith('neural'))
        log=RUN/'final/logs'/f'{label}_interface.log';record(log)
        record(RUN/'final/logs'/f'{label}_global.log')
        ranks=re.findall(r'Global matrix-free block-Krylov Ritz correction rank (\d+)/(\d+)',log.read_text())
        assert len(ranks)==2,(label,ranks)
        accepted=int(ranks[-1][0]);requested=neural['global_spectral_correction_rank']
        body.append(case_label(label)+f" & {neural['patches']} & {methods['Neural IETI']['global_dofs']} & {neural['lagrange_dofs']} & {cases[label]['local_rank']}/{requested}/{accepted} & "+' & '.join(cell(methods[m]) for m in METHODS))
        model=model_path(neural['model']);record(model);config=model.parent/'config.json';record(config)
        for external in model.parent.glob(model.name+'.*'):record(external)
        obj=json.loads(config.read_text());key=str(model.relative_to(ROOT))
        architecture.setdefault(key,dict(model=key,cases=[],architecture=obj['iganet_transformer_architecture'],training=obj['training_properties']))['cases'].append(label)
        certs=re.findall(r'SPD_CERT_CSV,([^,\n]+),([^,\n]+),([^\s,]+)',log.read_text())
        assert len(certs)==2,(label,certs)
        cert=certs[-1]
        spd.append(float(cert[1]));pair.append(float(cert[2]))
        metric.append(float(re.findall(r'RITZ_METRIC_CSV,([^,\n]+),([^\s,]+)',log.read_text())[-1][1]))
        assert len(re.findall(r'OP_VERIFY_CSV,',log.read_text()))==4
    table('table_suite.tex','lrrrrcccccc',r'Case & $K$ & $N_{\rm dof}$ & $\Lambda$ & $c/q_{\rm req}/q$ & IETI (None) & IETI + SD & N+G & PCG + SGS & GMRES + SGS & Direct',body)
    table('table_reference.tex','lcccc',r'Method & Yeti, 6 & Yeti, 12 & Teapot, 6 & Teapot, 12',[
        DISPLAY[j]+' & '+' & '.join(cell(full[c][m],True) for c in ('yeti_p2r2_t6','yeti_p2r2_t12','teapot_p2r2_t6','teapot_p2r2_t12')) for j,m in enumerate(METHODS)])
    body=[]
    for item in architecture.values():
        a=item['architecture'];uses=', '.join(('Y' if c.startswith('yeti') else 'T')+' '+c.split('_')[1] for c in item['cases'])
        body.append(uses+f" & {a['n_control_points']} & {a['n_dofs']} & {a['hidden_dim']} & {a['n_layers_geo']} & {a['n_heads']} & "+('Operator' if item['training'].get('operator_matrix_loss') else 'Action'))
    table('table_models.tex','lrrrrrl',r'Configurations & $N_{\max}$ & $S_{\max}$ & $d_v$ & Layers & Heads & Objective',body)
    body=[]
    for label in ('yeti_p2r2_t6','yeti_p2r3_t6','yeti_s2_t6','teapot_p2r2_t6','teapot_p2r3_t6','teapot_s2_t6'):
        neural=next(r for r in interface if r['benchmark_label']==label and r['method'].startswith('neural'))
        sd=next(r for r in interface if r['benchmark_label']==label and r['method']=='scaled Dirichlet')
        global_case=[r for r in global_rows if r['benchmark_label']==label]
        direct=next(r for r in global_case if r['method'].startswith('Direct'));sgs=next(r for r in global_case if r['method'].startswith('CG'))
        saving=float(sd['solve_mean_s'])-float(neural['solve_mean_s'])
        crossover=max(0,float(neural['prec_setup_s'])-float(sd['prec_setup_s']))/saving if saving>0 else math.inf
        text=f'{crossover:.0f}' if math.isfinite(crossover) else r'$\infty$'
        body.append(case_label(label)+f" & {float(neural['common_setup_s']):.3f} & {float(sd['prec_setup_s']):.3f} & {float(neural['prec_setup_s']):.3f} & {float(sgs['setup_s']):.3f} & {float(direct['setup_s']):.3f} & {text}")
    table('table_setup.tex','lrrrrrr',r'Case & Shared IETI [s] & SD [s] & N+G [s] & SGS total [s] & Direct total [s] & $n_{\rm BE}$',body)
    body=[]
    for case in ('yeti_p2r2','yeti_p2r3','yeti_s2','teapot_p2r2','teapot_p2r3','teapot_s2'):
        for threads in (1,6,12):
            body.append(case_label(case)+f' & {threads} & '+' & '.join(cell(parallel[f'{case}_t{threads}'][m]) for m in METHODS))
    table('table_parallel.tex','lrcccccc',r'Case & Workers & IETI (None) & IETI + SD & N+G & PCG + SGS & GMRES + SGS & Direct',body)
    # Copy the plot generated by the completed immutable comparison stage.
    record(RUN/'final/figures/comparison.pdf')
    for extension in ('pdf','png'):shutil.copy2(RUN/f'final/figures/comparison.{extension}',HERE/f'fig_suite.{extension}')
    fig,axes=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
    for ax,domain in zip(axes,('yeti','teapot')):
        history=read(RUN/'final/convergence'/f'{domain}_p2r2_t6.csv')
        for method,color,display in zip(('none','scaled Dirichlet','neural'),COLORS[:3],DISPLAY[:3]):
            h=[r for r in history if r['method']==method or (method=='neural' and r['method'].startswith('neural'))]
            ax.semilogy([int(r['iteration']) for r in h],[float(r['residual']) for r in h],color=color,label=display)
        ax.axhline(1e-8,color='black',ls=':',lw=.8);ax.set_title(domain.capitalize());ax.set_xlabel('Interface PCG iteration');ax.grid(alpha=.2)
    axes[0].set_ylabel('Relative dual residual');axes[0].legend(fontsize=9);save(fig,'fig_convergence')
    fig,axes=plt.subplots(3,2,figsize=(9,8),layout='constrained')
    for ax,case in zip(axes.flat,('yeti_p2r2','yeti_p2r3','yeti_s2','teapot_p2r2','teapot_p2r3','teapot_s2')):
        for j,m in enumerate(METHODS):
            ref=float(parallel[case+'_t1'][m]['solve_mean_s'])
            ax.plot((1,6,12),[ref/float(parallel[f'{case}_t{t}'][m]['solve_mean_s']) for t in (1,6,12)],'o-',color=COLORS[j],label=DISPLAY[j],lw=1,markersize=3)
        ax.set_title(case_label(case));ax.set_xticks((1,6,12));ax.set_xlabel('OpenMP workers');ax.set_ylabel('Speedup over one worker');ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=6.5,ncol=2);save(fig,'fig_parallel')
    ratios={m:[float(v[m]['solve_mean_s'])/float(v['Neural IETI']['solve_mean_s']) for v in primary.values()] for m in METHODS if m!='Neural IETI'}
    wins={m:sum(x>1 for x in values) for m,values in ratios.items()}
    audit=[r for r in checks if r['label'].endswith('_t6') and not r['method'].startswith('scaled Dirichlet +')]
    parallel_speedups=[float(parallel[c+'_t1']['Neural IETI']['solve_mean_s'])/float(parallel[c+'_t6']['Neural IETI']['solve_mean_s'])
                       for c in ('yeti_p2r2','yeti_p2r3','yeti_s2','teapot_p2r2','teapot_p2r3','teapot_s2')]
    metrics=dict(wins=wins,speedup_ranges={m:[min(v),max(v)] for m,v in ratios.items()},
                 neural_one_to_six_worker_speedup_range=[min(parallel_speedups),max(parallel_speedups)],
                 iteration_wins_vs_sd=sum(int(v['Neural IETI']['iterations'])<int(v['AF-IETI + SD']['iterations']) for v in primary.values()),
                 max_global_residual=max(float(r['global_residual']) for v in primary.values() for r in v.values()),
                 max_solution_difference=max(float(r['relative_solution_error']) for v in primary.values() for r in v.values()),
                 max_continuity_defect=max(float(r['continuity_defect']) for r in audit),
                 max_true_dual_residual=max(float(r['true_dual_residual']) for r in audit),
                 min_scaled_spd_margin=min(spd),max_pair_defect=max(pair),max_ritz_gram_defect=max(metric))
    def sci(x):
        a,b=f'{x:.2e}'.split('e');return rf'{a}\times10^{{{int(b)}}}'
    macros=dict(TimeWins=str(wins['AF-IETI + SD']),IterationWins=str(metrics['iteration_wins_vs_sd']),
                BaselineSpeedupMin=f"{min(ratios['AF-IETI + SD']):.2f}",BaselineSpeedupMax=f"{max(ratios['AF-IETI + SD']):.2f}",
                DirectWins=str(wins['Direct LDLT']),GlobalPCGWins=str(wins['PCG + SGS']),GlobalGMRESWins=str(wins['GMRES(50) + SGS']),
                ParallelSpeedupMin=f'{min(parallel_speedups):.2f}',ParallelSpeedupMax=f'{max(parallel_speedups):.2f}',
                MaxGlobalResidual=sci(metrics['max_global_residual']),MaxSolutionDifference=sci(metrics['max_solution_difference']),MaxContinuityDefect=sci(metrics['max_continuity_defect']))
    (HERE/'result_macros.tex').write_text('\n'.join(rf'\newcommand{{\{k}}}{{{v}}}' for k,v in macros.items())+'\n')
    manifest=dict(validation_date='2026-10-05',primary_stage='focused_comparison_20261005/final',threads=6,physical_cores=6,logical_cpus=12,
                  active_strategy='One neural Schur/calibration/paired-Ritz strategy; best compatible frozen checkpoint per grid.',
                  active_methods=DISPLAY,metrics=metrics,selected_checkpoints=architecture,source_sha256=SOURCES,
                  checks=['Independent conforming direct reference','True global/dual residual and continuity','Same PDE, caches, repetitions, warm-up and workers',
                          'Fourteen GMRES algebra fixtures','No screening or alternative proposed variants in the manuscript'])
    (HERE/'evidence_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(metrics,indent=2))


if __name__=='__main__':main()
