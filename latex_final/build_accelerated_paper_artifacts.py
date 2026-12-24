#!/usr/bin/env python3
"""Render only the selected six-worker neural method and vanilla controls."""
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
from build_focused_paper_artifacts import cell, case_label, table, save, model_path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
STUDY=ROOT/'latex_experiments/neural_results/neural_acceleration_20261005'
RUN=STUDY/'deployment';SOURCES={}
METHODS=['AF-IETI (None)','AF-IETI + SD','Neural IETI','PCG + SGS','GMRES(50) + SGS','Direct LDLT']
DISPLAY=['IETI (None)','IETI + SD','N+G','PCG + SGS','GMRES(50) + SGS','Direct']
COLORS=['#999999','#426ba0','#c77724','#71609a','#4d928b','#263f56']

def record(path):SOURCES[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    record(path)
    with path.open() as stream:return list(csv.DictReader(stream))

def sci(x):
    a,b=f'{x:.2e}'.split('e');return rf'{a}\times10^{{{int(b)}}}'

def main():
    audit_path=STUDY/'audit_deployment/audit.json';record(audit_path)
    audit=json.loads(audit_path.read_text());assert audit['status']=='PASS' and audit['threads']==6
    manifest_path=RUN/'final/manifest.json';record(manifest_path)
    manifest=json.loads(manifest_path.read_text());assert len(manifest['cases'])==16 and manifest['repeats']==100
    cases={c['label']:c for c in manifest['cases']}
    rows=read(RUN/'final/comparison.csv');primary={}
    for row in rows:
        assert row['converged']=='1' and row['threads']=='6'
        primary.setdefault(row['benchmark_label'],{})[row['method']]=row
    assert len(primary)==16 and all(set(v)==set(METHODS) for v in primary.values())
    interface=read(RUN/'final/all_methods.csv');checks=read(RUN/'final/verification.csv');global_rows=read(RUN/'final/global_methods.csv')
    assert len(interface)==len(checks)==len(global_rows)==64
    body=[];architecture={};spd=[];pair=[];gram=[];cache=[];matched=[];fratio=[];itratio=[]
    for label,methods in primary.items():
        neural=next(r for r in interface if r['benchmark_label']==label and r['method'].startswith('neural'))
        diagnostic=next(r for r in interface if r['benchmark_label']==label and 'matched caches' in r['method'])
        matched.append(float(diagnostic['solve_mean_s'])/float(neural['solve_mean_s']))
        log=RUN/'final/logs'/f'{label}_interface.log';record(log);text=log.read_text()
        record(RUN/'final/logs'/f'{label}_global.log')
        qreq=int(neural['global_spectral_correction_rank'])
        ranks=re.findall(r'Global matrix-free block-Krylov Ritz correction rank (\d+)/(\d+)',text)
        assert len(ranks)==(1 if qreq else 0),(label,ranks)
        accepted=int(ranks[0][0]) if ranks else 0
        # The local spectral calibration was removed from the method on 2026-11-10.
        assert int(neural['spectral_correction_rank'])==0,(label,neural['spectral_correction_rank'])
        body.append(case_label(label)+f" & {neural['patches']} & {methods['Neural IETI']['global_dofs']} & {neural['lagrange_dofs']} & {qreq}/{accepted} & "+' & '.join(cell(methods[m]) for m in METHODS))
        cost={k:float(v) for k,v in re.findall(r'OP_COST_CSV,(F_original|F_neural),([^\s,]+)',text)}
        fratio.append(cost['F_original']/cost['F_neural'])
        itratio.append(int(methods['AF-IETI + SD']['iterations'])/int(methods['Neural IETI']['iterations']))
        model=model_path(neural['model']);record(model)
        config=model.parent/'config.json';legacy=model.parent/'chosed_hyperparams.json'
        for external in model.parent.glob(model.name+'.*'):record(external)
        key=str(model.relative_to(ROOT))
        if config.is_file():
            record(config);obj=json.loads(config.read_text());a=obj['iganet_transformer_architecture'];training=obj['training_properties']
            objective='Operator' if training.get('operator_matrix_loss') else 'Action'
        else:
            record(legacy);obj=json.loads(legacy.read_text());a={k:obj[k] for k in ('n_control_points','n_dofs','hidden_dim','n_layers_geo','n_heads')};training=obj;objective='Action'
        architecture.setdefault(key,dict(model=key,cases=[],architecture=a,training=training,objective=objective))['cases'].append(label)
        cert=re.findall(r'SPD_CERT_CSV,([^,\n]+),([^,\n]+),([^\s,]+)',text)
        assert len(cert)==(1 if qreq else 0)
        for _,margin,defect in cert:spd.append(float(margin));pair.append(float(defect))
        gram += [float(v) for _,v in re.findall(r'RITZ_METRIC_CSV,([^,\n]+),([^\s,]+)',text)]
        trace=re.search(r'TRACE_CACHE_CSV,([^,]+),([^,]+),([^\s,]+)',text);assert trace
        cache.append(dict(label=label,bytes=int(trace[2]),setup_s=float(trace[3])))
        assert len(re.findall(r'OP_VERIFY_CSV,',text))==6
    table('table_suite.tex','lrrrrcccccc',r'Case & $K$ & $N_{\rm dof}$ & $\Lambda$ & $q_{\rm req}/q$ & IETI (None) & IETI + SD & N+G & PCG + SGS & GMRES + SGS & Direct',body)
    table('table_reference.tex','lcc',r'Method & Yeti, six workers & Teapot, six workers',[
        DISPLAY[j]+' & '+' & '.join(cell(primary[c][m],True) for c in ('yeti_p2r2_t6','teapot_p2r2_t6')) for j,m in enumerate(METHODS)])
    body=[]
    for item in architecture.values():
        a=item['architecture'];uses=', '.join(('Y' if c.startswith('yeti') else 'T')+' '+c.split('_')[1] for c in item['cases'])
        # Every deployed model is trained with the action loss since 2026-11-09.
        assert item['objective']=='Action',(item['model'],item['objective'])
        body.append(uses+f" & {a['n_control_points']} & {a['n_dofs']} & {a['hidden_dim']} & {a['n_layers_geo']} & {a['n_heads']}")
    table('table_models.tex','lrrrrr',r'Configurations & $N_{\max}$ & $S_{\max}$ & $d_v$ & Layers & Heads',body)
    body=[]
    for label in ('yeti_p2r2_t6','yeti_p2r3_t6','yeti_s2_t6','teapot_p2r2_t6','teapot_p2r3_t6','teapot_s2_t6'):
        neural=next(r for r in interface if r['benchmark_label']==label and r['method'].startswith('neural'))
        sd=next(r for r in interface if r['benchmark_label']==label and r['method']=='scaled Dirichlet')
        direct=next(r for r in global_rows if r['benchmark_label']==label and r['method'].startswith('Direct'))
        sgs=next(r for r in global_rows if r['benchmark_label']==label and r['method'].startswith('CG'))
        saving=float(sd['solve_mean_s'])-float(neural['solve_mean_s'])
        crossover=max(0,float(neural['prec_setup_s'])-float(sd['prec_setup_s']))/saving if saving>0 else math.inf
        c=next(r for r in cache if r['label']==label)
        text=f'{crossover:.0f}' if math.isfinite(crossover) else r'$\infty$'
        body.append(case_label(label)+f" & {float(neural['common_setup_s']):.3f} & {float(sd['prec_setup_s']):.3f} & {float(neural['prec_setup_s']):.3f} & {float(sgs['setup_s']):.3f} & {float(direct['setup_s']):.3f} & {c['bytes']/2**20:.3f} & {text}")
    table('table_setup.tex','lrrrrrrr',r'Case & Shared IETI [s] & SD [s] & N+G [s] & SGS total [s] & Direct total [s] & Trace [MiB] & $n_{\rm BE}$',body)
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
    ratios={m:[float(v[m]['solve_mean_s'])/float(v['Neural IETI']['solve_mean_s']) for v in primary.values()] for m in METHODS if m!='Neural IETI'}
    wins={m:sum(x>1 for x in values) for m,values in ratios.items()}
    metrics=dict(wins=wins,speedup_ranges={m:[min(v),max(v)] for m,v in ratios.items()},
        tenfold_cases_vs_vanilla_sd=sum(x>=10 for x in ratios['AF-IETI + SD']),
        iteration_wins_vs_sd=sum(int(v['Neural IETI']['iterations'])<int(v['AF-IETI + SD']['iterations']) for v in primary.values()),
        matched_sd_speedup_range=[min(matched),max(matched)],matched_sd_mean_time_wins=sum(x>1 for x in matched),
        f_application_ratio_range=[min(fratio),max(fratio)],sd_iteration_ratio_range=[min(itratio),max(itratio)],
        max_global_residual=max(float(r['global_residual']) for v in primary.values() for r in v.values()),
        max_solution_difference=max(float(r['relative_solution_error']) for v in primary.values() for r in v.values()),
        max_continuity_defect=max(float(r['continuity_defect']) for r in checks),
        max_true_dual_residual=max(float(r['true_dual_residual']) for r in checks),
        min_scaled_spd_margin=min(spd),max_pair_defect=max(pair),max_ritz_gram_defect=max(gram),
        trace_cache_mib_range=[min(c['bytes']/2**20 for c in cache),max(c['bytes']/2**20 for c in cache)])
    macros=dict(TimeWins=str(wins['AF-IETI + SD']),IterationWins=str(metrics['iteration_wins_vs_sd']),
        BaselineSpeedupMin=f"{min(ratios['AF-IETI + SD']):.2f}",BaselineSpeedupMax=f"{max(ratios['AF-IETI + SD']):.2f}",
        DirectWins=str(wins['Direct LDLT']),GlobalPCGWins=str(wins['PCG + SGS']),GlobalGMRESWins=str(wins['GMRES(50) + SGS']),
        TenfoldWins=str(metrics['tenfold_cases_vs_vanilla_sd']),
        FApplyRatioMin=f'{min(fratio):.1f}' if min(fratio)<10 else f'{min(fratio):.0f}',
        FApplyRatioMax=f'{max(fratio):.1f}' if max(fratio)<10 else f'{max(fratio):.0f}',
        IterationRatioMin=f'{min(itratio):.2f}',IterationRatioMax=f'{max(itratio):.2f}',
        MaxGlobalResidual=sci(metrics['max_global_residual']),MaxSolutionDifference=sci(metrics['max_solution_difference']),MaxContinuityDefect=sci(metrics['max_continuity_defect']))
    (HERE/'result_macros.tex').write_text('\n'.join(rf'\newcommand{{\{k}}}{{{v}}}' for k,v in macros.items())+'\n')
    record(STUDY/'selection.json')
    for stage in ('smoke','final'):
        for name in ('manifest.json','process_events.json','selected_configuration.json'):record(RUN/stage/name)
    evidence=dict(validation_date='2026-11-10',primary_stage='neural_acceleration_20261005/deployment/final',threads=6,
        physical_cores=6,logical_cpus=12,active_strategy='One neural base (no local calibration) with paired-Ritz global correction, exact local trace caching, SIMD and fused parallel applications.',
        active_methods=DISPLAY,metrics=metrics,selected_checkpoints=architecture,source_sha256=SOURCES,
        checks=['Independent conforming direct solution and original exact F','True global/dual residual and continuity','Six physical workers for all measured methods',
                'Fourteen GMRES algebra fixtures','Vanilla G+Smo classical controls; matched-cache SD recorded as raw diagnostic only (not in the manuscript)','One selected neural strategy; alternative optimization branches excluded from manuscript'])
    (HERE/'evidence_manifest.json').write_text(json.dumps(evidence,indent=2)+'\n');print(json.dumps(metrics,indent=2))

if __name__=='__main__':main()
