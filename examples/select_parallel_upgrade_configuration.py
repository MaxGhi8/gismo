#!/usr/bin/env python3
"""Freeze checkpoints and separate neural/classical rank budgets before final runs."""
import json
from pathlib import Path
from run_parallel_upgrade_study import OUT, OLD, read
from run_dominance_preconditioner_study import CASES


def main():
    if (OUT/'final').exists():raise RuntimeError('The final stage already exists; do not retune its frozen configuration.')
    old=json.loads((OLD/'final_configuration.json').read_text())
    models=read(OUT/'checkpoint_confirm/all_methods.csv')
    chosen_models={}
    for domain in ('yeti','teapot'):
        pool=[r for r in models if r['benchmark_label'].startswith(domain) and r['method'].startswith('neural')]
        minimum=min(float(r['solve_mean_s']) for r in pool)
        eligible=[r for r in pool if float(r['solve_mean_s'])<=1.03*minimum]
        chosen=next((r for r in eligible if r['model']==old[domain+'_p2r2']['model']),min(eligible,key=lambda r:float(r['solve_mean_s'])))
        chosen_models[domain+'_p2r2']=chosen['model']
    rows=read(OUT/'budget_suite/all_methods.csv');selection={};overrides={}
    for base in CASES:
        case=base.label;item=old[case]
        model=chosen_models.get(case,item['model'])
        selected={}
        for method in ('neural','classical'):
            pool=[r for r in rows if r['benchmark_label'].startswith(case+'__') and
                  (r['method'].startswith('neural') if method=='neural' else r['method'].startswith('scaled Dirichlet +'))]
            assert pool and {r['model'] for r in pool}=={model},case
            minimum=min(float(r['solve_mean_s']) for r in pool)
            eligible=[r for r in pool if float(r['solve_mean_s'])<=1.03*minimum]
            selected[method]=min(eligible,key=lambda r:int(r['global_spectral_correction_rank']))
        nq=int(selected['neural']['global_spectral_correction_rank']);dq=int(selected['classical']['global_spectral_correction_rank'])
        overrides[case]=dict(model=model,extra=['--UpgradeRankCap',str(nq),'--UpgradeClassicalRankCap',str(dq)])
        selection[case]=selected
        print(case,'qN/qD',nq,dq,'N ms',round(1000*float(selected['neural']['solve_mean_s']),3))
    config=dict(block=32,backend='gather',extra=['--ParallelGlobalProducts'],case_overrides=overrides,
        candidate_rank_caps=[0,32,64,96,128,160,224],near_equal_factor=1.03,
        selection='Choose the smallest rank within 3% of the minimum development-screen mean, separately for neural and enriched classical controls. Retain an existing checkpoint within 3% of the independent confirmation minimum.',
        mathematics='Unit spectral target, residual-accepted paired Ritz update, refreshed Gram normalization and positive Gershgorin certificate; preconditioner fixed throughout PCG.',
        rejected=['Non-unit spectral targets','Uniform spectral exclusion bands','Local kernel projection: no consistent improvement on independent confirmation'])
    (OUT/'configuration.json').write_text(json.dumps(config,indent=2)+'\n')
    (OUT/'budget_selection.json').write_text(json.dumps(selection,indent=2)+'\n')


if __name__=='__main__':main()
