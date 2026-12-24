#!/usr/bin/env python3
"""Freeze budgets from cost screens and independently confirmed improvements."""
import hashlib
import json
import math
from pathlib import Path
import run_neural_acceleration_study as study

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    source=json.loads((study.SOURCE/'manifest.json').read_text())
    cases={c['label']:c for c in source['cases'] if c['threads']==6};selected={};inputs={}
    path=study.OUT/'rank_cost/summary.csv';inputs[str(path.relative_to(study.ROOT))]=digest(path)
    rows=study.read(path)
    for label,case in cases.items():
        values=[r for r in rows if r['case'].split('_q')[0]+'_t6'==label]
        best=min(values,key=lambda r:float(r['neural_s']));q=int(best['case'].split('_q')[1].split('_')[0])
        selected[label]=dict(model=case['model'],overrides={'--GlobalSpectralCorrectionRank':q,
            '--GlobalSpectralCorrectionOversampling':min(case['lagrange_dofs']//2,q+192)-q if q else 0},
            screen_case=best['case'],selection='Rank-cost screen; checkpoint remains the repeatedly validated compatible model.')
    stage=study.OUT/'configuration_confirm';m=json.loads((stage/'manifest.json').read_text())
    rows=[r for r in study.read(stage/'all_methods.csv') if r['variant']=='fast' and r['method'].startswith('neural')]
    for label in ('yeti_p2r3_t6','yeti_s2_t6','teapot_s1_t6','teapot_s2_t6'):
        prefix=label.replace('_t6','')+'_config';values=[r for r in rows if r['benchmark_label'].startswith(prefix)]
        base=next(r for r in values if '_config0_' in r['benchmark_label']);best=min(values,key=lambda r:float(r['solve_mean_s']))
        saving=float(base['solve_mean_s'])-float(best['solve_mean_s'])
        se=math.hypot(float(base['solve_std_s']),float(best['solve_std_s']))/math.sqrt(m['repeats'])
        if saving>max(2*se,.02*float(base['solve_mean_s'])):
            case=next(c for c in m['cases'] if c['label']==best['benchmark_label'])
            selected[label]['overrides']=case['candidate_overrides']
            selected[label]['selection']='Faster independent 40-solve confirmation, exceeding twice the estimated standard error and 2% of the control mean.'
            selected[label]['confirmation_case']=case['label']
    for stage_name in ('rank_cost','target_cost','rank_extension','local_cost','checkpoint_cost','checkpoint_confirm','reference_confirm','configuration_confirm'):
        for name in ('manifest.json','all_methods.csv'):
            path=study.OUT/stage_name/name;inputs[str(path.relative_to(study.ROOT))]=digest(path)
    result=dict(strategy='One fixed SPD geometry-conditioned neural base with local spectral calibration and paired block-Krylov correction; exact local trace responses, SIMD and fused applications on six physical workers.',
        threads=6,created='2026-10-05',cases=selected,input_sha256=inputs,
        checkpoint_policy='Historical compatible reference checkpoints were screened and independently rechecked. The apparent first-screen surface-model improvement did not repeat; retain the validated checkpoint when differences are comparable to process variation.',
        target='unity',selection_scope='Development geometries; independent timing confirmation does not establish unseen-family generalization.')
    (study.OUT/'selection.json').write_text(json.dumps(result,indent=2)+'\n')
    for label,item in selected.items():print(label,item['overrides'])

if __name__=='__main__':main()
