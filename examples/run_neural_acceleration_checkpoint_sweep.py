#!/usr/bin/env python3
"""Recheck compatible reference-grid checkpoints at fixed accelerated ranks."""
import argparse
import copy
import json
import signal
import run_neural_acceleration_study as study

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',default='checkpoint_cost');parser.add_argument('--repeats',type=int,default=10)
    parser.add_argument('--confirm',action='store_true');args=parser.parse_args()
    selection=json.loads((study.OUT/'selection.json').read_text())
    source=json.loads((study.SOURCE/'manifest.json').read_text())
    historical=json.loads((study.ROOT/'latex_experiments/neural_results/final_validation_20261005/historical_audit.json').read_text())
    specifications=[]
    for domain in ('yeti','teapot'):
        ref=next(c for c in source['cases'] if c['label']==f'{domain}_p2r2_t6')
        models=[c['model'] for c in historical['candidates'][domain]]
        if args.confirm:
            rows=study.read(study.OUT/'checkpoint_cost/all_methods.csv')
            candidates=sorted([r for r in rows if r['benchmark_label'].startswith(domain) and r['variant']=='fast' and r['method'].startswith('neural')],key=lambda r:float(r['solve_mean_s']))
            models=list(dict.fromkeys([r['model'] for r in candidates[:2]]+[ref['model']]))
        for i,model in enumerate(models):
            item=copy.deepcopy(ref);item['label']=f'{domain}_p2r2_model{i}_t6';item['model']=model
            item['candidate_overrides']={**selection['cases'][ref['label']]['overrides'],'--model':model}
            # The frozen previous checkpoint remains the paired neural control.
            specifications.append(item)
    signal.signal(signal.SIGINT,study.interrupted);signal.signal(signal.SIGTERM,study.interrupted)
    study.run(args.stage,args.repeats,specifications,candidate_override='fast')
