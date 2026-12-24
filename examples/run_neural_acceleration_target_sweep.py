#!/usr/bin/env python3
"""Compare positive spectral replacement targets at fixed rank and model."""
import argparse
import copy
import json
import signal
import run_neural_acceleration_study as study

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',default='target_cost');parser.add_argument('--repeats',type=int,default=10)
    args=parser.parse_args()
    selection=json.loads((study.OUT/'selection.json').read_text())
    source=json.loads((study.SOURCE/'manifest.json').read_text())
    specifications=[]
    for case in source['cases']:
        if case['threads']!=6:continue
        for target in ('unity','median','midrange'):
            item=copy.deepcopy(case);item['label']=case['label'].replace('_t6',f'_{target}_t6')
            item['candidate_overrides']={**selection['cases'][case['label']]['overrides'],'--GlobalSpectralTarget':target}
            specifications.append(item)
    signal.signal(signal.SIGINT,study.interrupted);signal.signal(signal.SIGTERM,study.interrupted)
    study.run(args.stage,args.repeats,specifications,candidate_override='fast')
