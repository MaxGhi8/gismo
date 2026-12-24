#!/usr/bin/env python3
"""Retune local calibration while retaining at least half the learned modes."""
import argparse
import copy
import json
import signal
import run_neural_acceleration_study as study

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',default='local_cost')
    parser.add_argument('--repeats',type=int,default=10);args=parser.parse_args()
    source=json.loads((study.SOURCE/'manifest.json').read_text());selection=json.loads((study.OUT/'selection.json').read_text())
    labels=('yeti_p2r2_t6','yeti_p2r3_t6','yeti_s2_t6','teapot_p2r3_t6','teapot_s1_t6','teapot_s2_t6')
    specifications=[]
    for case in source['cases']:
        if case['label'] not in labels:continue
        for c in (0,4,8,12,16,24):
            item=copy.deepcopy(case);item['label']=case['label'].replace('_t6',f'_c{c}_t6')
            item['candidate_overrides']={**selection['cases'][case['label']]['overrides'],
                '--SpectralCorrectionRank':c,'--LocalSpectralCorrectionFraction':.5}
            specifications.append(item)
    signal.signal(signal.SIGINT,study.interrupted);signal.signal(signal.SIGTERM,study.interrupted)
    study.run(args.stage,args.repeats,specifications,candidate_override='fast')
