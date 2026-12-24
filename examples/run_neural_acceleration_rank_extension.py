#!/usr/bin/env python3
"""Test larger, still reduced correction spaces on small native cases."""
import argparse
import copy
import json
import signal
import run_neural_acceleration_study as study

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',default='rank_extension')
    parser.add_argument('--repeats',type=int,default=10);args=parser.parse_args()
    source=json.loads((study.SOURCE/'manifest.json').read_text());specifications=[]
    selection=json.loads((study.OUT/'selection.json').read_text())
    labels=('yeti_p2r1_t6','teapot_p2r1_t6','teapot_p2r2_t6','teapot_p1r2_t6','teapot_p3r2_t6')
    for case in source['cases']:
        if case['label'] not in labels:continue
        old=int(selection['cases'][case['label']]['overrides']['--GlobalSpectralCorrectionRank']);limit=case['lagrange_dofs']//2
        for q in sorted({old,min(limit,max(old+16,3*limit//4)),limit}):
            item=copy.deepcopy(case);item['label']=case['label'].replace('_t6',f'_q{q}_t6')
            item['candidate_overrides']={'--GlobalSpectralCorrectionRank':q,'--GlobalSpectralCorrectionOversampling':limit-q}
            specifications.append(item)
    signal.signal(signal.SIGINT,study.interrupted);signal.signal(signal.SIGTERM,study.interrupted)
    study.run(args.stage,args.repeats,specifications,candidate_override='fast')
