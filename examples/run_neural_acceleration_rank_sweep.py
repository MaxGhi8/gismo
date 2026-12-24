#!/usr/bin/env python3
"""Retune only the retained correction rank after exact trace acceleration."""
import argparse
import copy
import json
import math
import signal
import run_neural_acceleration_study as study


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',default='rank_cost');parser.add_argument('--repeats',type=int,default=10)
    parser.add_argument('--case',action='append',dest='labels');parser.add_argument('--all',action='store_true');args=parser.parse_args()
    source=json.loads((study.SOURCE/'manifest.json').read_text())
    cases=[c for c in source['cases'] if c['threads']==6]
    selected=args.labels or [c['label'] for c in cases] if args.all else args.labels or [cases[i]['label'] for i in (1,2,7,9,10,15)]
    specifications=[]
    for case in cases:
        if case['label'] not in selected:continue
        n=case['lagrange_dofs'];limit=min(224,n//2,math.ceil(.30*n)+2)
        ranks=sorted({min(q,limit) for q in (0,16,32,64,96,128,160,224)})
        for rank in ranks:
            item=copy.deepcopy(case);item['label']=case['label'].replace('_t6',f'_q{rank}_t6')
            search=min(n//2,rank+192) if rank else 0
            item['candidate_overrides']={'--GlobalSpectralCorrectionRank':rank,'--GlobalSpectralCorrectionOversampling':search-rank}
            specifications.append(item)
    assert specifications,'No selected cases'
    signal.signal(signal.SIGTERM,study.interrupted);signal.signal(signal.SIGINT,study.interrupted)
    study.run(args.stage,args.repeats,specifications,candidate_override='fast')


if __name__=='__main__':main()
