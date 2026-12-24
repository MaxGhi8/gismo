#!/usr/bin/env python3
"""Confirm inexpensive local changes and nearby rank choices independently."""
import copy
import json
import signal
import run_neural_acceleration_study as study

if __name__=='__main__':
    source=json.loads((study.SOURCE/'manifest.json').read_text());selection=json.loads((study.OUT/'selection.json').read_text())
    variants={'yeti_p2r3_t6':[(4,1,16),(12,.5,16),(12,.5,64)],
              'yeti_s2_t6':[(4,1,32),(8,.5,32),(8,.5,0)],
              'teapot_s1_t6':[(4,1,224),(12,.5,224),(12,.5,160)],
              'teapot_s2_t6':[(12,1,64),(16,.5,64),(12,1,96)]}
    specifications=[]
    for case in source['cases']:
        if case['label'] not in variants:continue
        for i,(c,f,q) in enumerate(variants[case['label']]):
            item=copy.deepcopy(case);item['label']=case['label'].replace('_t6',f'_config{i}_t6')
            item['candidate_overrides']={'--SpectralCorrectionRank':c,'--LocalSpectralCorrectionFraction':f,
                '--GlobalSpectralCorrectionRank':q,'--GlobalSpectralCorrectionOversampling':min(case['lagrange_dofs']//2,q+192)-q if q else 0}
            specifications.append(item)
    signal.signal(signal.SIGINT,study.interrupted);signal.signal(signal.SIGTERM,study.interrupted)
    study.run('configuration_confirm',40,specifications,candidate_override='fast')
