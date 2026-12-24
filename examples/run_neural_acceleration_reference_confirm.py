#!/usr/bin/env python3
"""Jointly confirm the two best surface models and local calibration costs."""
import copy
import json
import signal
import run_neural_acceleration_study as study

if __name__=='__main__':
    source=json.loads((study.SOURCE/'manifest.json').read_text());selection=json.loads((study.OUT/'selection.json').read_text())
    case=next(c for c in source['cases'] if c['label']=='teapot_p2r2_t6')
    models=[case['model'],str(study.ROOT/'hypernos/runs/teapot_spectral_active_round2_epoch100/teapot_spectral_active_round2_epoch100.onnx')]
    specifications=[]
    for k,model in enumerate(models):
        for i,(c,f) in enumerate(((8,1),(4,.5),(8,.5),(12,.5),(16,.5))):
            item=copy.deepcopy(case);item['label']=f'teapot_p2r2_m{k}c{i}_t6';item['model']=model
            item['candidate_overrides']={**selection['cases'][case['label']]['overrides'],
                '--model':model,'--SpectralCorrectionRank':c,'--LocalSpectralCorrectionFraction':f}
            specifications.append(item)
    signal.signal(signal.SIGINT,study.interrupted);signal.signal(signal.SIGTERM,study.interrupted)
    study.run('reference_confirm',40,specifications,candidate_override='fast')
