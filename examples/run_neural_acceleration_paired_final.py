#!/usr/bin/env python3
"""Independently repeat the frozen acceleration against the previous neural."""
import signal
import copy
import json
import run_neural_acceleration_study as study

if __name__=='__main__':
    signal.signal(signal.SIGINT,study.interrupted);signal.signal(signal.SIGTERM,study.interrupted)
    source=json.loads((study.SOURCE/'manifest.json').read_text())
    selected=json.loads((study.OUT/'selection.json').read_text())
    cases=[]
    for original in source['cases']:
        if original['threads']!=6:continue
        case=copy.deepcopy(original);item=selected['cases'][case['label']]
        case['candidate_overrides']={**item['overrides'],'--model':item['model']}
        case['model']=item['model'];cases.append(case)
    study.run('final',100,cases,candidate_override='fast')
