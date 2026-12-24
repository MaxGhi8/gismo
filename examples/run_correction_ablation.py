#!/usr/bin/env python3
"""Ablation of the two spectral corrections of the neural IETI-DP preconditioner.

For each of the sixteen deployed six-thread configurations, rerun the deployed
command (models and parameters from the final deployment logs) in four variants:
  N      local budget c=0, global rank q=0 (also runs SD + global correction)
  N+L    deployed c,  q=0
  N+G    c=0,         deployed q_req
  N+L+G  deployed c and q_req (the deployed preconditioner)
The instrumented binary prints SETUP_BREAKDOWN_CSV with the time of each setup
component. Runs are strictly sequential and each one waits for an idle machine.
"""
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_final_validation_study import environment  # same six-thread pinning as the deployment

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / 'latex_experiments/neural_results/neural_acceleration_20261005/deployment/final'
OUT = ROOT / 'latex_experiments/neural_results/correction_ablation_20261110'
PASS2 = False
CASES = ['yeti_p2r1_t6', 'yeti_p2r2_t6', 'yeti_p2r3_t6', 'yeti_p1r2_t6', 'yeti_p3r2_t6',
         'yeti_p4r2_t6', 'yeti_s1_t6', 'yeti_s2_t6', 'teapot_p2r1_t6', 'teapot_p2r2_t6',
         'teapot_p2r3_t6', 'teapot_p1r2_t6', 'teapot_p3r2_t6', 'teapot_p4r2_t6',
         'teapot_s1_t6', 'teapot_s2_t6']


def busy_cpu_percent():
    """Total CPU% of all other processes, from a 2 s top sample."""
    out = subprocess.run(['top', '-bn2', '-d2', '-w512'], capture_output=True, text=True).stdout
    block = out.split('top - ')[-1].splitlines()
    total, started = 0.0, False
    for line in block:
        if line.strip().startswith('PID'):
            started = True
            continue
        if started and line.strip():
            parts = line.split()
            try:
                cpu = float(parts[8].replace(',', '.'))
            except (IndexError, ValueError):
                continue
            if parts[-1] != 'top':
                total += cpu
    return total


def wait_idle(threshold=60.0, poll=30):
    while True:
        busy = busy_cpu_percent()
        if busy < threshold:
            return
        print(f'  machine busy ({busy:.0f}% CPU), waiting...', flush=True)
        time.sleep(poll)


def deployed_command(case):
    log = (DEPLOY / 'logs' / f'{case}_interface.log').read_text()
    return json.loads(log.splitlines()[0][len('COMMAND '):])


def setarg(cmd, flag, value):
    if flag in cmd:
        cmd[cmd.index(flag) + 1] = str(value)
    else:
        cmd += [flag, str(value)]


def variants(case, cmd):
    c = int(cmd[cmd.index('--SpectralCorrectionRank') + 1])
    q = int(cmd[cmd.index('--GlobalSpectralCorrectionRank') + 1])
    over = int(cmd[cmd.index('--GlobalSpectralCorrectionOversampling') + 1])
    yield 'N', 0, 0, q, over
    yield 'N+L', c, 0, 0, over
    if q > 0:
        yield 'N+G', 0, q, 0, over
        yield 'N+L+G', c, q, 0, over
    else:  # yeti_s2: deployed without global correction; probe it anyway
        yield 'N+L', c, 0, 0, over
        yield 'N+G[q96]', 0, 96, 0, 192
        yield 'N+L+G[q96]', c, 96, 96, 192


def lagrange_dofs(case):
    rows = (DEPLOY / 'interface' / f'{case}.csv').read_text().splitlines()
    head = rows[0].split(',')
    return int(rows[1].split(',')[head.index('lagrange_dofs')])


def second_pass(case, cmd):
    """Pass 2: matched-cache SD + global control, and N+G rank sweep (c=0)."""
    q = int(cmd[cmd.index('--GlobalSpectralCorrectionRank') + 1])
    over = int(cmd[cmd.index('--GlobalSpectralCorrectionOversampling') + 1])
    lam = lagrange_dofs(case)
    qref = q if q > 0 else 96
    yield 'SDC+G', 0, 0, qref, over if q > 0 else 192
    for qq in sorted({min(480, round(0.15 * lam)), min(480, round(0.3 * lam))} - {q}):
        yield f'N+G[q{qq}]', 0, qq, 0, 192


def parse(log):
    rec = {}
    m2 = re.search(r'^MATCHED_GLOBAL_SETUP_CSV,(.*)$', log, re.M)
    if m2:
        rec['matched_cache_setup'], rec['matched_global_setup'] = map(float, m2.group(1).split(','))
    m = re.search(r'^SETUP_BREAKDOWN_CSV,(.*)$', log, re.M)
    if m:
        keys = ('model_load', 'inference', 'local_calibration', 'trace_cache',
                'global_correction', 'classical_correction', 'neural_total')
        rec.update(zip(keys, map(float, m.group(1).split(','))))
    ranks = re.findall(r'Ritz correction rank (\d+)/(\d+)', log)
    rec['ritz'] = ['%s/%s' % r for r in ranks]
    for line in log.splitlines():
        if not line.startswith('NNBENCH_CSV,'):
            continue
        f = next(csv.reader([line]))
        method = f[33]
        key = ('neural' if method.startswith('neural') else
               'sd_matched_global' if 'matched caches + global' in method else
               'sd_matched' if 'matched' in method else
               'sd_global' if method.startswith('scaled Dirichlet + global') else
               'sd' if method == 'scaled Dirichlet' else 'none')
        rec[key] = dict(prec_setup=float(f[35]), solve=float(f[36]),
                        iterations=int(f[39]), cond=float(f[41]), converged=int(f[42]))
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'logs').mkdir(exist_ok=True)
    (OUT / 'interface').mkdir(exist_ok=True)
    global PASS2
    PASS2 = '--pass2' in sys.argv
    only = set(a for a in sys.argv[1:] if not a.startswith('--'))
    results_path = OUT / 'results.jsonl'
    done = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r['case'], r['variant']))
    for case in CASES:
        if only and case not in only:
            continue
        base = deployed_command(case)
        base[0] = str(ROOT / 'build/bin/ieti_nn_example')
        seen = set()
        for name, c, q, sdq, over in (second_pass(case, base) if PASS2 else variants(case, base)):
            if (case, name) in done or (case, name) in seen:
                continue
            seen.add((case, name))
            cmd = list(base)
            setarg(cmd, '--SpectralCorrectionRank', c)
            setarg(cmd, '--GlobalSpectralCorrectionRank', q)
            setarg(cmd, '--GlobalSpectralCorrectionOversampling', over)
            tag = f"{case}__{name.replace('+', '').replace('[', '_').replace(']', '')}"
            setarg(cmd, '--benchmark_csv', OUT / 'interface' / f'{tag}.csv')
            setarg(cmd, '--convergence_csv', OUT / 'interface' / f'{tag}_conv.csv')
            if sdq > 0:
                cmd += ['--ClassicalGlobalCorrection']
                setarg(cmd, '--ClassicalGlobalCorrectionRank', sdq)
                setarg(cmd, '--ClassicalGlobalCorrectionOversampling', over)
            wait_idle()
            print(f'{case} {name}: c={c} q={q}', flush=True)
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=ROOT, env=environment(6), capture_output=True, text=True)
            log = 'COMMAND ' + json.dumps(cmd) + '\n' + proc.stdout + proc.stderr
            (OUT / 'logs' / f'{tag}.log').write_text(log)
            rec = dict(case=case, variant=name, c=c, q_req=q, returncode=proc.returncode,
                       wall=time.time() - t0, busy_after=busy_cpu_percent(), **parse(log))
            with results_path.open('a') as fh:
                fh.write(json.dumps(rec) + '\n')
            n = rec.get('neural', {})
            print(f"   -> it={n.get('iterations')} solve={n.get('solve')} ritz={rec['ritz']} "
                  f"calib={rec.get('local_calibration')} glob={rec.get('global_correction')} "
                  f"rc={proc.returncode}", flush=True)


if __name__ == '__main__':
    main()
