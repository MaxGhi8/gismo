#!/usr/bin/env python3
"""Independent dense checks of SPD, replacement, and scalar-invariant selection."""
import json
import os
import argparse
import hashlib
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from run_parallel_upgrade_study import ComputeGuard, OUT
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--tag',default='algebra')
    out=OUT/parser.parse_args().tag;out.mkdir(exist_ok=False)
    results=[];rng=np.random.default_rng(918)
    with ComputeGuard(out/'process_events.json'):
        for n in (12,24,48):
            for repetition in range(10):
                a=rng.normal(size=(n,n));p=a@a.T+np.eye(n)
                a=rng.normal(size=(n,n));f=a@a.T+2*np.eye(n)
                ep,u=np.linalg.eigh(p);root=(u*np.sqrt(ep))@u.T
                nu,y=np.linalg.eigh(root@f@root)
                gamma=np.exp(np.median(np.log(nu)))
                chosen=np.argsort(np.abs(np.log(nu/gamma)))[-n//3:]
                z=root@y[:,chosen];delta=gamma/nu[chosen]-1
                corrected=p+(z*delta)@z.T
                assert np.linalg.eigvalsh(corrected).min()>0
                replacement=np.linalg.norm(corrected@f@z-gamma*z)/np.linalg.norm(gamma*z)
                assert replacement<1e-9,replacement
                expected=nu.copy();expected[chosen]=gamma
                vals=np.linalg.eigvals(corrected@f).real
                spectral_error=np.max(np.abs(np.sort(vals)-np.sort(expected)))/np.max(nu)
                assert spectral_error<1e-10,spectral_error
                for scale in (1e-2,1e2):
                    scaled_nu=scale*nu;scaled_gamma=scale*gamma
                    # Identical selection, metric-normalized vectors scale by sqrt(a).
                    chosen2=np.argsort(np.abs(np.log(scaled_nu/scaled_gamma)))[-n//3:]
                    assert np.array_equal(chosen,chosen2)
                    z2=np.sqrt(scale)*z
                    update2=scale*p+(z2*(scaled_gamma/scaled_nu[chosen]-1))@z2.T
                    invariance=np.linalg.norm(update2-scale*corrected)/np.linalg.norm(scale*corrected)
                    assert invariance<1e-12,invariance
                # Positive Ritz values need not be exact eigenvalues for SPD.
                q,_=np.linalg.qr(rng.normal(size=(n,n//3)))
                z=root@q;ritz=np.linalg.eigvalsh(q.T@root@f@root@q)
                approximate=p+(z*(gamma/ritz-1))@z.T
                assert np.linalg.eigvalsh(approximate).min()>0
                results.append(dict(n=n,repetition=repetition,replacement_error=float(replacement),
                                    spectrum_error=float(spectral_error),invariance_error=float(invariance)))
        kernel_checks=[]
        for n in (12,24,48):
            null=np.ones((n,1))/np.sqrt(n)
            q,_=np.linalg.qr(np.column_stack((null,rng.normal(size=(n,n-1)))))
            u=q[:,1:];s=(u*np.linspace(.5,4,n-1))@u.T
            a=rng.normal(size=(n,n));m=a@a.T+np.eye(n)
            sr=u.T@s@u;mr=u.T@m@u
            em,um=np.linalg.eigh(mr);inverse_root=(um/np.sqrt(em))@um.T
            mu,y=np.linalg.eigh(inverse_root@sr@inverse_root)
            v=inverse_root@y
            chosen=np.argsort(np.abs(np.log(mu)))[-4:];vc=v[:,chosen]
            calibrated=mr+(mr@vc*(mu[chosen]-1))@(mr@vc).T
            lifted=u@calibrated@u.T
            kernel_error=np.linalg.norm(lifted@null)/np.linalg.norm(lifted)
            selected=u@vc
            action_error=np.linalg.norm(lifted@selected-s@selected)/np.linalg.norm(s@selected)
            assert kernel_error<1e-12 and action_error<1e-10
            assert np.linalg.eigvalsh(calibrated).min()>0
            assert np.linalg.eigvalsh(lifted).min()>-1e-10
            full=mr+(mr@v*(mu-1))@(mr@v).T
            assert np.linalg.norm(u@full@u.T-s)/np.linalg.norm(s)<1e-10
            kernel_checks.append(dict(n=n,kernel_error=float(kernel_error),selected_action_error=float(action_error)))
    (out/'checks.json').write_text(json.dumps(dict(seed=918,tests=results,
        kernel_checks=kernel_checks,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),numpy_version=np.__version__,
        scope='Independent dense mathematical construction, not timing evidence or convergence guarantee.'),indent=2)+'\n')
    print('PASS:',len(results),'SPD/replacement/scaling fixtures and',len(kernel_checks),'kernel/calibration fixtures')


if __name__=='__main__':main()
