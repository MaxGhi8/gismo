#!/usr/bin/env python3
"""Plot the frozen neural method and exactly the requested five controls."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

METHODS=['AF-IETI (None)','AF-IETI + SD','Neural IETI','PCG + SGS','GMRES(50) + SGS','Direct LDLT']
DISPLAY=['IETI (None)','IETI + SD','N+G','PCG + SGS','GMRES(50) + SGS','Direct']
COLORS=['#999999','#426ba0','#c77724','#71609a','#4d928b','#263f56']


def plot(stage):
    with (stage/'comparison.csv').open() as stream:rows=list(csv.DictReader(stream))
    workers=6 if any(r['threads']=='6' for r in rows) else int(rows[0]['threads'])
    rows=[r for r in rows if int(r['threads'])==workers]
    labels=list(dict.fromkeys(r['benchmark_label'] for r in rows))
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for line,domain in enumerate(('yeti','teapot')):
        cases=[c for c in labels if c.startswith(domain)];x=np.arange(len(cases));width=.13
        for j,method in enumerate(METHODS):
            selected=[next(r for r in rows if r['benchmark_label']==c and r['method']==method) for c in cases]
            axes[line,0].bar(x+(j-2.5)*width,[1e3*float(r['solve_mean_s']) for r in selected],width,label=DISPLAY[j],color=COLORS[j])
            if method!='Direct LDLT':
                axes[line,1].bar(x+(j-2)*width,[int(r['iterations']) for r in selected],width,color=COLORS[j])
        for ax in axes[line]:
            ax.set_xticks(x,[c.split('_')[1] for c in cases],rotation=30);ax.set_title(domain.capitalize());ax.grid(axis='y',alpha=.2)
        axes[line,0].set_yscale('log');axes[line,0].set_ylabel('Complete solve time [ms], setup excluded')
        axes[line,1].set_ylabel('Iterations (different global/interface systems)')
    axes[0,0].legend(ncol=2,fontsize=8)
    folder=stage/'figures';folder.mkdir(exist_ok=True)
    fig.savefig(folder/'comparison.pdf',bbox_inches='tight');fig.savefig(folder/'comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',type=Path);args=parser.parse_args();plot(args.stage)
