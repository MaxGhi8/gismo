#!/usr/bin/env python3
"""Plot measured solve cost, iterations and residuals; setup is excluded."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def read(path):
    with path.open() as stream:return list(csv.DictReader(stream))

def save(fig,out,name):
    for extension in ('pdf','png'):
        fig.savefig(out/f'{name}.{extension}',bbox_inches='tight',dpi=180)
    plt.close(fig)

def main(stage):
    out=stage/'figures';out.mkdir(exist_ok=True)
    rows=read(stage/'summary.csv');labels=[r['case'].replace('_t6','') for r in rows]
    if all('_q' in s for s in labels):
        groups={}
        for row in rows:
            label,rank=row['case'].rsplit('_q',1)
            groups.setdefault(label,[]).append((int(rank.split('_')[0]),row))
        fig,axes=plt.subplots(len(groups),2,figsize=(10,2.7*len(groups)),squeeze=False,layout='constrained')
        for (label,group),pair in zip(groups.items(),axes):
            group.sort();q=[v[0] for v in group];data=[v[1] for v in group]
            pair[0].plot(q,[1e3*float(r['neural_s']) for r in data],'o-',label='Neural')
            pair[0].plot(q,[1e3*float(r['matched_sd_s']) for r in data],'--',label='SD, matched caches')
            pair[1].plot(q,[int(r['iterations']) for r in data],'o-',color='#c77724')
            for ax in pair:ax.set_title(label);ax.set_xlabel('Requested correction rank');ax.grid(alpha=.2)
            pair[0].set_ylabel('Warmed solve [ms], setup excluded');pair[1].set_ylabel('PCG iterations')
        axes[0,0].legend();save(fig,out,'rank_cost')
    else:
        keys=('neural_previous_s','neural_s','vanilla_sd_s','matched_sd_s')
        names=('Previous neural','Accelerated neural','Vanilla SD','SD, matched caches')
        colors=('#777777','#c77724','#426ba0','#70a0b0')
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained');x=np.arange(len(rows));width=.19
        for j,(key,name,color) in enumerate(zip(keys,names,colors)):
            axes[0].bar(x+(j-1.5)*width,[1e3*float(r[key]) for r in rows],width,label=name,color=color)
        axes[0].set_yscale('log');axes[0].set_ylabel('Warmed solve [ms], setup excluded');axes[0].legend(fontsize=8)
        axes[1].bar(x,[int(r['iterations']) for r in rows],color='#c77724');axes[1].set_ylabel('Accelerated neural PCG iterations')
        for ax in axes:ax.set_xticks(x,labels,rotation=30,ha='right');ax.grid(axis='y',alpha=.2)
        save(fig,out,'comparison')
    cases=sorted(stage.glob('convergence/*__fast_t6.csv')) or sorted(stage.glob('convergence/*__trace_t6.csv'))
    chosen=cases[:2] if len(cases)>6 else cases
    fig,axes=plt.subplots(len(chosen),1,figsize=(8,2.6*len(chosen)),squeeze=False,layout='constrained')
    for path,pair in zip(chosen,axes):
        history=read(path);ax=pair[0]
        for prefix,color,name in (('neural','#c77724','Neural'),('scaled Dirichlet','#426ba0','Vanilla SD'),('none','#999999','None')):
            data=[r for r in history if r['method'].startswith(prefix) and 'matched caches' not in r['method']]
            ax.semilogy([int(r['iteration']) for r in data],[float(r['residual']) for r in data],label=name,color=color)
        ax.axhline(1e-8,color='black',ls=':',lw=.8);ax.set_title(path.stem);ax.set_xlabel('Iteration');ax.set_ylabel('Relative dual residual');ax.grid(alpha=.2)
    if chosen:axes[0,0].legend();save(fig,out,'convergence')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',type=Path)
    main(parser.parse_args().stage)
