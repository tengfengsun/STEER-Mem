"""Paired independent runs and paired sample resampling are never conflated."""
import argparse,json,math,statistics
from pathlib import Path
import numpy as np
from scipy.stats import t,wilcoxon

def independent(rows):
    if len(rows) not in (3,4,5) or len({r['seed'] for r in rows})!=len(rows):raise ValueError('3–5 distinct paired run seeds required')
    if len({r['comparison_id'] for r in rows})!=1:raise ValueError('Mixed conditions')
    delta=np.array([r['steer']-r['rgmem'] for r in rows],dtype=float)
    if not np.isfinite(delta).all():raise ValueError('Nonfinite scores')
    n=len(delta);mean=float(delta.mean());sd=float(delta.std(ddof=1));half=float(t.ppf(.975,n-1))*sd/n**.5
    wins=int((delta>0).sum());losses=int((delta<0).sum());nonzero=wins+losses
    sign=1. if not nonzero else min(1.,2*sum(math.comb(nonzero,k) for k in range(min(wins,losses)+1))/2**nonzero)
    return {'kind':'independent_paired_runs','n':n,'differences':delta.tolist(),'mean':mean,'median':float(np.median(delta)),'sd_difference':sd,'t_ci95':[mean-half,mean+half],
        'wins':wins,'losses':losses,'ties':n-nonzero,'sign_p':sign,'wilcoxon_p':1. if not nonzero else float(wilcoxon(delta).pvalue),'limitation':'3–5 seeds yield limited evidence; t CI requires approximately normal independent differences'}

def bootstrap(a,b,seed=17,repeats=2000):
    if set(a)!=set(b) or not a:raise ValueError('Paired question identities required')
    delta=np.array([b[k]-a[k] for k in sorted(a)],dtype=float)
    if not np.isfinite(delta).all():raise ValueError('Nonfinite scores')
    rng=np.random.default_rng(seed);means=[float(rng.choice(delta,len(delta),replace=True).mean()) for _ in range(repeats)]
    return {'kind':'paired_sample_bootstrap_NOT_independent_runs','samples':len(delta),'mean':float(delta.mean()),'percentile_ci95':np.quantile(means,[.025,.975]).tolist(),'resamples':repeats,'seed':seed}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--output',required=True);p.add_argument('--sample-bootstrap',action='store_true');a=p.parse_args()
    data=json.loads(Path(a.input).read_text());result=bootstrap(data['a'],data['b']) if a.sample_bootstrap else independent(data)
    with Path(a.output).open('x') as f:json.dump(result,f,indent=2)
