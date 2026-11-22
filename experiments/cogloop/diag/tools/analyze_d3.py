#!/usr/bin/env python3
"""D3 : distracteurs. Sortie : results/d3_summary.txt"""
import gzip, glob, collections, statistics as st
P='experiments/cogloop/diag/results/'
out=[]
def pr(*a):
    s=' '.join(str(x) for x in a); out.append(s); print(s)
tags=sorted({f.split('d3_runs_')[1][:-4] for f in glob.glob(P+'d3_runs_*.csv')})
for tag in tags:
    R=[l.rstrip('\n').split(';') for l in open(P+f'd3_runs_{tag}.csv')]; H=R[0]; R=[dict(zip(H,r)) for r in R[1:]]
    pr(f'===== {tag}')
    ks=sorted({int(r['k']) for r in R})
    base={}
    for r in R:
        if r['k']=='0': base[(r['seed'],r['instance'])]=int(r['success'])
    for k in ks:
        xs=[r for r in R if int(r['k'])==k and (r['seed'],r['instance']) in base]
        s=sum(int(r['success']) for r in xs)/len(xs); b=sum(base[(r['seed'],r['instance'])] for r in xs)/len(xs)
        pr(f'  k={k:2d} succes libre={s:.3f} (k=0 meme echantillon {b:.3f}, delta={s-b:+.3f}) rejets/ep={sum(int(r["rejected"]) for r in xs)/len(xs):.1f} n={len(xs)}')
    try: S=[l.rstrip('\n').split(';') for l in gzip.open(P+f'd3_steps_{tag}.csv.gz','rt')]
    except FileNotFoundError: continue
    H=S[0]; S=[dict(zip(H,r)) for r in S[1:]]
    for k in sorted({int(r['k']) for r in S}):
        X=[r for r in S if int(r['k'])==k]
        f=lambda c: st.mean(float(r[c]) for r in X)
        mu0=f('pStartU0')+f('pAbortU0'); mu=f('pStartU')+f('pAbortU')
        pr(f'  k={k:2d} pas={len(X)} dlogit_moy={f("dlogit_mean"):.3f} masse_utile(START+ABORT) k0={mu0:.3f} k={mu:.3f} ratio={mu/mu0:.3f} pWait k0={f("pWait0"):.3f} k={f("pWait"):.3f} pDist={f("pDist"):.3f} argmax_inchange={f("same_argmax"):.3f} tanhSat k0={f("tanhSat0"):.3f} k={f("tanhSat"):.3f} lnSat k0={f("lnSat0"):.3f} k={f("lnSat"):.3f} derive_cos={f("drift_cos"):.4f}')
open(P+'d3_summary.txt','w').write('\n'.join(out)+'\n')
