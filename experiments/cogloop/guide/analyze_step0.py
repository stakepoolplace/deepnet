import csv, math, sys
from math import comb
rows=list(csv.DictReader(open('experiments/cogloop/guide/results/step0_states.csv'),delimiter=';'))
def agg(sel,label):
    sel=[r for r in sel if r['feasible']=='1']
    n=len(sel)
    if n==0: print(label,'aucun etat'); return {}
    out={'n':n}
    print(f"{label}: etats faisables={n}")
    for K in (1,2,3,5):
        net=sum(1 for r in sel if 0<int(r['rank_net'])<=K)/n
        de=sum(1 for r in sel if 0<int(r['rank_default'])<=K)/n
        gr=sum(1 for r in sel if 0<int(r['rank_greedy'])<=K)/n
        rnd=0
        for r in sel:
            N=int(r['nLegal']);e=int(r['nEQ'])
            rnd+= 1.0 if K>=N else 1-comb(N-e,K)/comb(N,K)
        rnd/=n
        print(f"  top-{K}: reseau={net:.3f} defaut={de:.3f} glouton={gr:.3f} aleatoire={rnd:.3f}  (reseau-aleatoire={net-rnd:+.3f})")
        out[K]=(net,rnd)
    return out
allr=rows
print("etats totaux",len(rows),"faisables",sum(r['feasible']=='1' for r in rows),"prouves",sum(r['proven']=='1' for r in rows))
res_p=agg([r for r in rows if r['proven']=='1'],"PROUVES")
res_a=agg(rows,"TOUS (meilleur trouve)")
agg([r for r in rows if r['proven']=='1' and int(r['nLegal'])>=3],"PROUVES nLegal>=3 (non trivial)")
agg([r for r in rows if int(r['nLegal'])>=3],"TOUS nLegal>=3")
for lo,hi in ((0,6),(7,12),(13,99)):
    pass
# tranche par temps
import collections
for lo,hi in ((0,5),(6,15),(16,999)):
    agg([r for r in rows if r['proven']=='1' and lo<=int(r['t'])<=hi],f"PROUVES t in [{lo},{hi}]")
sel=[r for r in rows if r['feasible']=='1']
print("net argmax EQ:", sum(r['net_argmax_is_eq']=='1' for r in sel)/len(sel))
print("meilleur EQ = WAIT parmi etats avec START necessaire legal:", sum(r['best_eq_is_wait']=='1' for r in sel if r['hasNeededStart']=='1'),"/",sum(1 for r in sel if r['hasNeededStart']=='1'))
base=res_p if sum(r['proven']=='1' for r in rows)>=300 else res_a
net3,rnd3=base[3]
print("REGLE D'ARRET (base:",'prouves' if base is res_p else 'tous',") top3 reseau=%.3f, alea=%.3f, ecart=%.3f ->"%(net3,rnd3,net3-rnd3), "ARRET" if (net3<0.80 or net3-rnd3<0.10) else "POURSUITE"+(" avec reserve" if net3<0.90 else ""))
