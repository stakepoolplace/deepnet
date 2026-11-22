#!/usr/bin/env python3
"""D2 : qualite de hypo. Sortie : results/d2_summary.txt"""
import gzip, collections, math, sys, random
P='experiments/cogloop/diag/results/'
out=[]
def pr(*a):
    s=' '.join(str(x) for x in a); out.append(s); print(s)
def auc(sc,y):
    idx=sorted(range(len(sc)),key=lambda i:sc[i]); n=len(sc); rs=0; npos=sum(y); nneg=n-npos
    if npos==0 or nneg==0: return float('nan')
    i=0
    while i<n:
        j=i
        while j+1<n and sc[idx[j+1]]==sc[idx[i]]: j+=1
        r=(i+j)/2+1
        for k in range(i,j+1):
            if y[idx[k]]: rs+=r
        i=j+1
    return (rs-npos*(npos+1)/2)/(npos*nneg)
def sig(x): return 1/(1+math.exp(-x))
for ver in ('2','2b'):
    try: C=[l.rstrip('\n').split(';') for l in gzip.open(P+f'd2_candidates_{ver}.csv.gz','rt')]
    except FileNotFoundError: continue
    D=[l.rstrip('\n').split(';') for l in open(P+f'd2_decisions_{ver}.csv')][1:]
    C=C[1:]
    for jeu in ('VAL_ID','VAL_CAL','ALL'):
        cc=[r for r in C if jeu=='ALL' or r[1]==jeu]; dd=[r for r in D if jeu=='ALL' or r[1]==jeu]
        sc=[float(r[8]) for r in cc]; y=[int(r[9]) for r in cc]; p=[sig(s) for s in sc]
        n=len(y); prev=sum(y)/n
        tp=sum(1 for a,b in zip(p,y) if a>=.5 and b); fp=sum(1 for a,b in zip(p,y) if a>=.5 and not b); fn=sum(1 for a,b in zip(p,y) if a<.5 and b)
        brier=sum((a-b)**2 for a,b in zip(p,y))/n
        B=10; ece=0
        for b in range(B):
            sel=[(a,c) for a,c in zip(p,y) if min(B-1,int(a*B))==b]
            if sel: ece+=len(sel)/n*abs(sum(a for a,_ in sel)/len(sel)-sum(c for _,c in sel)/len(sel))
        # top1 par etat
        d_top=[int(r[8]) for r in dd]; dn=len(dd)
        # top1 conditionnel : etats ou il existe au moins un candidat pret
        dcond=[int(r[8]) for r in dd if int(r[7])>0]
        starts=[r for r in dd if r[9]=='START']
        acc=sum(int(r[10]) for r in starts)/max(1,len(starts))
        agree=sum(int(r[11]) for r in starts)/max(1,len(starts))
        pr(f'[v{ver} {jeu}] candidats={n} prevalence={prev:.3f} AUC={auc(sc,y):.3f} precision@0.5={tp/max(1,tp+fp):.3f} rappel@0.5={tp/max(1,tp+fn):.3f} Brier={brier:.3f} ECE={ece:.3f}')
        pr(f'      decisions={dn} top1_hypo_pret(tous etats)={sum(d_top)/dn:.3f} top1_hypo_pret(etats avec >=1 pret, n={len(dcond)})={sum(dcond)/max(1,len(dcond)):.3f}')
        pr(f'      START choisis={len(starts)} taux acceptation du START choisi={acc:.3f} ; START choisi = top1 hypo : {agree:.3f}')
        # AUC intra-etat (moyenne)
        g=collections.defaultdict(lambda:([],[]))
        for r in cc: k=(r[2],r[3],r[4]); g[k][0].append(float(r[8])); g[k][1].append(int(r[9]))
        aucs=[auc(a,b) for a,b in g.values() if 0<sum(b)<len(b)]
        aucs=[x for x in aucs if not math.isnan(x)]
        pr(f'      AUC intra-etat moyenne={sum(aucs)/max(1,len(aucs)):.3f} (etats avec les 2 classes : {len(aucs)})')
open(P+'d2_summary.txt','w').write('\n'.join(out)+'\n')
