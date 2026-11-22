#!/usr/bin/env python3
"""Agregats D1 (audit des cibles) depuis results/d1_actions.csv.gz. Sortie : results/d1_summary.txt"""
import gzip, collections, math, sys
P='experiments/cogloop/diag/results/'
rows=[l.rstrip('\n').split(';') for l in gzip.open(P+'d1_actions.csv.gz','rt')]
H=rows[0]; R=[dict(zip(H,r)) for r in rows[1:]]
out=[]
def pr(*a):
    s=' '.join(str(x) for x in a); out.append(s); print(s)
def sk(r): return (r['source'],r['seed'],r['instance'],r['t'],r['statehash'])
def subst(r):
    # action substantielle : ni START/ABORT d'une tache hors fermeture, ni ABORT sans progres
    if r['op']=='WAIT': return True
    if r['needed']=='0': return False
    if r['op']=='ABORT' and r['fresh']=='1': return False
    return True
for src in ('EXPERT','POL2B'):
    X=[r for r in R if r['source']==src]
    states=collections.defaultdict(list)
    for r in X: states[sk(r)].append(r)
    feas={k:v for k,v in states.items() if v[0]['feasible']=='1' and v[0]['proven']=='1'}
    pr('=====',src,': etats',len(states),'faisables prouves',len(feas),'infaisables',sum(1 for v in states.values() if v[0]['feasible']=='0'),'non prouves',sum(1 for v in states.values() if v[0]['proven']=='0'))
    # m1 : actions legales non etiquetees EQ / EQ+TOL par famille
    for lab,pred in (('toutes',lambda r:True),('substantielles',subst)):
        pr('-- actions', lab)
        for op in ('START','ABORT','WAIT'):
            L=[r for v in feas.values() for r in v if r['op']==op and r['cls'] in('EQ','TOL','DESTR') and r['labeled']=='0' and pred(r)]
            if not L: pr(' ',op,'aucune'); continue
            eq=sum(r['cls']=='EQ' for r in L); tol=sum(r['cls']=='TOL' for r in L)
            pr(f'  {op}: legales non etiquetees={len(L)}  EQ={eq/len(L):.3f}  EQ+TOL={(eq+tol)/len(L):.3f}  DESTR={(len(L)-eq-tol)/len(L):.3f}')
    # m2 / m2*
    for lab,pred in (('m2 (tel qu\'ecrit)',lambda r:True),('m2* (substantielles)',subst)):
        c=sum(1 for v in feas.values() if any(r['labeled']=='0' and r['cls'] in('EQ','TOL') and pred(r) for r in v))
        pr(f'{lab} : etats contamines {c}/{len(feas)} = {c/max(1,len(feas)):.3f}')
    c=sum(1 for v in feas.values() if any(r['labeled']=='0' and r['cls']=='EQ' and subst(r) for r in v))
    pr(f'   dont avec >=1 action substantielle EQ (valeur optimale egale) non etiquetee : {c/max(1,len(feas)):.3f}')
    # m3
    pr('m3 : plans tronques (budget 20000) :', sum(1 for v in states.values() if v[0]['planTruncated']=='1'),'/',len(states),
       ' etats sans plan (found=false, sautes en entrainement) :',sum(1 for v in states.values() if v[0]['planFound']=='0'),'/',len(states))
    pr('    ecart solveur origine vs corrige (vOrig!=vSolver) :',sum(1 for v in states.values() if v[0]['vOrig']!=v[0]['vSolver']),'/',len(states))
    pr('    etiquettes sur actions non optimales (labeled & cls in TOL/DESTR) :',sum(1 for v in feas.values() for r in v if r['labeled']=='1' and r['cls'] in('TOL','DESTR')),'actions etiquetees au total',sum(1 for v in feas.values() for r in v if r['labeled']=='1'))
    if src=='POL2B':
        # m4 : masse mu par classe (etats avec plan)
        tot=collections.Counter(); totS=collections.Counter()
        for v in states.values():
            if v[0]['planFound']!='1': continue
            for r in v:
                if r['mu_term']=='': continue
                key=r['cls'] if r['cls'] in('EQ','TOL','DESTR','ILLEGAL','UNPROVEN') else 'NONE'
                tot[key]+=float(r['mu_term'])
                if subst(r) : totS[key]+=float(r['mu_term'])
        z=sum(tot.values()); zs=sum(totS.values())
        pr('m4 : masse de la perte de non-vraisemblance par classe (tous) :',{k:round(v/z,3) for k,v in tot.items()},' EQ+TOL =',round((tot['EQ']+tot['TOL'])/z,3))
        pr('m4* : idem actions substantielles seulement (norme = masse totale, reversibles exclues du numerateur) :',{k:round(v/z,3) for k,v in totS.items()},' EQ+TOL =',round((totS['EQ']+totS['TOL'])/z,3))
        # m5 : classement du reseau parmi actions legales
        top1=top3=n=0; ch=collections.Counter()
        for k,v in feas.items():
            leg=[r for r in v if r['rankLegal']!='0' and r['cls'] in('EQ','TOL','DESTR')]
            if not leg: continue
            n+=1
            top1+=any(r['rankLegal']=='1' and r['cls']=='EQ' for r in leg)
            top3+=any(int(r['rankLegal'])<=3 and r['cls']=='EQ' for r in leg)
            c=[r for r in v if r['chosen']=='1']
            ch[c[0]['cls'] if c else 'NONE']+=1
        pr(f'm5 : top-1 legal EQ = {top1/n:.3f} ; EQ dans le top-3 legal = {top3/n:.3f} (etats faisables, n={n})')
        pr('    classe de l\'action CHOISIE par la politique (etats faisables) :',{k:round(v/sum(ch.values()),3) for k,v in ch.items()})
        # taux d'etats ou la politique choisit une action destructrice/illegale
open(P+'d1_summary.txt','w').write('\n'.join(out)+'\n')
