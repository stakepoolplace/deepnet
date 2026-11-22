#!/usr/bin/env python3
"""D4 : distribution des causes de premiere perte. Sortie : results/d4_summary.txt"""
import collections
P='experiments/cogloop/diag/results/'
out=[]
def pr(*a):
    s=' '.join(str(x) for x in a); out.append(s); print(s)
for ver in ('2b','2'):
    try: L=[l.rstrip('\n').split(';') for l in open(P+f'd4_episodes_{ver}.csv')]
    except FileNotFoundError: continue
    H=L[0]; E=[dict(zip(H,r)) for r in L[1:]]
    n=len(E); succ=sum(e['success']=='1' for e in E)
    pr(f'===== FULL {ver} : episodes={n} succes={succ/n:.3f} (nNeeded<=6) ; infaisable des le depart={sum(e["infeasible_at_start"]=="1" for e in E)} ; non prouves={sum(int(e["unproven"])>0 for e in E)}')
    fail=[e for e in E if e['success']=='0']
    pr(f'  echecs={len(fail)}  statuts={dict(collections.Counter(e["status"] for e in fail))}')
    inf=[e for e in E if e['first_infeas_idx']!='-1']
    pr(f'  episodes avec perte de faisabilite ATTRIBUEE a une action : {len(inf)} ({len(inf)/n:.3f}) ; dont echecs : {sum(e["success"]=="0" for e in inf)}')
    c=collections.Counter(e['first_infeas_cause'] for e in inf)
    for k,v in c.most_common(): pr(f'     cause premiere infaisabilite {k}: {v} ({v/len(inf):.3f})')
    pr(f'     POST_EVENEMENT (<=5 decisions apres un evenement exogene) : {sum(e["first_infeas_post_event"]=="1" for e in inf)}/{len(inf)}')
    deg=[e for e in E if e['first_degrade_idx']!='-1']
    c=collections.Counter(e['first_degrade_cause'] for e in deg)
    pr(f'  premiere DEGRADATION (toute) : {len(deg)} episodes ; causes : '+', '.join(f'{k}={v}' for k,v in c.most_common()))
    fi=collections.Counter()
    for e in fail:
        if e['first_infeas_idx']!='-1': fi['perte attribuee a une action']+=1
        elif e['infeasible_at_start']=='1': fi['infaisable des le depart']+=1
        elif e['exo_infeasible_idx']!='-1': fi['infaisable sans action fautive (exogene/non detecte)']+=1
        elif e['status']=='STUCK': fi['STUCK sans perte']+=1
        else: fi['AUCUNE_PERTE_ATTRIBUEE (echec par echeance/autre)']+=1
    pr('  repartition des ECHECS :',dict(fi))
    exo=[e for e in fail if e['first_infeas_idx']=='-1']
    pre=[e for e in exo if e['first_degrade_idx']!='-1' and e['exo_infeasible_idx']!='-1' and int(e['first_degrade_idx'])<int(e['exo_infeasible_idx'])]
    pr(f'  echecs sans action fautive directe : {len(exo)} ; dont precedes d\'une DEGRADATION attribuee a une action (marge consommee) : {len(pre)} ; sans aucune degradation attribuee : {len(exo)-len(pre)}')
    pr(f'  rejets/episode={sum(int(e["rejected"]) for e in E)/n:.2f} ; episodes avec >=1 rejet avant la perte={sum(int(e["rejects_before_infeas"])>0 for e in inf)}/{len(inf)}')
open(P+'d4_summary.txt','w').write('\n'.join(out)+'\n')
