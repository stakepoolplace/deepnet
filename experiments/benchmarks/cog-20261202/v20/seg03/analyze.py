import re,glob,statistics as st
R={}
for p in sorted(glob.glob('seg03/P1/*.log')):
    t=open(p).read()
    if 'TOTAL_SECS' not in t: continue
    n=p.split('/')[-1][:-4]; arm,i,w=n.split('_'); d={}
    for k,v in re.findall(r' K(\d)=([\d.]+)',re.search(r'ACC_K(.*)',t)[1]): d['K'+k]=float(v)
    m=re.search(r'COMPOSITIONS_INEDITES K3=(\S+) \| NOUVELLES_REALISATIONS.*K1=(\S+) K3=(\S+)',t); d['inedit'],d['nrK1'],d['nrK3']=map(float,m.groups())
    m=re.search(r'precision=(\S+) rappel=(\S+) F1=(\S+) segments/vrais=(\S+)',t); d['prec'],d['rap'],d['F1'],d['seg']=map(float,m.groups())
    m=re.search(r'contextes_differents\)=(\S+) cos\(motifs_differents,meme_effet\)=(\S+) cos\(effets_differents\)=(\S+) cos\(ressemblants,effets_differents\)=(\S+)',t); d['ctx'],d['same'],d['diff'],d['look']=map(float,m.groups()); d['U']=d['same']-d['diff']
    m=re.search(r'inchangee=(\S+) ressemblant_effet_different_correct=(\S+)',t); d['subS'],d['subL']=map(float,m.groups())
    m=re.search(r'T3_selection_sans_entrainement_T3=(\S+) T2_equivalence_derivee=(\S+)',t); d['T3'],d['T2']=map(float,m.groups())
    m=re.search(r'depuis_modele=(\S+) depuis_zero=(\S+)',t); d['NLm'],d['NLz']=map(float,m.groups())
    m=re.search(r'requetes_env_supplementaires=(\d+)',t); d['req']=int(m[1])
    R.setdefault(arm,{})[(i,w)]=d
keys=['K3','K6','K8','inedit','nrK1','nrK3','F1','seg','ctx','same','diff','look','U','subS','subL','T3','T2','NLm','NLz','req']
print('| bras | '+' | '.join(keys)+' |'); print('|'+'---|'*(len(keys)+1))
for arm in ['S0','S0x','S1o','S1','S2','S3','A','D','N']:
    if arm not in R: continue
    rows=list(R[arm].values())
    print(f'| {arm} (n={len(rows)}) | '+' | '.join(('%.2f'%st.mean(r[k] for r in rows)) if k!='req' else str(rows[0][k]) for k in keys)+' |')
print('\nminimum–maximum par bras pour U, K6, K8 :')
for arm in R: print(arm, 'U %.2f–%.2f'%(min(r['U'] for r in R[arm].values()),max(r['U'] for r in R[arm].values())), 'K6 %.2f–%.2f'%(min(r['K6'] for r in R[arm].values()),max(r['K6'] for r in R[arm].values())), 'K8 %.2f–%.2f'%(min(r['K8'] for r in R[arm].values()),max(r['K8'] for r in R[arm].values())))
def contrast(a,b):
    if a not in R or b not in R: return
    ua=[R[a][k]['U'] for k in sorted(R[a])]; ub=[R[b][k]['U'] for k in sorted(R[b])]
    dd=st.mean(ua)-st.mean(ub); sep=min(ua)>max(ub); print(f'{a} vs {b} : ΔU={dd:+.3f} séparation(min>max)={sep} -> {"satisfait" if dd>=0.20 and sep else "non satisfait"}')
print(); contrast('S1','S0'); contrast('S2','S0'); print('descriptifs:'); contrast('S1','S1o'); contrast('S1o','S0'); contrast('S3','S0'); contrast('S0x','S0')
for arm in R:
    ok=sum(1 for r in R[arm].values() if r['K6']>=0.9 and r['K8']>=0.9 and r['U']>=0.5 and r['look']<=r['diff']+0.2 and r['subS']>=0.9 and r['subL']>=0.9)
    print('critère unités fonctionnelles',arm,ok,'/',len(R[arm]))
