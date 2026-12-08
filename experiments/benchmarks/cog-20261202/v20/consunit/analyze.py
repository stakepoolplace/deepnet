import re,glob,statistics as st
R={}
for p in sorted(glob.glob('consunit/P1/*.log')):
    t=open(p).read()
    if 'TOTAL_SECS' not in t: continue
    c,i,w=re.match(r'.*/(\w+)_i(\d)_w(\d+)\.log',p).groups(); d={}
    m=re.search(r'UNITES_TOUCHEES n=(\d+) corrigees\(actives_correctes\)=(\d+) abandonnees=(\d+) actives_fausses=(\d+) \| dont_regroupements\(consequences_indirectes\) n=(\d+) corriges=(\d+) abandonnes=(\d+)',t)
    nT,tOk,tAb,tW,nG,gOk,gAb=map(int,m.groups()); d.update(nT=nT,corr=tOk/max(1,nT),ab=tAb/max(1,nT),wrong=tW/max(1,nT),nG=nG,gcorr=gOk/max(1,nG) if nG else float('nan'),gab=gAb/max(1,nG) if nG else float('nan'))
    m=re.search(r'UNITES_NON_TOUCHEES_CORRECTES_AVANT n=(\d+) conservees_correctes=(\d+) abandonnees=(\d+)',t); nU,uOk,uAb=map(int,m.groups()); d.update(nU=nU,cons=uOk/max(1,nU),uab=uAb/max(1,nU))
    m=re.search(r'DETECTION .*?rappel=([\d.]+) precision=([\d.]+)',t); d['rec'],d['prec']=float(m.group(1)),float(m.group(2))
    m=re.search(r'K3_avant_adaptation=([\d.]+) K3_apres=([\d.]+) K3_avec_motif_change=([\d.]+|NaN) K3_sans_motif_change=([\d.]+|NaN) T3_BUDGET8=([\d.]+) vrais_mots_actifs=(\d+) candidats_actifs=(\d+)',t)
    d['k3pre'],d['k3'],d['k3chg'],d['k3same'],d['t3b']=[float(x) for x in m.groups()[:5]]; d['true'],d['cand']=int(m.group(6)),int(m.group(7))
    m=re.search(r'COUTS requetes_detection=(\d+) requetes_verification_rejeu=(\d+) requetes_experiences_reorganisation=(\d+)',t); d['qdet'],d['qrep'],d['qreorg']=map(int,m.groups())
    d['secs']=int(re.search(r'TOTAL_SECS (\d+)',t).group(1)); R[(c,int(i),int(w))]=d
def arm(c): return {(k[1],k[2]):v for k,v in R.items() if k[0]==c}
def rng(v): v=[x for x in v if x==x]; return f"{min(v):.2f}–{max(v):.2f} (moy {st.mean(v):.2f})" if v else "NA"
cols=[('corr','correction touchées'),('ab','abandon touchées'),('wrong','touchées actives fausses'),('gcorr','regroupements touchés corrigés'),('cons','conservation non touchées'),('uab','non touchées abandonnées'),('rec','détection rappel'),('prec','détection précision'),('k3','K3 après'),('k3chg','K3 avec motif changé'),('k3same','K3 sans motif changé'),('t3b','T3b'),('true','vrais mots'),('qdet','req. détection'),('qrep','req. rejeu'),('qreorg','req. réorg.')]
print('| cond | '+' | '.join(c[1] for c in cols)+' |'); print('|'+'---|'*(len(cols)+1))
for c in ['C0','C1','C2','C3','CO','CT']:
    A=arm(c)
    if A: print(f"| {c} (n={len(A)}) | "+' | '.join(rng([d[k] for d in A.values()]) for k,_ in cols)+' |')
print()
for c in ['C0','C1','C2','C3','CO','CT']:
    A=arm(c)
    if not A: continue
    ok=sum(d['corr']>=0.80 and d['cons']>=0.90 for d in A.values()); print(f"CU1 {c}: correction ≥ 0,80 ET conservation ≥ 0,90 dans {ok}/{len(A)}" + (" → satisfait" if ok>=5 and c in ('C1','C2') else ""))
def contrast(a,b,key,lab=''):
    A,B=arm(a),arm(b); ks=sorted(set(A)&set(B)); dd=[A[k][key]-B[k][key] for k in ks]
    if not dd: return None
    print(f" {lab}{a}−{b} [{key}] moyenne {st.mean(dd):+.3f}, positifs {sum(x>0 for x in dd)}/{len(dd)}, valeurs {[round(x,3) for x in dd]}"); return st.mean(dd),sum(x>0 for x in dd)
print('CU2 (C2 − C0) : conservation ≥ +0,15 (≥ 5/6 positifs) ET correction ≥ −0,10 ET K3 ≥ −0,03')
a=contrast('C2','C0','cons'); b=contrast('C2','C0','corr'); c=contrast('C2','C0','k3')
if a and b and c: print(' → CU2', 'satisfait' if a[0]>=0.15 and a[1]>=5 and b[0]>=-0.10 and c[0]>=-0.03 else 'non satisfait')
print('CU3 (rejeu, descriptif)'); [contrast(x,y,k) for x,y in [('C2','C1'),('C3','C0')] for k in ['cons','corr','k3']]
A=arm('C1')
if A: r=st.mean(d['rec'] for d in A.values()); p=st.mean(d['prec'] for d in A.values()); print(f"CU4 détection C1 : rappel moyen {r:.3f}, précision moyenne {p:.3f} → {'satisfait' if r>=0.80 and p>=0.50 else 'non satisfait'}")
A=arm('CT')
if A: n=sum(d['corr']<0.80 for d in A.values()); print(f"Validité : CT correction < 0,80 dans {n}/{len(A)} → {'critère discriminant' if n>=4 else 'CU1 NON INFORMATIF'}")
