import re,glob,statistics as st
R={}
def f(rx,t,g=1,cast=float):
    m=re.search(rx,t); return cast(m.group(g)) if m else float('nan')
for p in sorted(glob.glob('segneural/P1/*.log')):
    t=open(p).read()
    if 'TOTAL_SECS' not in t: continue
    src,sc,i,w=re.match(r'.*/(\w+)_(single|reorg)_i(\d)_w(\d+)\.log',p).groups(); d={}
    pi=re.search(r'PROPOSITION_INITIALE (.*?) \|',t).group(1)
    d['n0']=f(r'PROPOSITION_INITIALE n=(\d+)',t); d['rec0']=f(r'PROPOSITION_INITIALE n=\d+ rappel_vrais_mots=([\d.]+)',t); d['prec0']=f(r'PROPOSITION_INITIALE .*?precision_valide=([\d.]+)',t)
    d['precF']=f(r'BIBLIOTHEQUE_FINALE .*?precision_valide=([\d.]+)',t); d['fragF']=f(r'BIBLIOTHEQUE_FINALE .*?fragments=(\d+)',t); d['groupF']=f(r'BIBLIOTHEQUE_FINALE .*?regroupements=(\d+)',t)
    d['true']=f(r'vrais_mots_actifs=(\d+)/15',t); d['cand']=f(r'BIBLIOTHEQUE candidats_actifs=(\d+)',t); d['F1']=f(r'F1_frontieres=([\d.]+)',t); d['um']=f(r'unites/mots=([\d.]+)',t)
    d['t3b']=f(r'T3_BUDGET8 reussite=([\d.]+)',t); d['sub1']=f(r'meme_effet_inchange=([\d.]+)',t); d['sub2']=f(r'ressemblant_effet_different_correct=([\d.]+)',t)
    ks=[f(r' K%d=([\d.]+)/'%k,t) for k in (1,2,3,4)]; d['k14']=sum(ks)/4; d['k8']=f(r' K8=([\d.]+)/',t)
    d['nr']=f(r'NOUVELLES_REALISATIONS.*?K2 avant=[\d.]+ apres=([\d.]+)',t)
    cm=re.search(r'conservees=(\d+)/(\d+) fonctionnellement_correctes=(\d+) \| unites_touchees: conservees=(\d+)/(\d+) correctes_si_conservees=(\d+)',t)
    d['consU']=int(cm.group(3))/max(1,int(cm.group(2))) if cm else float('nan'); d['K3chg']=f(r'K3_apres=([\d.]+)',t)
    nl=re.search(r'NOUVEAU_LEXIQUE.*',t).group(0)
    for k in ['N1','N0','N2_neuf','N2_transfere']:
        m=re.search(k+r'(?:\(\+300maj\))? n=(\d+) rappel_vrais_mots=([\d.]+).*?precision_valide=([\d.]+)',nl); d['nl_'+k]=(int(m.group(1)),float(m.group(2)),float(m.group(3))) if m else None
    d['expq']=f(r'requetes_experiences_reorganisation=(\d+)',t); d['secs']=f(r'TOTAL_SECS (\d+)',t); d['lm']=f(r'maj_modeles_langage=(\d+)',t)
    R[(src,sc,int(i),int(w))]=d
def arm(src,sc): return {(k[2],k[3]):v for k,v in R.items() if k[0]==src and k[1]==sc}
def rng(v): v=[x for x in v if x==x]; return f"{min(v):.2f}–{max(v):.2f}" if v else "NA"
cols=[('n0','N init'),('rec0','rappel init'),('prec0','précision valide init'),('true','vrais mots actifs'),('cand','candidats'),('precF','précision valide finale'),('fragF','fragments finaux'),('F1','F1'),('um','unités/mot'),('t3b','T3b'),('k14','K1–4'),('k8','K8'),('sub1','subst. même effet'),('sub2','subst. ressemblant'),('nr','nouv. réal. K2'),('consU','conservation chgt'),('K3chg','K3 après chgt'),('expq','req. réorg.'),('secs','secs')]
print('| bras | '+' | '.join(c[1] for c in cols)+' |'); print('|'+'---|'*(len(cols)+1))
for src in ['N0','N0n','N1','N2']:
    for sc in ['single','reorg']:
        A=arm(src,sc)
        if not A: continue
        print(f"| {src}_{sc} (n={len(A)}) | "+' | '.join(rng([d[c] for d in A.values()]) for c,_ in cols)+' |')
print()
def contrast(a,b,key,thr,need=5,lab=''):
    A,B=arm(*a),arm(*b); ks=sorted(set(A)&set(B)); dd=[A[k][key]-B[k][key] for k in ks]
    if not dd: print('NA',lab); return None
    m=st.mean(dd); pos=sum(x>0 for x in dd); print(f"{lab} {a[0]}_{a[1]} − {b[0]}_{b[1]} [{key}] : moyenne {m:+.3f}, positifs {pos}/{len(dd)}, valeurs {[round(x,3) for x in dd]}"); return m,pos,len(dd)
print('SN1 (non-infériorité N2_reorg vs N1_reorg)')
a=contrast(('N2','reorg'),('N1','reorg'),'t3b',-0.03,lab=' T3b'); b=contrast(('N2','reorg'),('N1','reorg'),'k14',-0.03,lab=' K1–4')
A=arm('N2','reorg'); tw=sum(d['true']>=13 for d in A.values()); print(f" N2_reorg vrais mots ≥ 13 : {tw}/{len(A)}")
if a and b: print(' → SN1', 'satisfait' if a[0]>=-0.03 and b[0]>=-0.03 and tw>=5 else 'non satisfait')
print('SN2 (N2_single vs N0_single et N0n_single)')
a=contrast(('N2','single'),('N0','single'),'t3b',0.10,lab=' T3b'); b=contrast(('N2','single'),('N0n','single'),'t3b',0.10,lab=' T3b')
if a and b: print(' → SN2', 'satisfait' if a[0]>=0.10 and a[1]>=5 and b[0]>=0.10 else 'non satisfait')
print('SN3 (précision valide initiale N2 − N0 ≥ 0,30 dans ≥ 5/6)')
A,B=arm('N2','single'),arm('N0','single'); dd=[A[k]['prec0']-B[k]['prec0'] for k in sorted(set(A)&set(B))]; print(f" différences {[round(x,3) for x in dd]} → {sum(x>=0.30 for x in dd)}/{len(dd)} → SN3 {'satisfait' if sum(x>=0.30 for x in dd)>=5 else 'non satisfait'}")
print('Descriptif : contrastes supplémentaires')
contrast(('N2','reorg'),('N0','reorg'),'t3b',0,lab=' T3b'); contrast(('N1','single'),('N0','single'),'t3b',0,lab=' T3b'); contrast(('N2','single'),('N1','single'),'t3b',0,lab=' T3b')
contrast(('N2','reorg'),('N1','reorg'),'consU',0,lab=' conservation'); contrast(('N2','reorg'),('N1','reorg'),'precF',0,lab=' précision finale')
print('Budget effectif (N init) par bras :', {f"{s}_{c}":sorted({int(d['n0']) for d in arm(s,c).values()}) for s in ['N0','N0n','N1','N2'] for c in ['single','reorg'] if arm(s,c)})
print('NOUVEAU_LEXIQUE (200 flux) moyenne sur les 42 exécutions (n, rappel, précision valide) :')
for k in ['N1','N0','N2_neuf','N2_transfere']:
    v=[d['nl_'+k] for d in R.values() if d['nl_'+k]]; print(f"  {k}: n {st.mean(x[0] for x in v):.1f} rappel {st.mean(x[1] for x in v):.3f} (min {min(x[1] for x in v):.3f}) précision {st.mean(x[2] for x in v):.3f}")
