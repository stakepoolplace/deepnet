import re,glob,statistics as st
R={}
for p in sorted(glob.glob('mlcs/gendiag/P1/*.log')):
    t=open(p).read()
    if 'TOTAL_SECS' not in t: continue
    n=p.split('/')[-1][:-4]; pos,reg,s=n.split('_'); d={}
    d['mast']=int(re.search(r'MAITRISE_np3-5 \(maj.\)=(-?\d+)',t)[1])
    for sec in ['NP','DISTRACTEURS','DISTANCE_REQUETE','DECALAGE_POSITION','LONGUEUR_SEULE','STABILITE']:
        line=re.search(r'^'+sec+r'.*',t,re.M)[0]; d[sec]={k:(float(v) if v!='NA' else float('nan')) for k,v in re.findall(r' (\w+[\d.]*)=(\S+)',line.split(')',1)[-1])}
    R.setdefault(pos+'-'+reg,{})[s]=d
modes=['ABS-BASE','OFF-BASE','NOPE-BASE','ABS-VAR']
print('| mode | maîtrise (maj.) | np5 | np6 | np7 | np8 | longueur seule L28/L32/L40 | décalage o16/o32 | distracteurs d3 | distance f16 | stabilité σ0,03 |'); print('|'+'---|'*11)
for m in modes:
    ds=list(R.get(m,{}).values())
    if not ds: continue
    f=lambda sec,k: f"{min(d[sec][k] for d in ds):.2f}–{max(d[sec][k] for d in ds):.2f}"
    print(f"| {m} (n={len(ds)}) | {sorted(d['mast'] for d in ds)} | {f('NP','np5')} | {f('NP','np6')} | {f('NP','np7')} | {f('NP','np8')} | {f('LONGUEUR_SEULE','L28')} / {f('LONGUEUR_SEULE','L32')} / {f('LONGUEUR_SEULE','L40')} | {f('DECALAGE_POSITION','o16')} / {f('DECALAGE_POSITION','o32')} | {f('DISTRACTEURS','d3')} | {f('DISTANCE_REQUETE','f16')} | {f('STABILITE','sigma0.03')} |")
print()
for m in modes:
    ds=list(R.get(m,{}).values()); g1=sum(all(d['NP'][k]>=0.9 for k in ['np6','np7','np8']) for d in ds); print(f"G1 {m}: np6-8 ≥ 0,90 dans {g1}/{len(ds)} → {'satisfait' if g1>=5 else 'non'}")
ab=[ (d['LONGUEUR_SEULE']['L28']+d['LONGUEUR_SEULE']['L32'])/2 for d in R['ABS-BASE'].values()]
of=[ (d['LONGUEUR_SEULE']['L28']+d['LONGUEUR_SEULE']['L32'])/2 for d in R['OFF-BASE'].values()]; no=[ (d['LONGUEUR_SEULE']['L28']+d['LONGUEUR_SEULE']['L32'])/2 for d in R['NOPE-BASE'].values()]
g2=sum(x<=0.7 for x in ab)>=5 and sum(x>=0.9 for x in of)>=5 and sum(x>=0.9 for x in no)>=5
print(f"G2 attribution positionnelle : ABS L28/32 {[round(x,2) for x in ab]} ; OFF {[round(x,2) for x in of]} ; NOPE {[round(x,2) for x in no]} → {'satisfait' if g2 else 'non satisfait'}")
for m in ['OFF-BASE','NOPE-BASE']:
    dd=[d['NP']['np8']-d['NP']['np5'] for d in R[m].values()]; print(f"G3 {m}: np8 − np5 médiane {st.median(dd):+.3f} → {'satisfait' if st.median(dd)>=-0.05 else 'non'}")
