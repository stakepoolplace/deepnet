import re,glob,statistics as st
R={}
for p in sorted(glob.glob('treedepth/P1/*.log')):
    t=open(p).read()
    if 'TOTAL_SECS' not in t: continue
    n=p.split('/')[-1][:-4]; d={}
    a=re.search(r'AGREGATS vu\(K<=6,d<=5\)=([\d.]+) profond_inedit\(d>=7\)=([\d.]+) long_peu_profond\(K12-16,d4-5\)=([\d.]+) K8d7=([\d.]+)',t); d['vu'],d['deep'],d['longsh'],d['k8d7']=map(float,a.groups())
    for K in (12,16):
        g=re.search(r'GRILLE K%d (.*)'%K,t).group(1); d['g%d'%K]={int(k):float(v) for k,v in re.findall(r'd(\d+)=([\d.]+)',g)}
    c=re.search(r'CHARGE_x_PROFONDEUR.*?\) (.*)',t).group(1); cells={}
    for lab,body in re.findall(r'(b1|b2|b3-4|b>=5):(\S+)',c):
        vals=[]
        for x in body.split('|'):
            m=re.match(r'(NA|[\d.]+)\((\d+)\)',x); vals.append((float('nan') if m.group(1)=='NA' else float(m.group(1)),int(m.group(2))))
        cells[lab]=vals
    d['cells']=cells
    fm=re.search(r'FORMES (.*)',t).group(1); d['formes']={k:float(v) for k,v in re.findall(r'(K\d+\w+)=([\d.]+)',fm)}
    ms=re.findall(r'MEME_SEQUENCE K(\d+) .*?coherence_toutes_profondeurs=([\d.]+)',t); d['coh']={int(k):float(v) for k,v in ms}
    if n.startswith('dist_'): _,cond,w,s=n.split('_'); R[('dist',cond,w,s)]=d
    else: m=re.match(r'dev(\d+)_(\w+)_(w\d+)_(s\d)',n); R[('dev'+m.group(1),m.group(2),m.group(3),m.group(4))]=d
def get(part,cond): return {(k[2],k[3]):v for k,v in R.items() if k[0]==part and k[1]==cond}
def rng(v): v=[x for x in v if x==x]; return f"{min(v):.2f}–{max(v):.2f}" if v else "NA"
def wavg(cells,lab,idx=None):
    vs=cells[lab] if idx is None else [cells[lab][i] for i in idx]; n=sum(c for a,c in vs if a==a); return sum(a*c for a,c in vs if a==a)/n if n else float('nan')
print('## Partie 1 — distributions (min–max sur 6)'); print('| cond | vu | profond inédit | long peu profond | K8d7 | K16 d4 | K16 d15 | K12 équil. | K12 peigne g. | K12 peigne d. | cohérence K12 |'); print('|'+'---|'*11)
for c in ['R4','R6','S8','B6','C6','U6']:
    A=get('dist',c)
    if A: print(f"| {c} (n={len(A)}) | {rng([d['vu'] for d in A.values()])} | {rng([d['deep'] for d in A.values()])} | {rng([d['longsh'] for d in A.values()])} | {rng([d['k8d7'] for d in A.values()])} | {rng([d['g16'].get(4,float('nan')) for d in A.values()])} | {rng([d['g16'].get(15,float('nan')) for d in A.values()])} | {rng([d['formes']['K12bal'] for d in A.values()])} | {rng([d['formes']['K12left'] for d in A.values()])} | {rng([d['formes']['K12right'] for d in A.values()])} | {rng([d['coh'][12] for d in A.values()])} |")
print('\nTableau croisé charge × profondeur, R4 (moyenne pondérée sur 6 ; colonnes d≤5 | 6–8 | ≥9) :')
A=get('dist','R4')
for lab in ['b1','b2','b3-4','b>=5']:
    row=[]
    for i in range(3):
        vs=[d['cells'][lab][i] for d in A.values()]; n=sum(c for a,c in vs if a==a); row.append(f"{sum(a*c for a,c in vs if a==a)/n:.3f}(n={n})" if n else 'NA')
    print(f"  {lab}: "+' | '.join(row))
print('\nTD1 (R4, par exécution) :'); ok=0
for k,d in sorted(A.items()):
    c=d['cells']; a1=c['b3-4'][2][0]-c['b3-4'][0][0]; b2=wavg(c,'b>=5')-wavg(c,'b2'); good=(a1>=-0.05) and (b2<=-0.10); ok+=good; print(f"  {k}: b3-4 (d≥9 − d≤5) = {a1:+.3f} ; acc(b≥5) − acc(b2) = {b2:+.3f} → {'oui' if good else 'non'}")
print(f" → TD1 {ok}/{len(A)} → {'satisfait' if ok>=5 else 'non satisfait'}")
def contrast(p1,c1,p2,c2,key,thr,need=5,lab=''):
    A,B=get(p1,c1),get(p2,c2); ks=sorted(set(A)&set(B)); dd=[A[k][key]-B[k][key] for k in ks]
    if not dd: print(' NA',lab); return []
    print(f" {lab} {c1}−{c2} [{key}] : moyenne {st.mean(dd):+.3f}, ≥{thr}: {sum(x>=thr for x in dd)}/{len(dd)}, valeurs {[round(x,3) for x in dd]}"); return dd
print('TD2 (R6 − C6 ≥ +0,20 sur long peu profond ET profond inédit, ≥ 5/6)')
a=contrast('dist','R6','dist','C6','longsh',0.20); b=contrast('dist','R6','dist','C6','deep',0.20)
if a and b: print(' → TD2', 'satisfait' if sum(x>=0.2 and y>=0.2 for x,y in zip(a,b))>=5 else 'non satisfait')
print('TD3 (S8 − R4 ≥ +0,10 sur long peu profond, ≥ 5/6)')
a=contrast('dist','S8','dist','R4','longsh',0.10)
if a: print(' → TD3', 'satisfait' if sum(x>=0.1 for x in a)>=5 else 'non satisfait')
print('\n## Partie 2 — organisation (min–max sur 6)')
for u in ['1000','1500']:
    print(f'| régime ({u}) | vu | profond inédit | long peu profond | K8d7 |'); print('|---|---|---|---|---|')
    for g in ['MIX','SEQk','CUMk','SEQd','CUMd']:
        A=get('dev'+u,g)
        if A: print(f"| {g} (n={len(A)}) | {rng([d['vu'] for d in A.values()])} | {rng([d['deep'] for d in A.values()])} | {rng([d['longsh'] for d in A.values()])} | {rng([d['k8d7'] for d in A.values()])} |")
print('TD4 (1 000 : x − MIX ≥ +0,30 sur vu, ≥ 5/6)')
for g in ['SEQk','CUMk','SEQd','CUMd']:
    a=contrast('dev1000',g,'dev1000','MIX','vu',0.30)
    if a: print(f"  → {g} : {'satisfait' if sum(x>=0.3 for x in a)>=5 else 'non satisfait'}")
print('TD5 (1 500 : x − MIX ≥ +0,05 sur long peu profond ET profond inédit, ≥ 5/6)')
for g in ['SEQk','CUMk','SEQd','CUMd']:
    a=contrast('dev1500',g,'dev1500','MIX','longsh',0.05); b=contrast('dev1500',g,'dev1500','MIX','deep',0.05)
    if a and b: print(f"  → {g} : {'satisfait' if sum(x>=0.05 and y>=0.05 for x,y in zip(a,b))>=5 else 'non satisfait'}")
print('Descriptif : cumulatif − séquentiel')
for u in ['1000','1500']:
    contrast('dev'+u,'CUMk','dev'+u,'SEQk','vu',0,lab=u); contrast('dev'+u,'CUMd','dev'+u,'SEQd','vu',0,lab=u)
