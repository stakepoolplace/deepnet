import re,glob,statistics as st
R={}; S={}
KEYS=['c_seul','nouvelle_1c','compositions_2-3c','anciennes','fermeture_min','mixtes_inedites','plusieurs_c_inedites','inedites_resultat_connu','absentes_H']
def parse(seg):
    d={k:float(v) for k,v in re.findall(r'([\w-]+)=([\d.]+|NaN)',seg) if k in KEYS}; m=re.search(r'par_etape=([\d./]+)',seg); d['etapes']=[float(x) for x in m.group(1).split('/')] if m else []; return d
for p in sorted(glob.glob('acqext3/P1/*.log')):
    t=open(p).read()
    if 'TOTAL_SECS' not in t: continue
    i,w=re.match(r'.*/i(\d)_w(\d+)\.log',p).groups()
    for m in re.finditer(r'^COND (\w+).*?\| (.*?) \| COUT (.*)$',t,re.M):
        d=parse(m.group(2)); c=re.search(r'secs=(\d+)',m.group(3)); d['secs']=int(c.group(1)) if c else 0; d['minstage']=min(d['etapes']) if d['etapes'] else float('nan'); d['comp']=(d['mixtes_inedites']+d['plusieurs_c_inedites'])/2
        d['integ']=d['nouvelle_1c']>=0.90 and d['compositions_2-3c']>=0.85 and d['anciennes']>=0.95 and d['fermeture_min']>=0.85; d['H80']=d['absentes_H']>=0.80
        R[(m.group(1),int(i),int(w))]=d
    for m in re.finditer(r'^ETAPE (\w+) fin_etape=(\d) maj=(\d+) \| (.*)$',t,re.M): S[(m.group(1),int(i),int(w),int(m.group(2)))]=parse(m.group(4))
def arm(c): return {(k[1],k[2]):v for k,v in R.items() if k[0]==c}
def rng(v): v=[x for x in v if x==x]; return f"{min(v):.2f}–{max(v):.2f}" if v else "NA"
cols=['c_seul','nouvelle_1c','compositions_2-3c','anciennes','fermeture_min','mixtes_inedites','plusieurs_c_inedites','inedites_resultat_connu','absentes_H','minstage']
print('| cond | '+' | '.join(cols)+' | intégration | H≥0,80 | secs |'); print('|'+'---|'*(len(cols)+4))
for c in ['A0','MIXr','A1','SEQr','A2','A3','A4']:
    A=arm(c)
    if A: print(f"| {c} (n={len(A)}) | "+' | '.join(rng([d[k] for d in A.values()]) for k in cols)+f" | {sum(d['integ'] for d in A.values())}/{len(A)} | {sum(d['H80'] for d in A.values())}/{len(A)} | {st.mean(d['secs'] for d in A.values()):.0f} |")
def contrast(a,b,key,lab=''):
    A,B=arm(a),arm(b); ks=sorted(set(A)&set(B)); dd=[A[k][key]-B[k][key] for k in ks]
    if not dd: return None
    print(f" {lab}{a}−{b} [{key}] moyenne {st.mean(dd):+.3f}, positifs {sum(x>0 for x in dd)}/{len(dd)}, valeurs {[round(x,3) for x in dd]}"); return dd
print('\nAE1 (A2 − A1) : compositions ≥ +0,10 ET min par étape ≥ +0,20, dans ≥ 7/9')
a=contrast('A2','A1','comp'); b=contrast('A2','A1','minstage')
if a and b: n=sum(x>=0.10 and y>=0.20 for x,y in zip(a,b)); print(f" → AE1 {n}/{len(a)} → {'satisfait' if n>=7 else 'non satisfait'}")
print('AE2 (A2 − A0) : compositions ≥ −0,03 en moyenne')
a=contrast('A2','A0','comp')
if a: print(' → AE2', 'satisfait' if st.mean(a)>=-0.03 else 'non satisfait')
print('AE3 (A3 − A2) : anciennes ≥ +0,05 en moyenne OU A3 anciennes ≥ 0,95 dans ≥ 7/9 ; ET compositions ≥ −0,03')
a=contrast('A3','A2','anciennes'); b=contrast('A3','A2','comp'); A3=arm('A3')
if a and b: n95=sum(d['anciennes']>=0.95 for d in A3.values()); print(f" A3 anciennes ≥ 0,95 : {n95}/{len(A3)} → AE3 {'satisfait' if (st.mean(a)>=0.05 or n95>=7) and st.mean(b)>=-0.03 else 'non satisfait'}")
print('Descriptif : maintien (rejeu) et ordre'); [contrast(x,y,k) for x,y in [('SEQr','A1'),('MIXr','A0'),('A3','A0'),('A3','MIXr')] for k in ['anciennes','comp','minstage']]
print('\nTrajectoires (moyennes sur 9) aux fins d\'étape 1–4 : compositions mixtes | anciennes | exactitude par étape')
for c in ['A0','A1','A2','A3']:
    for s in range(1,5):
        v=[d for k,d in S.items() if k[0]==c and k[3]==s]
        if v: print(f"  {c} fin étape {s}: mixtes {st.mean(d['mixtes_inedites'] for d in v):.3f} anciennes {st.mean(d['anciennes'] for d in v):.3f} par_etape {'/'.join(f'{st.mean(d['etapes'][j] for d in v):.2f}' for j in range(5))}")
print('\nInédites à résultat connu vs absentes H (moyennes) :', {c:(round(st.mean(d['inedites_resultat_connu'] for d in arm(c).values()),3),round(st.mean(d['absentes_H'] for d in arm(c).values()),3)) for c in ['A0','MIXr','A1','SEQr','A2','A3','A4'] if arm(c)})
