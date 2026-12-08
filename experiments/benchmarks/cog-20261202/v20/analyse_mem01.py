import re,glob,statistics as st,sys
arms=['M0','M1','M2','M3','M4','M5','M6']
R={}
for f in sorted(glob.glob('mem01/pilot/E1_*_s*.log')):
    m=re.search(r'E1_(M\d)_s(\d)',f); a,s=m.group(1),int(m.group(2)); t=open(f).read()
    if 'FINAL' not in t: continue
    d={'params':int(re.search(r'PARAMS (\d+)',t).group(1))}
    for k,v in re.findall(r'(TRAIN|IID|COMP|CF_IID|CF_COMP)=([0-9.]+)',t.split('FINAL')[1].split('\n')[0]): d[k]=float(v)
    d['first']=int(re.search(r'JUSQU_A_MAITRISE.*=(-?\d+)',t).group(1))
    d['cells']=re.search(r'CELLS (.*)',t).group(1).strip()
    d['rel']=[float(x) for x in re.findall(r'(?:LT|SUC)\d=([0-9.]+)',re.search(r'IID_PAR_RELATION (.*?)\|',t).group(1))]
    d['op']=[float(x) for x in re.findall(r'=([0-9.]+)',re.search(r'IID_PAR_OPERATION (.*)',t).group(1))]
    ci=re.search(r'COUT_INFERENCE_us_par_exemple=(\d+) ; mises_a_jour=(\d+) ; secs_entrainement=(\d+)',t); d['inf'],d['upd'],d['secs']=map(int,ci.groups())
    tr={}
    for l in re.findall(r'TRANSPLANT (\S+) : tout=([0-9.]+) \(copieDonneur ([0-9.NaN]+), inertie ([0-9.NaN]+)\) \| strict=([0-9.]+) \(copieDonneur ([0-9.NaN]+), inertie ([0-9.NaN]+)\)',t): tr[l[0]]=l[1:]
    d['tr']=tr; pr=re.search(r'PROBES.*',t); d['probes']=pr.group(0) if pr else ''; g=re.search(r'PORTES_M5.*',t); d['gates']=g.group(0) if g else ''
    R[(a,s)]=d
def ev(d): return d['TRAIN']>=0.97 and d['IID']>=0.95 and d['CF_IID']>=0.90 and d['TRAIN']-d['IID']<=0.03
def mastered(d): return ev(d) and min(d['rel'])>=0.90 and min(d['op'])>=0.90
def lect(d):
    if not ev(d): return 'non évaluable'
    if d['COMP']>=0.90 and d['CF_COMP']>=0.80: return 'composition faible'
    if 0.40<=d['COMP']<=0.60 and d['IID']>=0.95: return 'mémorisation par cellule'
    if d['COMP']<0.40: return 'relation seule'
    return 'intermédiaire'
def fac(d):
    t=d['tr']
    try: return float(t['OP_tenue'][3])>=0.70 and float(t["OP_tenue"][4])<=0.30 and float(t['REL_tenue'][3])>=0.70 and float(t['OPID_seen'][3])>=0.80
    except Exception: return False
print('## 1. Résultats par exécution\n| exéc. | params | TRAIN | IID | COMP | CF_IID | CF_COMP | ex. maîtrise | s | µs inf. | évaluable | maîtrise indiv. | lecture |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for (a,s),d in sorted(R.items()): print(f"| {a}_s{s} | {d['params']} | {d['TRAIN']:.3f} | {d['IID']:.3f} | {d['COMP']:.3f} | {d['CF_IID']:.3f} | {d['CF_COMP']:.3f} | {d['first']} | {d['secs']} | {d['inf']} | {ev(d)} | {mastered(d)} | {lect(d)} |")
print('\n## 2. Moyennes par bras (min–max COMP) et verdicts préenregistrés\n| bras | n graines | évaluable (≥2/3) | COMP moy [min–max] | CF_COMP moy [min–max] | IID moy | ex. maîtrise (médiane) | factorisation vérifiée (≥2/3) | lectures |\n|---|---|---|---|---|---|---|---|---|')
S={}
for a in arms:
    ds=[R[(a,s)] for s in (1,2,3) if (a,s) in R]
    if not ds: continue
    S[a]=ds; e=sum(ev(d) for d in ds); f=sum(fac(d) for d in ds) if a not in('M0','M1') else None
    c=[d['COMP'] for d in ds]; cc=[d['CF_COMP'] for d in ds]; fm=[d['first'] for d in ds if d['first']>0]
    print(f"| {a} | {len(ds)} | {e}/{len(ds)} | {st.mean(c):.3f} [{min(c):.2f}–{max(c):.2f}] | {st.mean(cc):.3f} [{min(cc):.2f}–{max(cc):.2f}] | {st.mean(d['IID'] for d in ds):.3f} | {st.median(fm) if fm else 'n/a'} | {'n/a' if f is None else str(f)+'/'+str(len(ds))} | {', '.join(lect(d) for d in ds)} |")
print('\n## 3. Contrastes (min graines bras haut − max graines bras bas ≥ 0,05 sur COMP et CF_COMP)')
def lo(a,k): return min(d[k] for d in S[a])
def hi(a,k): return max(d[k] for d in S[a])
sig={}
for a in S:
    oth=[b for b in ('M0','M1','M6') if b in S and b!=a]
    if a in ('M0','M1') or not oth: continue
    ok=all(lo(a,'COMP')-hi(b,'COMP')>=0.05 and lo(a,'CF_COMP')-hi(b,'CF_COMP')>=0.05 for b in oth); sig[a]=ok
    print(f"- {a} vs {'/'.join(oth)} : "+'; '.join(f"{b}: ΔCOMP={lo(a,'COMP')-hi(b,'COMP'):+.3f}, ΔCF_COMP={lo(a,'CF_COMP')-hi(b,'CF_COMP'):+.3f}" for b in oth)+f" → signal={ok}")
for x,y,name in (('M6','M0','modularité (M6 vs M0)'),('M6','M1','modularité (M6 vs M1)'),('M3','M6','spécialisation / conditionnement (M3 vs M6)'),('M3','M2','séparation des paramètres (M3 vs M2)'),('M4','M3','information privilégiée (M4 vs M3)')):
    if x in S and y in S: print(f"- {name} : ΔCOMP(min−max)={lo(x,'COMP')-hi(y,'COMP'):+.3f} ; ΔCOMP(moyennes)={st.mean(d['COMP'] for d in S[x])-st.mean(d['COMP'] for d in S[y]):+.3f}")
print('\n## 4. Cellules tenues à part (COMP) par exécution')
for (a,s),d in sorted(R.items()): print(f"- {a}_s{s} : {d['cells']}")
print('\n## 5. Interventions (modèles à interface) : tout / strict (copieDonneur, inertie)')
for (a,s),d in sorted(R.items()):
    if d['tr']: print(f"- {a}_s{s} : "+' | '.join(f"{k}: tout={v[0]} strict={v[3]} (copie {v[4]}, inertie {v[5]})" for k,v in d['tr'].items()))
print('\n## 6. Sondes (informatives) et portes')
for (a,s),d in sorted(R.items()):
    if d['probes']: print(f"- {a}_s{s} : {d['probes'][d['probes'].find(':')+2:]}"+(' ; '+d['gates'] if d['gates'] else ''))
print('\n## 7. IID par relation / par opération')
for (a,s),d in sorted(R.items()): print(f"- {a}_s{s} : relations {d['rel']} ; opérations {d['op']}")
