import re,glob,statistics as st
R={}
def parse(p):
    t=open(p).read()
    if 'TOTAL_SECS' not in t: return None
    d={}; m=re.search(r'MAITRISE premiere=(-?\d+) stable\(2 evaluations consecutives\)=(-?\d+)',t); d['first'],d['stable']=int(m[1]),int(m[2])
    d['final']=dict((k,float(v)) for k,v in re.findall(r'(np\d)=([\d.]+)',re.search(r'ACC_FINAL(.*)',t)[1]))
    d['iv']=[float(x) for x in re.findall(r'=([\d.]+)',re.search(r'INTERVENTIONS(.*)',t)[1])]
    d['key']=[float(x) for x in re.findall(r'=([\d.]+)',re.search(r'SONDE_CLE@ANS(.*)',t)[1])]
    m=re.search(r'cibles_aux=(\d+)',re.search(r'COUTS.*',t)[0]); d['aux']=int(m[1]); d['secs']=int(re.search(r'secs_entrainement=(\d+)',t)[1])
    acc=re.findall(r'ACC upd=(\d+) .*?secs=(\d+)',t); d['secsAt']={int(u):int(s) for u,s in acc}
    a=re.search(r'ALPHA_FINAL(.*)',t)
    if a: d['alpha']={int(k):float(v) for k,v in re.findall(r'(\d+):([\d.]+)',a[1])}; c=re.search(r'CORRELATION alpha~facilite\(-perte\)=(\S+) alpha~similarite=(\S+)',t); d['corrE'],d['corrS']=float(c[1]),float(c[2]); m=re.search(r'passes_mesure=(\d+)',t); d['meas']=int(m[1])
    return d
for p in glob.glob('mlcs/gen/run/G*_s[123].log')+glob.glob('mlcs/g4/run/*.log'):
    n=p.split('/')[-1][:-4]; c,s=n.split('_'); d=parse(p)
    if d: R.setdefault(c,{})[s]=d
seeds=['s1','s2','s3','s4','s5','s6']
cens=lambda d: d['stable'] if d['stable']>0 else 6000
print('| bras | maîtrise stable s1–s6 | np6 | np7 | interventions min | sonde clé couche1 (moy) | cibles aux (moy) | secs (moy) |'); print('|---|---|---|---|---|---|---|---|')
for c in ['G0','G1','G2','G3','G4','G4e']:
    if c not in R: continue
    ds=[R[c].get(s) for s in seeds]; ok=[d for d in ds if d]
    print(f"| {c} | {' / '.join(str(d['stable']) if d else '—' for d in ds)} | {' '.join('%.2f'%d['final']['np6'] for d in ok)} | {' '.join('%.2f'%d['final']['np7'] for d in ok)} | {min(min(d['iv']) for d in ok):.2f} | {st.mean(d['key'][1] for d in ok):.2f} | {st.mean(d['aux'] for d in ok):.2e} | {st.mean(d['secs'] for d in ok):.0f} |")
def ratios(a,b): return [cens(R[a][s])/cens(R[b][s]) for s in seeds if s in R.get(a,{}) and s in R.get(b,{})]
if 'G4' in R and 'G0' in R:
    r=ratios('G4','G0'); allm=all(R['G4'][s]['stable']>0 for s in seeds if s in R['G4'])
    print(f"P1 G4/G0 : maîtrise {sum(R['G4'][s]['stable']>0 for s in R['G4'])}/{len(R['G4'])}, rapports {[round(x,2) for x in r]} → {'satisfait' if allm and len(r)==6 and sum(x<=0.5 for x in r)>=5 else 'non satisfait'}")
    r=ratios('G4','G2'); print(f"P2 G4/G2 : rapports {[round(x,2) for x in r]}, médiane {st.median(r):.2f}, G4 plus rapide dans {sum(x<1 for x in r)}/{len(r)} → {'satisfait' if st.median(r)<=0.75 and sum(x<1 for x in r)>=5 else 'non satisfait'}")
    r=ratios('G4','G4e'); ce=[R['G4'][s]['corrE'] for s in R['G4']]; print(f"P3 G4/G4e : rapports {[round(x,2) for x in r]}, médiane {st.median(r):.2f} ; corr(α,−perte) médiane {st.median(ce):.2f} → {'satisfait' if st.median(r)<=0.75 and st.median(ce)<0.5 else 'non satisfait'}")
    for s in seeds:
        if s in R['G4']:
            a=R['G4'][s]['alpha']; top=sorted(a,key=lambda k:-a[k])[:4]; print(f"G4 {s}: top α {[(k,round(a[k],3)) for k in top]} masse top2 {a[top[0]]+a[top[1]]:.2f} masse k∈{{1,2}} {a[1]+a[2]:.2f} corrE {R['G4'][s]['corrE']:.2f} corrS {R['G4'][s]['corrS']:.2f} passes_mesure {R['G4'][s]['meas']}")
    for s in seeds:
        if s in R.get('G4e',{}): a=R['G4e'][s]['alpha']; top=sorted(a,key=lambda k:-a[k])[:3]; print(f"G4e {s}: top α {[(k,round(a[k],3)) for k in top]}")
    for c in ['G0','G2','G4']:
        print(c,'temps jusqu’à maîtrise stable (s):',[R[c][s]['secsAt'].get(cens(R[c][s]),'cens') for s in seeds if s in R.get(c,{})])
