import re,glob,statistics as st
R={}
for p in sorted(glob.glob('mlcs/gen/run/G*_s*.log')):
    t=open(p).read()
    if 'TOTAL_SECS' not in t: continue
    c,s=p.split('/')[-1][:-4].split('_'); d={}
    m=re.search(r'MAITRISE premiere=(-?\d+) stable\(2 evaluations consecutives\)=(-?\d+)',t); d['first'],d['stable']=int(m[1]),int(m[2])
    d['final']=dict((k,float(v)) for k,v in re.findall(r'(np\d)=([\d.]+)',re.search(r'ACC_FINAL(.*)',t)[1]))
    d['iv']=[float(x) for x in re.findall(r'=([\d.]+)',re.search(r'INTERVENTIONS(.*)',t)[1])]
    d['key']=[float(x) for x in re.findall(r'=([\d.]+)',re.search(r'SONDE_CLE@ANS(.*)',t)[1])]
    d['val']=[float(x) for x in re.findall(r'=([\d.]+)',re.search(r'SONDE_VALEUR@ANS(.*)',t)[1])]
    m=re.search(r'COUTS mises_a_jour=\d+ jetons=(\d+) cibles_aux=(\d+) params=(\d+) secs_entrainement=(\d+)',t); d['tok'],d['aux'],d['par'],d['secs']=map(int,m.groups())
    acc=re.findall(r'ACC upd=(\d+) np3=(\S+) np4=(\S+) np5=(\S+) jetons=\d+ cibles_aux=\d+ secs=(\d+)',t); d['secsAt']={int(u):int(sec) for u,a,b,c2,sec in acc}
    R.setdefault(c,{})[s]=d
def cens(d): return d['stable'] if d['stable']>0 else 6000
print('| bras | maîtrise stable (maj.) s1/s2/s3 | 1re maîtrise | np3–5 final | np6 | np7 | clé/liaison/autre/perm. (min) | sonde clé ANS couches 0–4 (moy) | sonde valeur ANS couches 0–4 (moy) | cibles aux. | params | secs |')
print('|'+'---|'*12)
for c in ['G0','G1','G2','G3']:
    if c not in R: continue
    rows=[R[c][s] for s in sorted(R[c])]
    print(f"| {c} | {' / '.join(str(d['stable']) for d in rows)} | {' / '.join(str(d['first']) for d in rows)} | {' / '.join('%.2f'%st.mean([d['final'][k] for k in ['np3','np4','np5']]) for d in rows)} | {' / '.join('%.2f'%d['final']['np6'] for d in rows)} | {' / '.join('%.2f'%d['final']['np7'] for d in rows)} | {' / '.join('%.2f'%min(d['iv'][i] for d in rows) for i in range(4))} | {' '.join('%.2f'%st.mean(d['key'][l] for d in rows) for l in range(5))} | {' '.join('%.2f'%st.mean(d['val'][l] for d in rows) for l in range(5))} | {st.mean(d['aux'] for d in rows):.2e} | {rows[0]['par']} | {st.mean(d['secs'] for d in rows):.0f} |")
for c in ['G2','G3']:
    if c not in R or 'G0' not in R: continue
    ok=all(R[c][s]['stable']>0 for s in R[c]); ratio=[cens(R[c][s])/cens(R['G0'][s]) for s in sorted(R[c]) if s in R['G0']]
    print(f"{c} vs G0 : maîtrise stable 3/3={ok}, rapports maj. (censuré 6000) = {[round(x,2) for x in ratio]} -> {'satisfait' if ok and len(ratio)==3 and all(x<=0.5 for x in ratio) else 'non satisfait'}")
for s in ['s1','s2','s3']:
    for c in ['G0','G1','G2','G3']:
        if c in R and s in R[c]:
            d=R[c][s]; u=cens(d); print(c,s,'temps jusqu’à maîtrise stable (s) =', d['secsAt'].get(u,'censuré'))
