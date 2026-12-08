import re,glob,statistics as st
R={}
for p in sorted(glob.glob('acqext/P1/*.log')):
    t=open(p).read()
    if 'TOTAL_SECS' not in t: continue
    n=p.split('/')[-1][:-4]
    for m in re.finditer(r'COND (A\d r?|A0r|A\d) \| (.*)',t):
        c=m[1].strip(); d=dict((k,float(v)) for k,v in re.findall(r'([\w×\-/]+)=([\d.]+)',m[2])); R.setdefault(c,{})[n]=d
    m=re.search(r'INITIAL.*anciennes=(\S+)',t); R.setdefault('INIT',{})[n]={'anciennes':float(m[1])}
keys=['nouvelle_1c','compositions_2-3c','anciennes','u×c3','c3×u','c3×c3','aleatoire','equilibre','gauche','stockee','recalcul','mises_a_jour','parametres_mis_a_jour','secs']
print('exécutions:',len(R.get('A0',{})))
print('| cond | '+' | '.join(keys)+' | intégration réussie |'); print('|'+'---|'*(len(keys)+2))
for c in ['A0','A0r','A1','A2','A3','A5']:
    if c not in R: continue
    rows=list(R[c].values())
    ok=sum(1 for d in rows if d['nouvelle_1c']>=0.9 and d['compositions_2-3c']>=0.85 and d['anciennes']>=0.95 and min(d['u×c3'],d['c3×u'],d['c3×c3'])>=0.85)
    print(f'| {c} | '+' | '.join(('%.2f–%.2f'%(min(d[k] for d in rows),max(d[k] for d in rows))) if k not in ('mises_a_jour','parametres_mis_a_jour','secs') else '%.0f'%st.mean(d[k] for d in rows) for k in keys)+f' | {ok}/{len(rows)} |')
print('initial anciennes:',sorted(d['anciennes'] for d in R['INIT'].values()))
