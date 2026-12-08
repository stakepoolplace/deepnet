import re,glob,sys,statistics as st
D=sys.argv[1]
R={}
for p in sorted(glob.glob(f'seg04/{D}/*.log')):
    t=open(p).read()
    if 'TOTAL_SECS' not in t: continue
    n=p.split('/')[-1][:-4]; c,i,w=n.split('_'); d={}
    for k,v in re.findall(r' (K\d|inedites_K3)=([\d.]+)',re.search(r'ACC_T1(.*)',t)[1]): d[k]=float(v)
    m=re.search(r'reussite=(\S+) hasard=(\S+) \| MOTS_ISOLES.*=(\S+)',t); d['T3'],d['T3h'],d['mots']=map(float,m.groups())
    m=re.search(r'F1_frontieres=(\S+) unites/mots=(\S+) compositions/flux\(K3\)=(\S+)',t); d['F1'],d['u/m'],d['comp']=map(float,m.groups())
    m=re.search(r'inchange=(\S+) ressemblant_effet_different_correct=(\S+)',t); d['subS'],d['subL']=map(float,m.groups())
    m=re.search(r'K2 avant=(\S+) apres=(\S+) K3 apres=(\S+)',t); d['nrK2av'],d['nrK2'],d['nrK3']=map(float,m.groups())
    m=re.search(r'identifiabilite\(effets coherents par variante retenue\):(.*?) \|',t); d['ident']=m[1].strip()
    m=re.search(r'rappel des \d+ mots d.entrainement\) N15=(\S+) N30=(\S+) N60=(\S+).*aleatoires N60=(\S+)',t); d['cov60'],d['covR']=float(m[3]),float(m[4])
    m=re.search(r'candidats_actifs=(\d+) vrais_mots_actifs=(\d+)',t); d['actifs'],d['vrais']=int(m[1]),int(m[2])
    m=re.search(r'SIGNAL_UTILITE.*T1=(\S+) T2=(\S+) T1\+T2=(\S+)',t)
    if m: d['aucT1'],d['aucT2'],d['auc']=map(lambda x: float('nan') if x=='NaN' else float(x),m.groups())
    sel=re.findall(r'SELECTION ronde=(\d) (.*)',t); d['sel']=' || '.join(s[1] for s in sel)
    m=re.search(r'requetes_env=(\d+)',t); d['req']=int(m[1])
    R[(c,i,w)]=d
keys=['K1','K2','K3','K4','K6','K8','T3','T3h','mots','F1','u/m','comp','subS','subL','nrK2av','nrK2','nrK3','actifs','vrais','req']
print('| exécution | '+' | '.join(keys)+' |'); print('|'+'---|'*(len(keys)+1))
for k in sorted(R): print(f'| {"_".join(k)} | '+' | '.join(str(R[k][x]) for x in keys)+' |')
print()
for k in sorted(R):
    d=R[k]; extra=f" couverture60={d['cov60']} aleatoire60={d['covR']} identifiabilite:{d['ident']}"
    if 'auc' in d: extra+=f" AUC T1={d['aucT1']} T2={d['aucT2']} T1+T2={d['auc']}"
    if d['sel']: extra+=' SELECTION: '+d['sel']
    print('_'.join(k)+extra)
