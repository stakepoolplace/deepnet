import re,glob,statistics as st,math
R={}
for p in sorted(glob.glob('acqnet/rep/ACQ_*.log')):
    t=open(p).read()
    if 'TOTAL_SECS' not in t: continue
    n=p.split('/')[-1][:-4]; _,h,wd,s=n.split('_'); d={'h':int(h[1:]),'w':wd,'s':s}
    m=re.search(r'ACC_L (.*?) INJECTION_UNITE=(\S+)',t); d['L']=dict((k,float(v)) for k,v in re.findall(r'(L\d+)=([\d.]+)',m[1])); d['inj']=float(m[2])
    for c in 'STRMP':
        m=re.search(r'COND '+c+r' valides_niv1=(\d)/6 dont_elements_retenus=(\d)/(\d) niv2=(\d)/3 \| reut2=(\S+) reut4=(\S+) reut_retenus=(\S+) reut_connus=(\S+) reut_niv2=(\S+) \| ACQ compositions=(\d+) requetes=(\d+) pas_gradient=(\d+) stockes=(\d+) \| USAGE compositions/item=(\S+) consultations/item=(\S+)',t)
        g=m.groups(); f=lambda x: float('nan') if x=='NaN' else float(x)
        d[c]=dict(v1=int(g[0]),vH=int(g[1]),nH=int(g[2]),v2=int(g[3]),r2=f(g[4]),r4=f(g[5]),rH=f(g[6]),rK=f(g[7]),rL2=f(g[8]),acq=int(g[9]),q=int(g[10]),gs=int(g[11]),sto=int(g[12]),use=f(g[13]),look=f(g[14]))
    R[n]=d
print('exécutions terminées:',len(R))
for h in (0,4):
    rows=[d for d in R.values() if d['h']==h]
    if not rows: continue
    print(f'\n## retenus={h} (n={len(rows)})')
    print('opérateur: L8 %.2f–%.2f, L12 %.2f–%.2f, injection %.2f–%.2f'%(min(r['L']['L8'] for r in rows),max(r['L']['L8'] for r in rows),min(r['L']['L12'] for r in rows),max(r['L']['L12'] for r in rows),min(r['inj'] for r in rows),max(r['inj'] for r in rows)))
    print('| cond | valides niv1 (moy) | reut2 moy [min–max] | reut4 moy | reut éléments retenus moy | reut connus moy | niv2 validées moy | reut niv2 moy | compositions acquisition | compositions/usage | stockés |')
    print('|'+'---|'*11)
    for c in 'STRMP':
        X=[r[c] for r in rows]; mm=lambda k: st.mean([x[k] for x in X if not math.isnan(x[k])]) if any(not math.isnan(x[k]) for x in X) else float('nan')
        print(f"| {c} | {mm('v1'):.2f} | {mm('r2'):.3f} [{min(x['r2'] for x in X):.2f}–{max(x['r2'] for x in X):.2f}] | {mm('r4'):.3f} | {mm('rH'):.3f} | {mm('rK'):.3f} | {mm('v2'):.2f} | {mm('rL2'):.3f} | {mm('acq'):.0f} | {mm('use'):.2f} | {mm('sto'):.0f} |")
    e1=sum(1 for r in rows if r['M']['v1']>=4 and r['M']['r2']>=0.85); print('E1 (M ≥4/6 validées et reut2 ≥0,85):',e1,'/',len(rows))
    if h==4:
        e2=sum(1 for r in rows if r['M']['vH']>=2 and r['M']['rH']>=0.80); print('E2 (M éléments retenus ≥2/3 validés et reut ≥0,80):',e2,'/',len(rows))
    am=[(r['M']['acq']-r['T']['acq'])/(r['T']['use']-r['M']['use']) for r in rows]; print('E3 n* = (A_M − A_T)/(c_T − c_M) : min %.1f max %.1f (négatif = amorti dès le premier usage)'%(min(am),max(am)))
    print('P − M reut2 moyen: %.3f'%st.mean([r['P']['r2']-r['M']['r2'] for r in rows]))
