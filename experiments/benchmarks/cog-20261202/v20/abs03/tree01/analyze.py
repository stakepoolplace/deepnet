import re,glob,statistics as st
R={}
for p in sorted(glob.glob('abs03/tree01/*_lex*_s*.log')):
    n=p.split('/')[-1][:-4]; arm,lex,s=n.split('_'); d={}
    for l in open(p):
        m=re.match(r'ACC_K (.*)',l)
        if m:
            for k,v in re.findall(r'K(\d)=([\d.]+)',m[1]): d['K'+k]=float(v)
        if l.startswith('FERMETURE_EMPLACEMENTS'):
            for k,v in re.findall(r'(\S+)=([\d.]+)',l): d[k]=float(v)
        m=re.match(r'PARENTHESAGE_ALEATOIRE K4=(\S+) K6=(\S+) K8=(\S+)',l)
        if m: d['R4'],d['R6'],d['R8']=map(float,m.groups())
        m=re.match(r'INTERCHANGEABILITE meme_produit_meme_prediction=(\S+) produit_different_prediction_change=(\S+)',l)
        if m: d['IC'],d['ICd']=map(float,m.groups())
    R[(arm,lex,s)]=d
keys=['K4','K6','K8','uxu','c2xu','uxc2','c2xc2','c3xu','uxc3','c3xc3','c4xc4','R4','R6','R8','IC','ICd']
print('| bras | '+' | '.join(keys)+' |'); print('|'+'---|'*(len(keys)+1))
for arm in ['SHARED','TREEbal','TREErand']:
    rows=[d for (a,l,s),d in R.items() if a==arm]
    print(f'| {arm} (n={len(rows)}) | '+' | '.join('%.2f–%.2f'%(min(r[k] for r in rows),max(r[k] for r in rows)) for k in keys)+' |')
def m6(d): return min(d[k] for k in ['uxc3','c3xu','c3xc3','c4xc4','R6','R8'])
pairs=[(R[('TREErand',l,s)],R[('TREEbal',l,s)]) for (a,l,s) in R if a=='TREErand']
diff=[m6(a)-m6(b) for a,b in pairs]; print('T1 TREErand-TREEbal min6: moyenne %.3f, positifs %d/9'%(st.mean(diff),sum(x>0 for x in diff)), [round(x,2) for x in diff])
for arm in ['SHARED','TREEbal','TREErand']:
    ok=sum(1 for (a,l,s),d in R.items() if a==arm and min(d[k] for k in keys[3:11])>=0.9 and d['R6']>=0.9 and d['IC']>=0.95 and d['ICd']>=0.9)
    print('fermeture fonctionnelle',arm,ok,'/9')
best='TREErand' if st.mean(diff)>=0.1 and sum(x>0 for x in diff)>=8 else 'TREEbal'
for k in ['uxc2','uxc3']:
    dd=[R[(best,l,s)][k]-R[('SHARED',l,s)][k] for (a,l,s) in R if a=='SHARED']; print('T2',best,'- SHARED',k,'moyenne %.3f positifs %d/9'%(st.mean(dd),sum(x>0 for x in dd)))
