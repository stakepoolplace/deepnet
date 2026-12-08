import re,glob,statistics as st
R={}
for p in sorted(glob.glob('acqext2/P1/i*_w*.log')):
    t=open(p).read()
    if 'TOTAL_SECS' not in t: continue
    run=p.split('/')[-1][:-4]
    for line in t.splitlines():
        m=re.match(r'COND (\S+)',line)
        if not m or 'symbolique' in line: continue
        c=m[1]; d={}
        for k,v in re.findall(r'(nouvelle_1c|compositions_2-3c|anciennes|u×c3|c3×u|c3×c3|aleatoire|equilibre|gauche|c_seul|secs|parametres_mis_a_jour|exemples_anciens_rejoues|exemples_anciens|mises_a_jour)=([\d.]+)',line):
            d.setdefault(k,float(v))
        h=re.search(r'inedites_H aleatoire=(\S+) gauche=(\S+)',line); d['H']=float(h[1]); d['Hg']=float(h[2])
        ps=re.search(r'apprentissage_par_etape=(\S+)',line); d['stage']=[float(x) for x in ps[1].split('/')]
        R.setdefault(c,{})[run]=d
runs=sorted(R['A0'])
def succ(d): return d['nouvelle_1c']>=0.9 and d['compositions_2-3c']>=0.85 and d['anciennes']>=0.95 and min(d['u×c3'],d['c3×u'],d['c3×c3'])>=0.85
cols=['nouvelle_1c','compositions_2-3c','anciennes','u×c3','c3×u','c3×c3','aleatoire','gauche','H','Hg','c_seul']
print('| cond | '+' | '.join(cols)+' | étapes (min) | intégration | H≥0,80 | params | secs |'); print('|'+'---|'*(len(cols)+6))
order=['A0','A1','A1r','A2','A3','A4','I_E','I_EH','I_EC1','I_EC2','I_EC','I_Eexh']
for c in order:
    if c not in R: continue
    ds=[R[c][r] for r in runs if r in R[c]]
    rng=lambda k: f"{min(d[k] for d in ds):.2f}–{max(d[k] for d in ds):.2f}"
    stg='/'.join(f"{min(d['stage'][i] for d in ds):.2f}" for i in range(5))
    print(f"| {c} | "+' | '.join(rng(k) for k in cols)+f" | {stg} | {sum(succ(d) for d in ds)}/{len(ds)} | {sum(d['H']>=0.8 for d in ds)}/{len(ds)} | {int(ds[0].get('parametres_mis_a_jour',0))} | {st.mean(d.get('secs',0) for d in ds):.0f} |")
def contrast(a,b,k='compositions_2-3c',th=0.2):
    dif=[R[a][r][k]-R[b][r][k] for r in runs]; m=st.mean(dif); pos=sum(x>0 for x in dif)
    return f"{a}−{b} ({k}) : moyenne {m:+.3f}, positifs {pos}/{len(dif)}, min {min(dif):+.3f}, max {max(dif):+.3f} → seuil {th}: {'satisfait' if m>=th and pos>=7 else ('pas d effet detecte' if abs(m)<0.05 else 'non satisfait')}"
print(); print(contrast('A1r','A0',th=0.20)); print(contrast('A3','A1r',th=0.10)); print(contrast('A2','A1',th=0.10)); print(contrast('A1r','A1','anciennes',th=0.0))
print(contrast('A3','A1r','H',th=0.10)); print(contrast('A2','A1','nouvelle_1c',th=0.10))
for c in ['I_E','I_EH','I_EC1','I_EC2','I_EC']:
    dif=[R['A1r'][r]['compositions_2-3c']-R[c][r]['compositions_2-3c'] for r in runs]; near=sum(1 for r in runs if R['A1r'][r]['compositions_2-3c']-R[c][r]['compositions_2-3c']<=0.05 and R[c][r]['anciennes']>=0.95)
    print(f"gel {c} : A1r − {c} compositions moyenne {st.mean(dif):+.3f}, ≥0,20 dans {sum(x>=0.2 for x in dif)}/9 ; à ≤0,05 de A1r avec anciennes ≥0,95 : {near}/9")
