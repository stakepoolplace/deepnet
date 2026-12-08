import re,glob,statistics as st
conds=['E0F','R50','R200','R1000','R1000f10','R1000d100','J']; R={}
for f in sorted(glob.glob('rep01/*_s*.log')):
    m=re.search(r'rep01/(\w+)_s(\d)\.log',f); c,s=m.group(1),int(m.group(2)); t=open(f).read()
    if 'TOTAL' not in t: continue
    stg=re.findall(r'STAGE (\d) task=(\S+) updates=(\d+) newExamples=(\d+) firstMasteredAtExamples=(-?\d+) acc=\[([0-9.,]+)\] secs=(\d+) (.*)',t)
    tot=re.search(r'TOTAL secs=(\d+) stockage_doubles=(\d+) relectures=(\d+)',t); R[(c,s)]=(stg,tot.groups())
print('| condition | graines | acc finale A (IDENT) | B (REL_ID) | C (NONID_D1) | D (NONID_E1, nouvelle) | moyenne anciennes (A,B,C) | nouvelle ≥0,97 à chaque étape | exemples neufs (total) | stockage (doubles) | relectures | secs |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for c in conds:
    ds=[R[(c,s)] for s in (1,2,3) if (c,s) in R]
    if not ds: continue
    fin=[[float(x) for x in d[0][3][5].split(',')] for d in ds]
    def ms(i): v=[f[i] for f in fin]; return f"{st.mean(v):.3f} [{min(v):.2f}–{max(v):.2f}]"
    old=[(f[0]+f[1]+f[2])/3 for f in fin]
    newok=sum(all(float(d[0][k][5].split(',')[k])>=0.97 for k in range(4)) for d in ds)
    nex=[sum(int(x[3]) for x in d[0]) for d in ds]
    print(f"| {c} | {len(ds)} | {ms(0)} | {ms(1)} | {ms(2)} | {ms(3)} | {st.mean(old):.3f} [{min(old):.2f}–{max(old):.2f}] | {newok}/{len(ds)} | {st.mean(nex):.0f} | {ds[0][1][1]} | {ds[0][1][2]} | {st.mean(int(d[1][0]) for d in ds):.0f} |")
print('\nMatrice tâches×étapes (moyenne des graines) :')
for c in conds:
    ds=[R[(c,s)] for s in (1,2,3) if (c,s) in R]
    if not ds: continue
    print(f'- {c}:')
    for k in range(4): print('   étape',k,[round(st.mean(float(d[0][k][5].split(',')[j]) for d in ds),3) for j in range(4)], 'premier point maîtrise (ex., moyenne):', st.mean(int(d[0][k][4]) for d in ds))
