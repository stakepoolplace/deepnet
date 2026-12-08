import re,glob
rows=[]
for f in sorted(glob.glob('ewc02/P2_E*_s1.log')):
    t=open(f).read(); m=re.search(r'P2_(E\d)_l([0-9.]+)',f); st=re.findall(r'STAGE (\d) task=(\S+) examples=(\d+) mastered=(\w+) acc=\[([0-9.,]+)\] disp=([0-9.]+) secs=(\d+) penalty=([0-9.e-]+) mem=(\d+)',t)
    rows.append((m.group(1),float(m.group(2)),st))
print('| cond | λ | B maîtrisée (ex.) | C maîtrisée (ex.) | acc finales [A,B,C] | moyenne finale | anciennes (A,B) après C | compromis |')
print('|---|---|---|---|---|---|---|---|')
E0=(0.099,0.181); e0old=(E0[0]+E0[1])/2
for c,l,st in sorted(rows):
    if len(st)<3: print(f'| {c} | {l} | (incomplet) |'); continue
    a=[float(x) for x in st[2][4].split(',')]; exB=int(st[1][2]); exC=int(st[2][2]); mB=st[1][3]=='true'; mC=st[2][3]=='true'
    ok=mB and mC and exB<=61440 and exC<=40960; old=(a[0]+a[1])/2
    print(f'| {c} | {l} | {mB} ({exB}) | {mC} ({exC}) | [{a[0]:.3f}, {a[1]:.3f}, {a[2]:.3f}] | {sum(a)/3:.3f} | {old:.3f} | {"OUI" if ok and old>=e0old+0.10 else "non"} |')
