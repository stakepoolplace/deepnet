import re,glob,statistics as st
R={}
for p in sorted(glob.glob('mlcgen2/P1/*.log')):
    t=open(p).read()
    if 'TOTAL_SECS' not in t: continue
    _,pos,obj,w,s=p.split('/')[-1][:-4].split('_'); d={}
    d['mast']=int(re.search(r'MAITRISE stable=(-?\d+)',t).group(1))
    def line(tag): return {k:(float(v) if v!='NA' else float('nan')) for k,v in re.findall(r' (\w+?)=([\d.]+|NA)',re.search(r'^'+tag+r'.*',t,re.M).group(0).split(')',1)[-1] if '(' in re.search(r'^'+tag+r'.*',t,re.M).group(0) else re.search(r'^'+tag+r'.*',t,re.M).group(0))}
    d['NP']=line('NP '); d['POS']=line('POSITIONS_INEDITES'); d['LEN']=line('LONGUEUR_CONTEXTE'); d['KV']=line('DISTANCE_CLE_VALEUR'); d['DIS']=line('DISTRACTEURS'); d['NPO']=line('NP_ET_DECALAGE'); d['PERM']=line('PERMUTATION')
    d['gen']=all(d['NP'].get(k,0)>=0.90 for k in ['np6','np7','np8'])
    R[(pos,obj,w,s)]=d
def cell(pos,obj): return {(k[2],k[3]):v for k,v in R.items() if k[0]==pos and k[1]==obj}
def rng(v): v=[x for x in v if x==x]; return f"{min(v):.2f}–{max(v):.2f}" if v else "NA"
print('| encodage × objectif | n | maîtrise stable (maj.) | généralise np6–8 (toutes) | parmi maîtrisées | np5 | np6 | np7 | np8 | o32 | f24 | g2 (clé–valeur) | d2 (distracteurs) | np8 décalé 16 | ordre inchangé np4 | échange suivi np4 |')
print('|'+'---|'*16)
for obj in ['M0','M3']:
    for pos in ['ABS','REL','NOPE']:
        A=cell(pos,obj)
        if not A: continue
        ms=[d for d in A.values() if d['mast']>0]; g=sum(d['gen'] for d in A.values()); gm=sum(d['gen'] for d in ms)
        print(f"| {pos} {obj} | {len(A)} | {sorted(d['mast'] for d in A.values())} | {g}/{len(A)} | {gm}/{len(ms)} | {rng([d['NP']['np5'] for d in A.values()])} | {rng([d['NP']['np6'] for d in A.values()])} | {rng([d['NP']['np7'] for d in A.values()])} | {rng([d['NP']['np8'] for d in A.values()])} | {rng([d['POS'].get('o32',float('nan')) for d in A.values()])} | {rng([d['LEN']['f24'] for d in A.values()])} | {rng([d['KV']['g2'] for d in A.values()])} | {rng([d['DIS']['d2'] for d in A.values()])} | {rng([d['NPO'].get('np8',float('nan')) for d in A.values()])} | {rng([d['PERM']['np4_ordre_inchange'] for d in A.values()])} | {rng([d['PERM']['np4_echange_suit'] for d in A.values()])} |")
print()
for obj in ['M0','M3']:
    for pos in ['REL','NOPE']:
        A=cell(pos,obj)
        if len(A)<9: continue
        per={}
        for (w,s),d in A.items(): per.setdefault(w,[]).append(d['gen'])
        g=sum(d['gen'] for d in A.values()); worlds=all(sum(v)>=2 for v in per.values())
        c1=g>=7 and worlds; ab=cell('ABS',obj); gab=sum(d['gen'] for d in ab.values())/max(1,len(ab)); c2=(g/len(A)-gab)>=0.5
        c3=sum(d['PERM']['np4_ordre_inchange']>=0.95 and d['PERM']['np4_echange_suit']>=0.95 for d in A.values())>=7
        c4=sum(d['LEN']['f16']>=0.90 and d['LEN']['f24']>=0.90 for d in A.values())>=7
        print(f"{pos} {obj}: C1 {g}/9 généralisent, par monde {{{', '.join(f'{w}: {sum(v)}/{len(v)}' for w,v in sorted(per.items()))}}} → {'satisfait' if c1 else 'non'} ; C2 (vs ABS {gab:.2f}) → {'satisfait' if c2 else 'non'} ; C3 → {'satisfait' if c3 else 'non'} ; C4 → {'satisfait' if c4 else 'non'}")
print('\nContribution de l\'objectif (M3 − M0), par encodage : proportion de généralisation et maîtrise médiane')
for pos in ['ABS','REL','NOPE']:
    a,b=cell(pos,'M3'),cell(pos,'M0')
    if a and b: print(f" {pos}: généralisation {sum(d['gen'] for d in a.values())}/{len(a)} vs {sum(d['gen'] for d in b.values())}/{len(b)} ; maîtrise médiane {st.median([d['mast'] if d['mast']>0 else 99999 for d in a.values()])} vs {st.median([d['mast'] if d['mast']>0 else 99999 for d in b.values()])}")

# ---------------- dissection par facteur (toutes les exécutions, puis conditionnel aux exécutions maîtrisées)
def mean(v): v=[x for x in v if x==x]; return sum(v)/len(v) if v else float('nan')
F=[('NP','np6'),('NP','np7'),('NP','np8'),('POS','o8'),('POS','o16'),('POS','o32'),('POS','o64'),('LEN','f8'),('LEN','f16'),('LEN','f24'),('KV','g1'),('KV','g2'),('KV','g4'),('DIS','d1'),('DIS','d2'),('DIS','d3'),('NPO','np6'),('NPO','np8'),('PERM','np7_ordre_inchange'),('PERM','np7_echange_suit')]
print('\nDissection par facteur (moyennes ; « toutes » puis « maîtrisées »)')
print('| cellule | sous-ensemble | n | '+' | '.join(f"{g}:{k}" for g,k in F)+' |'); print('|'+'---|'*(len(F)+3))
for obj in ['M0','M3']:
    for pos in ['ABS','REL','NOPE']:
        A=cell(pos,obj)
        if not A: continue
        for lab,sub in [('toutes',list(A.values())),('maîtrisées',[d for d in A.values() if d['mast']>0])]:
            if not sub: print(f"| {pos} {obj} | {lab} | 0 |"+' |'*len(F)); continue
            print(f"| {pos} {obj} | {lab} | {len(sub)} | "+' | '.join(f"{mean([d[g].get(k,float('nan')) for d in sub]):.2f}" for g,k in F)+' |')
print('\nFiabilité et coût d\'apprentissage (maîtrise stable np3–5 ≥ 0,95 deux évaluations)')
for obj in ['M0','M3']:
    for pos in ['ABS','REL','NOPE']:
        A=cell(pos,obj)
        if not A: continue
        ms=sorted(d['mast'] for d in A.values() if d['mast']>0); print(f" {pos} {obj}: maîtrise {len(ms)}/{len(A)} ; mises à jour médiane {st.median(ms) if ms else 'NA'} (min {min(ms) if ms else 'NA'}, max {max(ms) if ms else 'NA'})")
