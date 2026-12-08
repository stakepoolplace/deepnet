#!/usr/bin/env python3
"""Applique CRITERES_VALIDITE.md (fixés avant exécution) aux journaux validite_lex*_*.log."""
import re, glob, collections
T = ['a_invalide', 'b_subdiviser', 'c_fusionner', 'd_contexte', 'aucun']
D = collections.defaultdict(dict)   # D[(lex,cond)] = {'curve': {maj: {t: acc}}, 'reach': {t: n}}
for f in sorted(glob.glob('validite_lex*_*.log')):
    cur = None
    for l in open(f):
        m = re.match(r'COND (\S+) init=\d+ lex=(\d+)', l)
        if m: cur = (int(m.group(2)), m.group(1)); D[cur] = {'curve': {}}; continue
        if cur and l.startswith('COURBE'):
            n = int(re.search(r'maj=(\d+)', l).group(1)); D[cur]['curve'][n] = {k: float(v) for k, v in re.findall(r'(\w+)=([\d.]+)', l) if k in T}
        if cur and l.startswith('UNITES_AFFECTEES'): D[cur]['units'] = l.strip()
        if cur and l.startswith('COUT_'): D[cur].setdefault('couts', []).append(l.strip())
def reach(c, t, thr=0.90):
    for n in sorted(c):
        if c[n][t] >= thr: return n
    return 10**9
lexs = sorted({k[0] for k in D}); B = [300, 900, 2700]
print('Lexiques :', lexs)
print('\n## Exactitude par type et budget (K0 / K1 / K4 / K4f)')
for lx in lexs:
    for b in B:
        row = []
        for c in ['K0', 'K1', 'K4', 'K4f']:
            if (lx, c) in D and b in D[(lx, c)]['curve']: row.append(c + ' ' + ' '.join(f"{D[(lx,c)]['curve'][b][t]:.2f}" for t in T))
        print(f' lex {lx} B={b}: ' + ' | '.join(row))
print('\n## Critères (types a–d)')
informative = {}
for ti, t in enumerate(T[:4]):
    res = []
    ok_any = False
    for b in B:
        v1 = all((lx, 'K4') in D and D[(lx, 'K4')]['curve'].get(b, {}).get(t, 0) >= 0.95 and D[(lx, 'K4')]['curve'][b]['aucun'] >= 0.95 for lx in lexs) if b >= 900 else None
        gaps = [D[(lx, 'K4')]['curve'][b][t] - D[(lx, 'K0')]['curve'][b][t] for lx in lexs if (lx, 'K4') in D and (lx, 'K0') in D]
        v2 = sum(g >= 0.10 for g in gaps) >= 2
        v4 = all(D[(lx, 'K0')]['curve'][b]['aucun'] >= 0.90 for lx in lexs if (lx, 'K0') in D)
        res.append((b, v1, v2, v4, gaps))
    v1_900 = all(r[1] for r in res if r[0] >= 900)
    r4 = [reach(D[(lx, 'K4')]['curve'], t) for lx in lexs if (lx, 'K4') in D]; r0 = [reach(D[(lx, 'K0')]['curve'], t) for lx in lexs if (lx, 'K0') in D]
    v3 = sum(a * 2 <= b for a, b in zip(r4, r0)) >= 2
    gap_ok = [b for (b, v1, v2, v4, g) in res if v1_900 and v2 and v4]
    cost_ok = v1_900 and v3 and all(r[3] for r in res)
    informative[t] = bool(gap_ok) or cost_ok
    for (b, v1, v2, v4, g) in res: print(f' {t} B={b}: V1(≥900)={v1_900 if b>=900 else "-"} V2={v2} V4={v4} écarts K4−K0={["%+.2f" % x for x in g]}')
    print(f' {t}: maj pour 0,90 K4={["∞" if x==10**9 else x for x in r4]} K0={["∞" if x==10**9 else x for x in r0]} → V3={v3} ; informatif écart {gap_ok} ; informatif coût {cost_ok}')
n = sum(informative.values())
print(f'\nTypes informatifs : {n}/4 {informative} → instrument {"VALIDE" if n >= 2 else "NON INFORMATIF"}')
print('\n## Unités et coûts')
for k in sorted(D):
    print(' ', k, D[k].get('units', ''), ' ; '.join(D[k].get('couts', [])))
