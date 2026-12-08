#!/usr/bin/env python3
"""Analyse du pilote CONS-UNIT2 v2 selon PREREGISTRATION_V21_CONSUNIT2_V2.md (P1–P5, non-informativité)."""
import re, glob, collections, statistics as st
T = ['a_invalide', 'b_subdiviser', 'c_fusionner', 'd_contexte', 'aucun']; T4 = T[:4]
R = {}  # R[(lex,init,cond,budget_run)] = dict
for f in sorted(glob.glob('pilot_lex*.log')):
    cur = None
    for l in open(f):
        m = re.match(r'COND (\S+) init=(\d+) lex=(\d+) budget=(\d+)', l)
        if m: cur = (int(m.group(3)), int(m.group(2)), m.group(1), int(m.group(4))); R[cur] = {'curve': {}, 'raw': []}; continue
        if not cur: continue
        R[cur]['raw'].append(l.rstrip())
        if l.startswith('COURBE'): n = int(re.search(r'maj=(\d+)', l).group(1)); R[cur]['curve'][n] = {k: float(v) for k, v in re.findall(r'(\w+)=([\d.]+)', l) if k in T}
        if l.startswith('UNITES_AFFECTEES'): R[cur]['cons'] = float(re.search(r'taux_conservation=([\d.]+)', l).group(1)); R[cur]['units'] = l.strip()
        if l.startswith('DETECTION'): v = dict(re.findall(r'(vp|fp|manques)=(\d+)', l)); R[cur]['det'] = {k: int(x) for k, x in v.items()}
        if l.startswith('REPARATION'): R[cur]['rep'] = l.strip()
        if l.startswith('COUT_REPRESENTATION'): R[cur]['rep_cost'] = l.strip()
        if l.startswith('COUT_COMPOSITION'): R[cur]['comp'] = float(re.search(r'flux=([\d.]+)', l).group(1))
        if l.startswith('COUT_REORGANISATION'): R[cur]['reorg'] = l.strip()
        if l.startswith('SECS'): R[cur]['secs'] = int(l.split()[1])
runs = sorted({(k[0], k[1]) for k in R}); B = [300, 900, 2700]
def run_of(lx, i, c, b):  # enregistrement donnant la valeur au budget b
    if c in ('K2', 'K3'): return R.get((lx, i, c, b))
    return R.get((lx, i, c, 2700))
def acc(lx, i, c, b, t):
    r = run_of(lx, i, c, b); return None if r is None or b not in r['curve'] else r['curve'][b][t]
def reach(lx, i, c, t, thr=0.90):
    r = R.get((lx, i, c, 2700))
    if r is None: return None
    for n in sorted(r['curve']):
        if r['curve'][n][t] >= thr: return n
    return 10**9
print(f'Exécutions (lexique, init) : {runs} ; enregistrements : {len(R)}')
print('\n## Exactitude moyenne [min–max] sur les 6 exécutions, par condition × budget (a b c d aucun)')
for b in B:
    for c in ['K0', 'K1', 'K2', 'K3', 'K4', 'K4f']:
        cells = []
        for t in T:
            v = [acc(lx, i, c, b, t) for lx, i in runs]; v = [x for x in v if x is not None]
            cells.append(f"{st.mean(v):.2f} [{min(v):.2f}–{max(v):.2f}]" if v else 'NA')
        print(f' B={b:4d} {c:3s}: ' + ' | '.join(cells))
def crit_diff(ca, cb, t, b, extra=True):
    n = 0; diffs = []
    for lx, i in runs:
        x, y = acc(lx, i, ca, b, t), acc(lx, i, cb, b, t)
        if x is None or y is None: continue
        d = x - y; diffs.append(d); r = run_of(lx, i, ca, b)
        ok = d >= 0.05 and (not extra or (r.get('cons', 0) >= 0.90 and r['curve'][b]['aucun'] >= 0.95))
        n += ok
    return n, diffs
print('\n## P1 (K3 − K0 ≥ +0,05 dans ≥ 5/6, conservation ≥ 0,90, « aucun » ≥ 0,95 ; décisif à 900 ou 2 700)')
P1 = {}
for t in T4:
    ok_b = []
    for b in B:
        n, d = crit_diff('K3', 'K0', t, b); print(f' {t} B={b}: {n}/6 ; écarts {["%+.2f" % x for x in d]}' + ('' if b > 300 else ' (non décisif)'))
        if b > 300 and n >= 5: ok_b.append(b)
    P1[t] = ok_b; print(f'  → P1 {t} : {"satisfait à " + str(ok_b) if ok_b else "non satisfait"}')
print('\n## P2 (maj. jusqu’à 0,90 : K3 ≤ ½ K0 dans ≥ 4/6 ; exécutions à 2 700)')
P2 = {}
for t in T4:
    a3 = [reach(lx, i, 'K3', t) for lx, i in runs]; a0 = [reach(lx, i, 'K0', t) for lx, i in runs]; a4 = [reach(lx, i, 'K4', t) for lx, i in runs]
    n = sum(x is not None and y is not None and x * 2 <= y for x, y in zip(a3, a0)); P2[t] = n >= 4
    fm = lambda v: ['∞' if x == 10**9 else x for x in v]
    print(f' {t}: K3 {fm(a3)} K0 {fm(a0)} (K4 {fm(a4)}) → {n}/6 → {"satisfait" if P2[t] else "non"}')
print('\n## P3 (K2 − K1 ≥ +0,05 dans ≥ 5/6 ; lecture identique à P1 : décisif à 900 ou 2 700 ; écart à K4f rapporté)')
P3 = {}
for t in T4:
    ok_b = []
    for b in B:
        n, d = crit_diff('K2', 'K1', t, b, extra=False); n4, d4 = crit_diff('K2', 'K4f', t, b, extra=False)
        print(f' {t} B={b}: {n}/6 ; K2−K1 {["%+.2f" % x for x in d]} ; K2−K4f {["%+.2f" % x for x in d4]}')
        if b > 300 and n >= 5: ok_b.append(b)
    P3[t] = ok_b; print(f'  → P3 {t} : {"satisfait à " + str(ok_b) if ok_b else "non satisfait"}')
print('\n## P4 (réparation attendue au budget 2 700, ≥ 4/6)')
def repaired(rep, t):
    if t == 'a_invalide': return 'N1=true N2=true cA_abandonne=true' in rep
    if t == 'b_subdiviser': return 'B1=true B2=true' in rep
    if t == 'c_fusionner': return bool(re.search(r'F\d=true', rep))
    m = re.search(r'paires_contexte=(\d+)/\d+ domaines_cD_revises=(\d+)', rep); return bool(m) and (int(m.group(1)) > 0 or int(m.group(2)) > 0)
P4 = {}
for c in ['K3', 'K2']:
    for t in T4:
        n = sum(repaired(R[(lx, i, c, 2700)]['rep'], t) for lx, i in runs if (lx, i, c, 2700) in R); P4[(c, t)] = n >= 4; print(f' {c} {t}: {n}/6 → {"satisfait" if n >= 4 else "non"}')
print('\n## P5 (détection : rappel ≥ 0,70 et précision ≥ 0,50 ; comptes regroupés sur les 6 exécutions, et par exécution)')
for c in ['K2', 'K3']:
    for b in B:
        vp = fp = mq = 0; per = []
        for lx, i in runs:
            r = R.get((lx, i, c, b))
            if r and 'det' in r: d = r['det']; vp += d['vp']; fp += d['fp']; mq += d['manques']; per.append((d['vp'] / max(1, d['vp'] + d['manques']), d['vp'] / max(1, d['vp'] + d['fp'])))
        rc, pr = vp / max(1, vp + mq), vp / max(1, vp + fp); nper = sum(a >= 0.70 and p >= 0.50 for a, p in per)
        print(f' {c} B={b}: rappel {rc:.2f} précision {pr:.2f} (regroupé) → {"satisfait" if rc >= 0.70 and pr >= 0.50 else "non"} ; par exécution {nper}/6')
print('\n## Non-informativité')
small = all(abs(st.mean(crit_diff('K3', 'K0', t, b, False)[1])) < 0.05 and abs(st.mean(crit_diff('K2', 'K1', t, b, False)[1])) < 0.05 for t in T4 for b in B)
noinf = small and not any(P2.values())
print(f' |K3−K0| et |K2−K1| < 0,05 partout : {small} ; P2 jamais satisfait : {not any(P2.values())} → {"NON INFORMATIF" if noinf else "informatif"}')
print('\n## Coûts (moyennes sur 6 exécutions au budget 2 700 ; K2/K3 aussi à 300 et 900)')
for c in ['K0', 'K1', 'K2', 'K3', 'K4', 'K4f']:
    for b in ([2700] if c not in ('K2', 'K3') else B):
        rs = [R[(lx, i, c, b)] for lx, i in runs if (lx, i, c, b) in R]
        if not rs: continue
        def num(key, pat): return st.mean(float(re.search(pat, r[key]).group(1)) for r in rs)
        print(f' {c} B={b}: unités_actives {num("rep_cost", r"unites_actives=(\d+)"):.1f} dérive_non_aff {num("rep_cost", r"derive_vecteurs_non_affectes=([\d.]+)"):.3f} dérive_op {num("rep_cost", r"derive_operateur=([\d.]+)"):.3f} '
              f'| composition {st.mean(r["comp"] for r in rs):.2f} | abandons {num("reorg", r"abandons=(\d+)"):.1f} fusions {num("reorg", r"fusions=(\d+)"):.1f} subdiv {num("reorg", r"subdivisions=(\d+)"):.1f} domaines {num("reorg", r"domaines=(\d+)"):.1f} repr_modif {num("reorg", r"representations_modifiees=(\d+)"):.1f} '
              f'requêtes_détection {num("reorg", r"requetes_detection=(\d+)"):.0f} requêtes_exp {num("reorg", r"requetes_experiences=(\d+)"):.0f} | conservation {st.mean(r["cons"] for r in rs):.2f} | secs {st.mean(r["secs"] for r in rs):.0f}')
print('\n## Courbes moyennes (exécutions à 2 700 ; moyenne a–d)')
for c in ['K0', 'K1', 'K2', 'K3', 'K4', 'K4f']:
    rs = [R[(lx, i, c, 2700)] for lx, i in runs if (lx, i, c, 2700) in R]
    if not rs: continue
    pts = sorted(rs[0]['curve']); print(f' {c}: ' + ' '.join(f"{n}:{st.mean(st.mean(r['curve'][n][t] for t in T4) for r in rs):.2f}" for n in pts if n in (150, 300, 600, 900, 1350, 1800, 2700)))
print('\n## Unités par exécution (budget 2 700)')
for k in sorted(R):
    if k[3] == 2700: print(' ', k, R[k].get('units', ''), '|', R[k].get('rep', ''))
