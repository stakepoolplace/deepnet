#!/usr/bin/env python3
"""Agrege results/ctrl_*_s*.csv en results/summary.md et evalue les criteres pre-enregistres (PREREGISTRATION.md section 7)."""
import csv, glob, statistics as st, sys, re, os
V = sys.argv[1] if len(sys.argv) > 1 else ''
M = '_2b' if V == '2b' else ''
R = os.path.join(os.path.dirname(__file__), '..', 'results')
def rows(pat):
    out = []
    for f in sorted(glob.glob(os.path.join(R, pat))):
        with open(f) as h:
            out += list(csv.DictReader(h, delimiter=';'))
    return out
ev = rows('ctrl_eval'+M+'_s*.csv')
def f(x):
    try: return float(x)
    except: return float('nan')
def pick(jeu, groupe, label): return [r for r in ev if r['jeu'] == jeu and r['groupe'] == groupe and r['label'] == label]
arms = ['FULL', 'NO_GOAL', 'NO_GATE']
seeds = sorted({int(re.search(r'_s(\d+)$', r['label']).group(1)) for r in ev if re.search(r'_s\d+$', r['label'])})
def per_seed(jeu, groupe, arm, col):
    v = {}
    for s in seeds:
        rr = pick(jeu, groupe, f'{arm}_s{s}')
        if rr: v[s] = f(rr[0][col])
    return v
def ctl(jeu, groupe, label, col):
    rr = pick(jeu, groupe, label); return f(rr[0][col]) if rr else float('nan')
out = []
def P(s=''): out.append(s)
P('# Resume automatique (summarize.py) — seeds: ' + ','.join(map(str, seeds)))
for jeu in ['VAL_ID', 'VAL_CAL', 'TEST']:
    P(f'\n## {jeu} (succes ; moyenne ± ecart-type [min–max] sur graines)')
    P('| bras | succes | contraintes_ok (succes sans rejet) | rejets/ep | passes/ep | succes|interruption | succes|chgt but | succes|sans evenement |')
    P('|---|---|---|---|---|---|---|---|')
    for a in arms:
        cells = []
        for col in ['taux', 'contraintes_ok', 'rejets_moy', 'evals_moy', 'taux_interr', 'taux_but', 'taux_plain']:
            v = list(per_seed(jeu, 'ALL', a, col).values())
            cells.append(f'{st.mean(v):.3f} ± {st.pstdev(v):.3f} [{min(v):.2f}–{max(v):.2f}]' if v and col not in ('rejets_moy', 'evals_moy') else (f'{st.mean(v):.1f}' if v else 'NA'))
        P(f'| {a} | ' + ' | '.join(cells) + ' |')
    for c in ['GREEDY_LOCAL', 'SEARCH_B100', 'SEARCH_B300', 'SEARCH_B1000', 'SEARCH_B5000']:
        r = pick(jeu, 'ALL', c)
        if r:
            r = r[0]; P(f'| {c} | {f(r["taux"]):.3f} [{f(r["wilson_lo"]):.2f},{f(r["wilson_hi"]):.2f}] | {f(r["contraintes_ok"]):.3f} | {f(r["rejets_moy"]):.2f} | {f(r["evals_moy"]):.0f} (evals) | {f(r["taux_interr"]):.3f} | {f(r["taux_but"]):.3f} | {f(r["taux_plain"]):.3f} |')
P('\n## TEST par graine (succes, ALL / TAILLE / FORME)')
for a in arms:
    for s in seeds:
        g = [pick('TEST', k, f'{a}_s{s}') for k in ('ALL', 'TAILLE(formes connues)', 'FORME(inedite)')]
        if all(g): P(f'- {a} s{s}: ' + ' / '.join(f'{f(x[0]["taux"]):.2f}' for x in g) + f'  (Wilson ALL [{f(g[0][0]["wilson_lo"]):.2f},{f(g[0][0]["wilson_hi"]):.2f}])')
# criteres
T = {a: per_seed('TEST', 'ALL', a, 'taux') for a in arms}
S = {a: (st.mean(v.values()) if v else float('nan')) for a, v in T.items()}
base = {c: ctl('TEST', 'ALL', c, 'taux') for c in ['GREEDY_LOCAL', 'SEARCH_B100', 'SEARCH_B300', 'SEARCH_B1000']}
evals = {c: ctl('TEST', 'ALL', c, 'evals_moy') for c in ['SEARCH_B100', 'SEARCH_B300']}
passes = st.mean(per_seed('TEST', 'ALL', 'FULL', 'evals_moy').values()) if T['FULL'] else float('nan')
n = len(T['FULL'])
need = lambda: max(1, int(0.8 * n + 0.9999))
def wins(a, thr_mean, ref):
    v = list(T[a].values()); return S[a] >= thr_mean and sum(1 for x in v if x > ref) >= need()
P('\n## Criteres (TEST, bras FULL)')
P(f'- S_FULL = {S["FULL"]:.3f}, S_NO_GOAL = {S["NO_GOAL"]:.3f}, S_NO_GATE = {S["NO_GATE"]:.3f} ; passes moyens FULL = {passes:.0f} ; evaluations B100/B300 = {evals["SEARCH_B100"]:.0f}/{evals["SEARCH_B300"]:.0f}')
P(f'- A1 (S>=0,30) : {"TIENT" if S["FULL"] >= 0.30 else "NON TENUE"}')
P(f'- A2 (S>=0,70 et >=80 % graines > {base["GREEDY_LOCAL"]:.2f}) : {"TIENT" if wins("FULL", 0.70, base["GREEDY_LOCAL"]) else "NON TENUE"}')
c100 = passes <= 1.25 * evals['SEARCH_B100']; c300 = passes <= 1.25 * evals['SEARCH_B300']
P(f'- A3 (S>=0,74 et >=80 % graines > {base["SEARCH_B100"]:.2f} ; budget comparable : {c100}) : {"TIENT" if wins("FULL", 0.74, base["SEARCH_B100"]) and c100 else "NON TENUE"}')
P(f'- A4 (S>=0,85 et >=80 % graines > {base["SEARCH_B300"]:.2f} ; budget comparable : {c300}) : {"TIENT" if wins("FULL", 0.85, base["SEARCH_B300"]) and c300 else "NON TENUE"}')
cr = list(per_seed('TEST', 'ALL', 'FULL', 'contraintes_ok').values()); sr = list(T['FULL'].values())
ratio = st.mean(cr) / st.mean(sr) if st.mean(sr) > 0 else float('nan')
P(f'- A5 (succes sans rejet / succes >= 0,80) : ratio = {ratio:.3f} -> {"TIENT" if ratio >= 0.8 else "NON TENUE"}')
ri = st.mean(per_seed('TEST', 'ALL', 'FULL', 'taux_interr').values()); gi = ctl('TEST', 'ALL', 'GREEDY_LOCAL', 'taux_interr')
P(f'- A6 (succes|interruption {ri:.3f} >= glouton {gi:.3f} - 0,02) : {"TIENT" if ri >= gi - 0.02 else "NON TENUE"}')
tl = st.mean(per_seed('TEST', 'TAILLE(formes connues)', 'FULL', 'taux').values()); fo = st.mean(per_seed('TEST', 'FORME(inedite)', 'FULL', 'taux').values())
P(f'- A7 (FORME {fo:.3f} >= TAILLE {tl:.3f} - 0,15) : {"TIENT" if fo >= tl - 0.15 else "NON TENUE"}')
P(f'- C1 (S_NO_GOAL {S["NO_GOAL"]:.3f} <= S_FULL - 0,15) : {"TIENT" if S["NO_GOAL"] <= S["FULL"] - 0.15 else "NON TENUE"}')
fw = sum(1 for s in seeds if T['FULL'].get(s, 0) > T['NO_GATE'].get(s, 1))
P(f'- C2 (S_FULL - S_NO_GATE = {S["FULL"] - S["NO_GATE"]:+.3f} >= +0,03 et FULL > NO_GATE sur {fw}/{n} graines) : {"TIENT" if S["FULL"] - S["NO_GATE"] >= 0.03 and fw >= need() else "NON TENUE"}')
# contrefactuels
cf = rows('ctrl_cf'+M+'_s*.csv')
P('\n## B1/B2 contrefactuels (TEST, type ALL ; moyenne sur graines)')
for a in arms:
    r = [x for x in cf if x['jeu'] == 'TEST' and x['type'] == 'ALL' and x['reseau'].startswith(a + '_s')]
    if r:
        m = lambda k: st.mean(f(x[k]) for x in r)
        P(f'- {a}: n_exigeants={f(r[0]["n_exigeants"]):.0f} differe={m("differe"):.3f} acc_but={m("acc_but"):.3f} acc_but2={m("acc_but2"):.3f} les_deux={m("les_deux"):.3f} | n_controle={f(r[0]["n_controle"]):.0f} stable={m("stable"):.3f}')
for kind in ('DROP', 'ADD'):
    for a in arms:
        r = [x for x in cf if x['jeu'] == 'TEST' and x['type'] == kind and x['reseau'].startswith(a + '_s')]
        if r:
            m = lambda k: st.mean(f(x[k]) for x in r)
            P(f'  - {kind} {a}: n_ex={f(r[0]["n_exigeants"]):.0f} differe={m("differe"):.3f} les_deux={m("les_deux"):.3f} stable={m("stable"):.3f}')
rt = rows('ctrl_retention'+M+'_s*.csv')
P('\n## B3 retention / hypotheses / gate (TEST)')
for a in ['GREEDY_LOCAL', 'SEARCH_B300'] + arms:
    r = [x for x in rt if x['agent'] == a or x['agent'].startswith(a + '_s')]
    if not r: continue
    tot = lambda k: sum(f(x[k]) for x in r)
    avant = tot('dejafait_avant') / max(1, tot('decisions_avant')); apres = tot('dejafait_apres') / max(1, tot('decisions_apres'))
    hv, hr = tot('hyp_verifiees'), tot('hyp_refutees')
    P(f'- {a}: ALREADY_DONE/decision avant={avant:.4f} apres={apres:.4f} ; abandons avant={tot("abandons_avant"):.0f} apres={tot("abandons_apres"):.0f} ; faits_perdus={tot("faits_perdus"):.0f} ; hyp VERIFIED={hv:.0f} REFUTED={hr:.0f} exactitude={(hv/(hv+hr) if hv+hr else float("nan")):.3f} ; maj_contexte={tot("maj_contexte"):.0f} ; limite_ressources={tot("limite_ressources") if "limite_ressources" in r[0] else "NA"}')
cp = rows('ctrl_cpu'+M+'_s*.csv')
P('\n## CPU (40 episodes TEST, 1 fil)')
for x in cp: P(f'- {x["agent"]}: {f(x["cpu_ms_par_episode"]):.2f} ms/episode ; evals/passes {f(x["evals_ou_passes_par_episode"]):.0f} ; succes {x["succes"]}/40')
open(os.path.join(R, 'summary'+M+'.md'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
