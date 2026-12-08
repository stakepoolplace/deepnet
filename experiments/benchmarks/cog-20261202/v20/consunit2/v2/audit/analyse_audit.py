#!/usr/bin/env python3
"""CONS-UNIT2 v2 — agrégation de l'audit post hoc des décisions (Seg10Audit, Seg10Audit2). Lecture seule des journaux."""
import re, glob, os, collections, statistics as st
D = os.path.dirname(os.path.abspath(__file__))
def kv(line):
    return dict(re.findall(r'(\w+)=([^\s|]+)', line))
def auc(pos, neg):
    if not pos or not neg: return float('nan')
    s = 0.0
    for a in pos:
        for b in neg: s += 1 if a > b else 0.5 if a == b else 0
    return s / (len(pos) * len(neg))
def f(x): return 'NA' if x != x else f'{x:.3f}'
out = []
P = lambda s='': out.append(s)
runs = sorted(glob.glob(os.path.join(D, 'audit_lex*_i*.log')))
P('# Agrégation audit CONS-UNIT2 v2 (post hoc)')
P('## Reproduction')
for r in runs:
    t = open(r).read(); m = re.search(r'REPRODUCTION (.*)', t); P(f'{os.path.basename(r)}: {m.group(1) if m else "ABSENT"}')
# ---------------- ronde 1 (commune) : unités
P('\n## Ronde 1 (état commun K2/K3, tous budgets) : décisions par unité')
cat_dec = collections.Counter(); rows = []
for r in runs:
    for line in open(r):
        if not line.startswith('UNITE K3_B300 k=1 '): continue
        d = kv(line); d['run'] = os.path.basename(r); rows.append(d)
        cat_dec[(d['cat'], d['decision'].split('+')[0])] += 1
cats = sorted({c for c, _ in cat_dec})
P('| catégorie | gardées | abandonnées |'); P('|---|---|---|')
for c in cats: P(f'| {c} | {cat_dec[(c,"GARDE")]} | {cat_dec[(c,"ABANDON")]} |')
# valides abandonnées : détail
P('\n### Unités valides (inventaire W″ ou paire de contexte) abandonnées en ronde 1')
P('| exécution | unité | catégorie | cohérence symbolique | exact. modèle | usage flux sans événement | taux d\'erreur détection | utilité |'); P('|---|---|---|---|---|---|---|---|')
nva = 0; nva_aucun = 0
for d in rows:
    if d['valide'] == 'true' and d['decision'].startswith('ABANDON'):
        nva += 1; nva_aucun += int(d['usage_aucun']) > 0
        P(f"| {d['run'][6:-4]} | {d['s']} | {d['cat']} | {d['coherence_sym']} | {d['exact_modele']} | {d['usage_aucun']} | {d['taux_erreur_detection']} | {d['utilite']} |")
P(f'\nTotal valides abandonnées ronde 1 : {nva} (dont utilisées dans des flux sans événement : {nva_aucun}) sur {sum(1 for d in rows if d["valide"]=="true")} valides actives.')
# incorrectes conservées : structurellement incohérentes (cohérence < 0.95, occ > 0) gardées
P('\n### Unités incohérentes (cohérence symbolique < 0,95, occ ≥ 3) conservées en ronde 1')
P('| exécution | unité | catégorie | cohérence | signalée | taux d\'erreur | utilité | décision |'); P('|---|---|---|---|---|---|---|---|')
ninc = nkept = 0
for d in rows:
    if int(d['occ']) >= 3 and float(d['coherence_sym']) < 0.95:
        ninc += 1
        if d['decision'].startswith('GARDE'):
            nkept += 1; P(f"| {d['run'][6:-4]} | {d['s']} | {d['cat']} | {d['coherence_sym']} | {d['signalee']} | {d['taux_erreur_detection']} | {d['utilite']} | {d['decision']} |")
P(f'\nIncohérentes : {ninc} ; conservées : {nkept}.')
# AUC poolées ronde 1
P('\n### Pouvoir discriminant (ronde 1, poolé sur 6 exécutions)')
def lab_struct(d): return float(d['coherence_sym']) < 0.95 and int(d['occ']) >= 3
sel = [d for d in rows if int(d['occ']) >= 3]
pos = [float(d['taux_erreur_detection']) for d in sel if lab_struct(d)]; neg = [float(d['taux_erreur_detection']) for d in sel if not lab_struct(d)]
P(f'- détection (taux d\'erreur) → unité incohérente : AUC {f(auc(pos,neg))} (n+ {len(pos)}, n− {len(neg)})')
labm = lambda d: float(d['exact_modele']) < 0.95
pos = [float(d['taux_erreur_detection']) for d in sel if labm(d)]; neg = [float(d['taux_erreur_detection']) for d in sel if not labm(d)]
P(f'- détection (taux d\'erreur) → unité mal prédite par le modèle (exact. < 0,95) : AUC {f(auc(pos,neg))} (n+ {len(pos)}, n− {len(neg)})')
pos = [-float(d['utilite']) for d in sel if lab_struct(d)]; neg = [-float(d['utilite']) for d in sel if not lab_struct(d)]
P(f'- −utilité → unité incohérente : AUC {f(auc(pos,neg))} (n+ {len(pos)}, n− {len(neg)})')
pos = [-float(d['utilite']) for d in rows if d['valide'] == 'false']; neg = [-float(d['utilite']) for d in rows if d['valide'] == 'true']
P(f'- −utilité → unité hors inventaire W″ (toutes) : AUC {f(auc(pos,neg))} (n+ {len(pos)}, n− {len(neg)})')
fl = [d for d in sel if d['signalee'].startswith('true')]
pos = [-float(d['utilite']) for d in fl if lab_struct(d)]; neg = [-float(d['utilite']) for d in fl if not lab_struct(d)]
P(f'- −utilité → incohérente, parmi les unités signalées (ensemble réellement soumis à l\'abandon) : AUC {f(auc(pos,neg))} (n+ {len(pos)}, n− {len(neg)})')
neg_valid_util = [float(d['utilite']) for d in rows if d['valide'] == 'true' and float(d['coherence_sym']) >= 0.95 and int(d['occ']) >= 3]
P(f'- unités valides et cohérentes : utilité ≤ 0 dans {sum(u <= 0 for u in neg_valid_util)}/{len(neg_valid_util)} cas (médiane {f(st.median(neg_valid_util))})')
# AUC par ronde (lignes AUC)
P('\n### AUC enregistrées par ronde (médiane [min ; max] sur 6 exécutions × K2/K3)')
aucs = collections.defaultdict(list)
for r in runs:
    for line in open(r):
        m = re.match(r'AUC crit=(\S+) ronde=(\d) auc=(\S+)', line)
        if m and m.group(3) != 'NaN': aucs[(m.group(1), m.group(2))].append(float(m.group(3)))
for k in sorted(aucs): v = aucs[k]; P(f'- {k[0]} ronde {k[1]} : {f(st.median(v))} [{f(min(v))} ; {f(max(v))}] (n={len(v)})')
# attribution
P('\n### Attribution des erreurs (ronde 1)')
for r in runs:
    for line in open(r):
        if line.startswith('ATTRIBUTION K3_B300 k=1'): P(f'- {os.path.basename(r)[6:-4]} : {line.split("k=1 ")[1].strip()}')
# exactitude aucun avant/après révision
P('\n### Exactitude sur flux sans événement : avant → après révision de ronde 1 (sans adaptation)')
for r in runs:
    for line in open(r):
        if line.startswith('RONDE K3_B300 k=1'): m = re.search(r'avant=(\S+) apres_revision\(sans adaptation\)=(\S+)', line); P(f'- {os.path.basename(r)[6:-4]} : {m.group(1)} → {m.group(2)}')
# fusions/subdivisions nécessaires
P('\n### Fusions nécessaires (après abandon, toutes rondes rejouées)')
fz = collections.Counter()
for r in runs:
    for line in open(r):
        if line.startswith('FUSION_NECESSAIRE'):
            d = kv(line); fz[(d['type'], 'candidate' if d['parmi_candidates'] == 'true' else 'absente', 'b_actif' if d['b_actif'] == 'true' else 'b_abandonne', 'fusionnee' if d['fusionnee'] == 'true' else 'non')] += 1
for k, v in sorted(fz.items()): P(f'- {k}: {v}')
P('\n### Subdivisions nécessaires (parents de a/b)')
sz = collections.Counter()
for r in runs:
    for line in open(r):
        if line.startswith('SUBDIVISION_NECESSAIRE'):
            d = kv(line); typ = re.search(r'\((a|b)\)', line).group(1)
            sz[(typ, 'abandonne' if d['abandonne_avant_subdivision'] == 'true' else 'actif', 'signale' if d['signale'] == 'true' else 'non_signale', 'incoh>0' if d['incoherence'] not in ('NA',) and not d['incoherence'].startswith('0/') else 'incoh=0/NA', 'subdivise' if d['subdivise'] == 'true' else 'non')] += 1
for k, v in sorted(sz.items()): P(f'- {k}: {v}')
# oracle op appliquée
P('\n## (b) Opération correcte appliquée (sans mécanisme) : le critère la juge-t-il meilleure ?')
P('| exécution | op | Δperte val. immédiate | Δperte val. après 100 maj. | utilité ajoutées immédiate (≤0) | après 100 maj. (≤0) | exact. type immédiate sans/avec | après 100 maj. sans/avec |'); P('|---|---|---|---|---|---|---|---|')
agg = collections.defaultdict(list)
for r in runs:
    ops = {}
    for line in open(r):
        if line.startswith('ORACLE_OP'):
            d = kv(line); ops[(d['op'], d['applique'])] = d
    for op in ['a_N1N2', 'b_B1B2', 'c_F0', 'c_F1', 'd_paires']:
        a0, a1 = ops.get((op, 'false')), ops.get((op, 'true'))
        if not a0 or not a1: continue
        L1 = [l for l in open(r) if l.startswith(f'ORACLE_OP op={op} applique=true')][0]; L0 = [l for l in open(r) if l.startswith(f'ORACLE_OP op={op} applique=false')][0]
        pl = lambda L: re.search(r'perte_val avant_op=(\S+) immediate=(\S+) apres_100maj=(\S+)', L)
        p0, p1 = pl(L0), pl(L1); dl_i = float(p1.group(2)) - float(p0.group(2)); dl_a = float(p1.group(3)) - float(p0.group(3))
        ui = re.search(r'utilite_moyenne_ajoutees immediate=(\S+) ajoutees_utilite<=0 immediate=(\d+) apres_100maj=(\d+)', L1); n_add = int(re.search(r'unites_ajoutees=(\d+)', L1).group(1))
        e0 = re.search(r'exactitude_type immediate=(\S+) apres_100maj=(\S+)', L0); e1 = re.search(r'exactitude_type immediate=(\S+) apres_100maj=(\S+)', L1)
        agg[op].append((dl_i, dl_a, int(ui.group(2)), int(ui.group(3)), n_add, float(e1.group(2)) - float(e0.group(2))))
        P(f'| {os.path.basename(r)[6:-4]} | {op} | {dl_i:+.3f} | {dl_a:+.3f} | {ui.group(1)} ({ui.group(2)}/{n_add}) | ({ui.group(3)}/{n_add}) | {e0.group(1)}/{e1.group(1)} | {e0.group(2)}/{e1.group(2)} |')
P('\nRésumé par opération (moyennes sur 6 exécutions) :')
for op, v in agg.items():
    P(f'- {op} : Δperte immédiate {st.mean(x[0] for x in v):+.3f} ; Δperte après 100 maj. {st.mean(x[1] for x in v):+.3f} ; unités ajoutées d\'utilité ≤ 0 immédiatement {sum(x[2] for x in v)}/{sum(x[4] for x in v)}, après 100 maj. {sum(x[3] for x in v)}/{sum(x[4] for x in v)} ; Δexactitude type après 100 maj. {st.mean(x[5] for x in v):+.3f} (>0 dans {sum(x[5] > 0 for x in v)}/{len(v)})')
# ---------------- audit2
r2 = sorted(glob.glob(os.path.join(D, 'audit2_lex*_i*.log')))
if r2:
    P('\n## Complément (Seg10Audit2)')
    P('\n### (A) Décomposition de l\'utilité des unités valides abandonnables (signalées) en ronde 1')
    P('| exécution | unité | catégorie | utilité | sans évt, cohérente | sans évt, incohérente | évt, cohérente | évt, incohérente |'); P('|---|---|---|---|---|---|---|---|')
    tot = collections.defaultdict(float); nn = 0
    for r in r2:
        for line in open(r):
            if line.startswith('PERTE_VAL_RONDE1'): P(f'- {os.path.basename(r)[7:-4]} : {line.strip()}')
    for r in r2:
        for line in open(r):
            if line.startswith('UTILITE_DECOMP') and 'signalee=true' in line and 'cat=INVALIDE' not in line:
                d = kv(line); P(f"| {os.path.basename(r)[7:-4]} | {d['s']} | {d['cat']} | {d['utilite']} | {d['sans_evt_coh']} | {d['sans_evt_incoh']} | {d['evt_coh']} | {d['evt_incoh']} |")
                for k in ['sans_evt_coh', 'sans_evt_incoh', 'evt_coh', 'evt_incoh']: tot[k] += float(d[k])
                nn += 1
    P(f'\nSommes sur {nn} unités valides signalées : ' + ', '.join(f'{k} {v:+.3f}' for k, v in tot.items()))
    # toutes les unités valides cohérentes
    tot2 = collections.defaultdict(float); n2 = 0
    for r in r2:
        for line in open(r):
            if line.startswith('UTILITE_DECOMP') and ('cat=STABLE' in line):
                d = kv(line); n2 += 1
                for k in ['sans_evt_coh', 'sans_evt_incoh', 'evt_coh', 'evt_incoh']: tot2[k] += float(d[k])
    P(f'Sommes sur {n2} unités STABLES (motifs non affectés) : ' + ', '.join(f'{k} {v:+.3f}' for k, v in tot2.items()))
    P('\n### (B) Paires nécessaires AVANT abandon (comptes sur les mêmes 300 flux)')
    for r in r2:
        for line in open(r):
            if line.startswith('PAIRES_AVANT_ABANDON') or line.startswith('PAIRE_NECESSAIRE_AVANT_ABANDON'): P(f'- {os.path.basename(r)[7:-4]} : {line.strip()}')
    P('\n### Fusions éligibles les plus fréquentes (top 8, avant abandon)')
    for r in r2:
        for line in open(r):
            if line.startswith('FUSION_ELIGIBLE_TOP'): P(f'- {os.path.basename(r)[7:-4]} : {line.strip()}')
    P('\n### (C) Révision sans abandon')
    for r in r2:
        for line in open(r):
            if line.startswith('REVISION_SANS_ABANDON') or line.startswith('CREE_SANS_ABANDON'): P(f'- {os.path.basename(r)[7:-4]} : {line.strip()}')
    P('\n### (D) Oracle de proposition sous le mécanisme (B = 300)')
    for r in r2:
        for line in open(r):
            if line.startswith('ORACLE_PROPOSITION'): P(f'- {os.path.basename(r)[7:-4]} : {line.strip()}')
    for r in r2:
        if 'Exception' in open(r).read(): P(f'EXCEPTION dans {r}')
open(os.path.join(D, 'analyse_audit.txt'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
