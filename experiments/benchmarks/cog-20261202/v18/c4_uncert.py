"""v18 C4 / §10 : analyse de la représentation de plusieurs hypothèses compatibles (diagnostic, sans expérience d'exploration). Mondes minimaux de C3 (phase 1 : forme, couleur et position corrélées) :
combien d'hypothèses d'extension identique sur les données existent dans l'espace du moteur, combien le moteur en conserve (une par extension), et leurs prédictions diffèrent-elles sur des événements dissociants ?"""
import sys, os, collections, json
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "v17", "lang"))
import numpy as np
import world, lang, langbench as B, c3_dissoc
from lang import Hyp, mdl_of
res = []
for seed in range(1, 13):
    w1 = c3_dissoc.build(seed, True); tr1 = c3_dissoc.stream(w1, 150, 11); w2 = c3_dissoc.build(seed, False); te = c3_dissoc.stream(w2, 300, 12, {e["_k"] for e in tr1})
    ds = lang.Dataset(tr1, "L1"); ds.build(); dte = lang.Dataset(te, "L1"); dte.build(); by = {l["name"]: l for l in ds.lits}; fam = {"shp": "forme", "shpn": "forme", "shpr": "forme", "col": "couleur", "x": "position"}
    hs = {}
    for a in ("shp", "shpn", "shpr", "col", "x"):
        if ("eq", a, a) in by:
            b, p, bd = mdl_of(ds, [by[("eq", a, a)]]); hs[a] = (b, bd, p)
    ext = collections.defaultdict(list)
    for a, (b, bd, p) in hs.items(): ext[bd.tobytes()].append((a, round(b, 1), p[True] > p[False] + .05))
    top = min(hs, key=lambda a: hs[a][0]); grp = [g for g in ext.values() if any(a == top for a, _, _ in g)][0]
    # prédictions des hypothèses de l'ensemble sur le monde dissocié
    preds = {}
    for a, _, _ in grp:
        if ("eq", a, a) in {l["name"] for l in dte.lits}: preds[a] = lang.body_true(dte, [{l["name"]: l for l in dte.lits}[("eq", a, a)]])
    disagree = float(np.mean([len({bool(preds[a][i]) for a in preds}) > 1 for i in range(dte.N) if dte.xvalid[i]])) if len(preds) > 1 else 0.0
    res.append({"seed": seed, "familles_compatibles": sorted({fam[a] for a, _, _ in grp}), "n_extension_identique": len(grp), "retenues_par_le_moteur": 1, "desaccord_sur_test_dissocie": disagree})
json.dump(res, open("c4-uncert.json", "w"))
print("hypothèses d'extension identique à la gagnante sur les données de phase 1 : moyenne %.1f ; familles compatibles moyennes %.1f ; conservées par le moteur : 1 (une par extension) ; part des événements dissociés où leurs prédictions divergent : %.2f" % (np.mean([r["n_extension_identique"] for r in res]), np.mean([len(r["familles_compatibles"]) for r in res]), np.mean([r["desaccord_sur_test_dissocie"] for r in res])))
