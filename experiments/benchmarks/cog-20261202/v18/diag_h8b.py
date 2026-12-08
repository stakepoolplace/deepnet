"""DIAGNOSTIC POST-HOC (non préenregistré) : le critère H8 de C2 (signature complète des littéraux L1) est non discriminant car les constantes de position rendent presque tout événement unique.
Variante restreinte : signature sans littéraux de position (x, y) ni constantes de coordonnées ; la fraction d'événements de la tranche dans des groupes non séparables est un indicateur de l'insuffisance du langage SANS positions."""
import sys, os, json, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, c2lib, lang
from c2_run import load, prep_env
from c2_gen import EXU
def posfree(name):
    k = name[0]
    if k in ("cX", "cY", "tX", "tY"): return name[1] not in ("x", "y")
    if k == "eq": return name[1] not in ("x", "y") and name[2] not in ("x", "y")
    if k in ("neq", "lt"): return name[1] not in ("x", "y")
    if k in ("regEq",): return False
    return True
res = []
for e in EXU:
    d = load(e); ls, env, sets = prep_env(e, d); tr, te = sets[11]
    full = [dict(x["P1"]) for x in tr[:400]] + [dict(x["P1"], life=x["P1"]["life"] + 100000) for x in te]; ds = lang.Dataset(full, "L1"); ds.build(); n0 = 400
    idx = [i for i in range(n0, len(full)) if ds.xvalid[i] and te[i - n0]["truth"]["gate"]]
    lits = [l for l in ds.lits if posfree(l["name"])]; xl = [l for l in lits if not l["y"]]; yl = [l for l in lits if l["y"]]
    X = np.stack([np.asarray(l["arr"])[:, 0] for l in xl], 1); Y = np.stack([np.asarray(l["arr"]) for l in yl], 2)
    sg = collections.defaultdict(list)
    for i in idx: sg[(X[i].tobytes(), frozenset(Y[i, j].tobytes() for j in range(ds.M) if ds.notself[i, j]))].append(i)
    mixed = [v for v in sg.values() if len({bool(ds.y[i]) for i in v}) > 1]; frac = sum(len(v) for v in mixed) / max(1, len(idx))
    # taux d'erreur minimal d'une règle de ces littéraux = fraction minoritaire dans les groupes (borne inférieure d'erreur de toute règle sans positions)
    err = sum(min(sum(ds.y[i] for i in v), len(v) - sum(ds.y[i] for i in v)) for v in sg.values()) / max(1, len(idx))
    res.append((e, len(idx), len(lits), round(frac, 3), round(err, 3))); print(e, "tranche", len(idx), "littéraux sans position", len(lits), "| non séparable %.3f | erreur minimale de toute règle %.3f" % (frac, err), flush=True)
print("médiane non séparable %.3f ; médiane erreur minimale %.3f ; environnements avec erreur minimale > 0,05 : %d/%d" % (np.median([r[3] for r in res]), np.median([r[4] for r in res]), sum(1 for r in res if r[4] > .05), len(res)))
