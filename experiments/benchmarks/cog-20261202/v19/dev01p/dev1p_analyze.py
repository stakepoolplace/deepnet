"""Analyse préenregistrée de DEV-01′ (unité = graine ; IC95 % bootstrap 10 000, graine 1902). Usage : python3 dev1p_analyze.py results.jsonl"""
import json, sys, numpy as np, warnings; warnings.filterwarnings("ignore")
rng = np.random.default_rng(1902); R = [json.loads(l) for l in open(sys.argv[1])]; R = [r for r in R if "ERR" not in r]; n = len(R); out = {}
def ci(x):
    x = np.array([v for v in x if v == v], float)
    if not len(x): return (float("nan"),) * 3
    m = [rng.choice(x, len(x)).mean() for _ in range(10000)]; return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
f = lambda t: "%.3f [%.3f ; %.3f]" % t
def first(p, i=1, th=.7, c=8000):
    for t in p:
        if t[i] >= th: return t[0]
    return c
def crit(nm, val, ok): out[nm] = bool(ok); print("   -> %-72s %s" % (nm, "OK" if ok else "NON"))
KS = ("A1", "B1", "Rand", "C1", "D1", "E1", "P"); M = {k: [first(r[k]["p2"]) for r in R] for k in KS}; HAS = [r["avail"]["lit"] for r in R]
print("graines :", n, "| compétence d'allumage acquise en W1 :", f(ci([float(h) for h in HAS])), "| REACH :", f(ci([float(r["avail"]["reach"]) for r in R])), "| saisie :", f(ci([float(r["avail"]["grip"]) for r in R])), "| sonde lit W1 :", f(ci([r["p1"] for r in R])))
print("\n== Disponibilité (§11) : emplacements de la compétence d'allumage :", [r["avail"]["lit_nslots"] for r in R if r["avail"]["lit"]])
print("\n== Validité : P maîtrise dans ≥ 0,90 :", f(ci([float(v < 8000) for v in M["P"]])))
crit("Validité P ≥ 0,90", "", ci([float(v < 8000) for v in M["P"]])[0] >= .9)
print("\n== W2 (but : allumer un plot, formes nouvelles ; maîtrise = sonde ≥ 0,7 ; censure 8 000) — toutes les graines | graines avec compétence d'allumage :")
for k in KS:
    sub = [v for v, h in zip(M[k], HAS) if h]
    print("   %-5s maîtrisé %s | cond. %s | coût médian %.0f | cond. %.0f | sonde finale %s | ouvrir %s" % (k, f(ci([float(v < 8000) for v in M[k]])), f(ci([float(v < 8000) for v in sub])), np.median(M[k]), np.median(sub), f(ci([r[k]["p2"][-1][1] for r in R])), f(ci([r[k]["p2"][-1][2] for r in R]))))
def d(a, b, mask=None):
    return ci([float(x < 8000) - float(y < 8000) for x, y, h in zip(M[a], M[b], HAS) if mask is None or h == mask])
def ratio(a, b, mask=None):
    xa = [x for x, h in zip(M[a], HAS) if mask is None or h == mask]; xb = [y for y, h in zip(M[b], HAS) if mask is None or h == mask]; return np.median(xa) / max(1, np.median(xb))
print("\n== Différences appariées (fraction maîtrisée) :")
for a, b in (("A1", "B1"), ("C1", "A1"), ("D1", "A1"), ("E1", "A1"), ("C1", "B1"), ("E1", "B1"), ("C1", "Rand"), ("E1", "Rand"), ("E1", "C1")): print("   %s − %s : %s ; rapport des coûts médians %.2f" % (a, b, f(d(a, b)), ratio(a, b)))
for A, name in (("C1", "PRIMAIRE (sélection contextuelle)"), ("E1", "SECONDAIRE (sélection + adaptation)")):
    print("\n== %s : %s" % (name, A))
    x = d(A, "B1"); r_ = ratio(A, "B1"); crit("%s P1 %s − B1 ≥ +0,15 (IC>0) et coût médian ≤ 0,6 × B1" % (A, A), "%s ; ratio %.2f" % (f(x), r_), x[0] >= .15 and x[1] > 0 and r_ <= .6)
    x = d(A, "Rand"); r_ = ratio(A, "Rand"); crit("%s P2 %s − Rand ≥ +0,15 (IC>0) et coût médian ≤ 0,6 × Rand" % (A, A), "%s ; ratio %.2f" % (f(x), r_), x[0] >= .15 and x[1] > 0 and r_ <= .6)
    x = d(A, "B1", True); r_ = ratio(A, "B1", True); crit("%s P3 (conditionnel : compétence d'allumage acquise) %s − B1 ≥ +0,20 (IC>0) et coût ≤ 0,6 × B1" % (A, A), "%s ; ratio %.2f ; n=%d" % (f(x), r_, sum(HAS)), x[0] >= .2 and x[1] > 0 and r_ <= .6)
    x = d(A, "B1"); crit("%s P4 non-infériorité : %s − B1 ≥ −0,05 (borne basse ≥ −0,15)" % (A, A), f(x), x[0] >= -.05 and x[1] >= -.15)
    pa = [r[A]["p1_after"] / max(1e-9, r["p1"]) for r in R if r["avail"]["lit"] and r["p1"] > 0 and r[A]["p1_after"] is not None]; crit("%s P5 conservation : sonde W1 après W2 ≥ 0,8 × avant" % A, "%.2f (n=%d)" % (np.mean(pa), len(pa)), np.mean(pa) >= .8)
x1 = d("C1", "A1"); x2 = d("D1", "A1"); crit("P6a effet de la sélection contextuelle : C1 − A1 ≥ +0,15 (IC>0)", f(x1), x1[0] >= .15 and x1[1] > 0); crit("P6b effet de l'adaptation : D1 − A1 ≥ +0,15 (IC>0)", f(x2), x2[0] >= .15 and x2[1] > 0)
print("\n== §12 progression : types d'effets contrôlables détectés en W2 (tp moyen) : " + " ; ".join("%s %.1f" % (k, np.mean([r[k]["cls2"]["tp"] for r in R])) for k in KS) + " | ouvrir (sonde finale) : " + " ; ".join("%s %.2f" % (k, np.mean([r[k]["p2"][-1][2] for r in R])) for k in KS))
print("== Première exécution de l'instance correcte (instrument) : " + " ; ".join("%s médiane %s" % (k, np.median([r[k]["first_correct"] for r in R if r[k]["first_correct"] is not None] or [np.nan])) for k in ("A1", "C1", "D1", "E1")))
print("== Calcul (s) : " + " ; ".join("%s %.1f" % (k, np.mean([r[k]["secs2"] for r in R])) for k in KS))
prim = [k for k in out if k.startswith("C1 P")]; print("\nDEV-01′ PRIMAIRE (C1 P1–P5) :", all(out[k] for k in prim), "| SECONDAIRE (E1 P1–P5) :", all(out[k] for k in out if k.startswith("E1 P")))
