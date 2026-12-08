"""Analyse préenregistrée de DEV-01 (unité = graine ; IC95 % bootstrap 10 000, graine 1901). Usage : python3 dev_analyze.py results-dev01.jsonl"""
import json, sys, numpy as np, warnings; warnings.filterwarnings("ignore")
rng = np.random.default_rng(1901); R = [json.loads(l) for l in open(sys.argv[1])]; R = [r for r in R if "ERR" not in r]; n = len(R); out = {}
def ci(x):
    x = np.array([v for v in x if v == v], float)
    if not len(x): return (float("nan"),) * 3
    m = [rng.choice(x, len(x)).mean() for _ in range(10000)]; return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
f = lambda t: "%.3f [%.3f ; %.3f]" % t
def first(p, i=1, th=.7, cens=12000):
    for t in p:
        if t[i] >= th: return t[0]
    return cens
def crit(nm, val, ok): out[nm] = bool(ok); print("   -> %-66s %s" % (nm, "OK" if ok else "NON"))
KS = ("A", "B", "C", "D", "P", "Cnolib", "Crand")
print("graines :", n)
print("\n== Validité des instruments (plafond P et bases A/B) :")
pm = ci([float(first(r["P"]["p2"]) < 12000) for r in R]); crit("P maîtrise lit (W2) dans ≥ 0,90 des graines", f(pm), pm[0] >= .9)
print("   sonde lit W2 finale : " + " ; ".join("%s %s" % (k, f(ci([r[k]["p2"][-1][1] for r in R]))) for k in KS))
print("\n== H1 DEV-01a — découverte d'effets contrôlables (fin de W1, statistiques propres de chaque agent ; pooled) :")
for k in ("A", "B", "C", "D"):
    tp = sum(r[k]["cls1"]["tp"] for r in R); fn = sum(r[k]["cls1"]["fn"] for r in R); fp = sum(r[k]["cls1"]["fp"] for r in R); tn = sum(r[k]["cls1"]["tn"] for r in R)
    print("   %s : rappel %.2f (tp %d, fn %d) ; faux contrôlables sur spontanés %.2f (fp %d, tn %d)" % (k, tp / max(1, tp + fn), tp, fn, fp / max(1, fp + tn), fp, tn))
tp = sum(r["C"]["cls1"]["tp"] for r in R); fn = sum(r["C"]["cls1"]["fn"] for r in R); fp = sum(r["C"]["cls1"]["fp"] for r in R); tn = sum(r["C"]["cls1"]["tn"] for r in R)
crit("H1 rappel C ≥ 0,75 et faux contrôlables ≤ 0,20", "%.2f / %.2f" % (tp / max(1, tp + fn), fp / max(1, fp + tn)), tp / max(1, tp + fn) >= .75 and fp / max(1, fp + tn) <= .2)
print("\n== H2 DEV-01b — reproduction volontaire (fin de W1) :")
def has(r, k, ev): return any(len(a) > 2 and a[2] == ev for a in r[k].get("acq1", []))
reach = ci([float(any(a[0] == "REACH" for a in r["C"]["acq1"])) for r in R]); grasp = ci([float(has(r, "C", "grip")) for r in R]); lit = ci([float(has(r, "C", "lit")) for r in R])
print("   C : REACH acquis %s ; GRASP (grip) %s ; LIGHT (lit) %s" % (f(reach), f(grasp), f(lit)))
print("   D : REACH %s ; GRASP %s ; LIGHT %s" % (f(ci([float(any(a[0] == "REACH" for a in r["D"]["acq1"])) for r in R])), f(ci([float(has(r, "D", "grip")) for r in R])), f(ci([float(has(r, "D", "lit")) for r in R]))))
pl = {k: ci([r[k]["p1"][-1][1] for r in R]) for k in ("A", "B", "C", "D", "P")}; print("   sonde lit W1 finale : " + " ; ".join("%s %s" % (k, f(v)) for k, v in pl.items()))
crit("H2 C : REACH ≥ 0,75 et GRASP ≥ 0,75 des graines ; sonde lit ≥ 0,5 en moyenne", "%s / %s / %s" % (f(reach), f(grasp), f(pl["C"])), reach[0] >= .75 and grasp[0] >= .75 and pl["C"][0] >= .5)
crit("H2 A, B : sonde lit moyenne ≤ 0,20", "%.3f / %.3f" % (pl["A"][0], pl["B"][0]), pl["A"][0] <= .2 and pl["B"][0] <= .2)
print("\n== H3 DEV-01c — réutilisation (W2, but : allumer un plot ; formes nouvelles ; maîtrise = sonde ≥ 0,7 ; censure à 12 000) :")
M = {k: [first(r[k]["p2"]) for r in R] for k in KS}
for k in KS: print("   %-7s maîtrisé %s ; coût médian %.0f (censuré à 12000) ; sonde finale %s ; sonde « ouvrir » finale %s" % (k, f(ci([float(v < 12000) for v in M[k]])), np.median(M[k]), f(ci([r[k]["p2"][-1][1] for r in R])), f(ci([r[k]["p2"][-1][2] for r in R]))))
def paired(a, b): return ci([float(x < 12000) - float(y < 12000) for x, y in zip(M[a], M[b])])
for a, b in (("C", "Cnolib"), ("C", "Crand"), ("C", "B"), ("C", "A"), ("D", "C"), ("D", "Cnolib")): print("   %s − %s (fraction maîtrisée) : %s ; coût médian apparié %+.0f" % (a, b, f(paired(a, b)), np.median([x - y for x, y in zip(M[a], M[b])])))
d1, d2 = paired("C", "Cnolib"), paired("C", "Crand"); r1 = np.median(M["C"]) / max(1, np.median(M["Cnolib"])); r2 = np.median(M["C"]) / max(1, np.median(M["Crand"]))
crit("H3 C − Cnolib ≥ +0,20 (IC > 0) et coût médian C ≤ 0,6 × Cnolib", "%s ; ratio %.2f" % (f(d1), r1), d1[0] >= .2 and d1[1] > 0 and r1 <= .6)
crit("H3 C − Crand ≥ +0,20 (IC > 0) et coût médian C ≤ 0,6 × Crand", "%s ; ratio %.2f" % (f(d2), r2), d2[0] >= .2 and d2[1] > 0 and r2 <= .6)
d3 = paired("C", "B"); crit("H3 C − B ≥ +0,30 (IC > 0) (compétence ≠ mémoire)", f(d3), d3[0] >= .3 and d3[1] > 0)
print("\n== Exploratoire : D (progrès d'apprentissage) − C : %s (aucun seuil)" % f(paired("D", "C")))
print("\n== Calcul : secondes W1/W2 moyennes (C) : %.1f / %.1f" % (np.mean([r["C"]["secs1"] for r in R]), np.mean([r["C"]["secs2"] for r in R])))
print("\nDEV-01 : instruments valides =", out.get("P maîtrise lit (W2) dans ≥ 0,90 des graines"), "| H1 =", out.get("H1 rappel C ≥ 0,75 et faux contrôlables ≤ 0,20"), "| H2 =", all(v for k, v in out.items() if k.startswith("H2")), "| H3 =", all(v for k, v in out.items() if k.startswith("H3")))
