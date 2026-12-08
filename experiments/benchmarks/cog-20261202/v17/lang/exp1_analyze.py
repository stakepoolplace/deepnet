"""Analyse préenregistrée de l'expérience 1 (E1..E6, PREREGISTRATION_V17.md §5). Unité = environnement ; IC95 % bootstrap 10 000 sur les environnements."""
import json, sys, collections
import numpy as np
rng = np.random.default_rng(17)
rows = [json.loads(l) for l in open("results-exp1.jsonl")]

def agg(cond, N, key="Q", pred=lambda r: True):
    d = collections.defaultdict(list)
    for r in rows:
        if r["cond"] == cond and r["N"] == N and pred(r) and key in r and r[key] == r[key]: d[r["env"]].append(r[key])
    return {e: float(np.mean(v)) for e, v in d.items()}

def ci(x, B=10000):
    x = np.array(x);
    if len(x) == 0: return float("nan"), float("nan"), float("nan")
    m = [rng.choice(x, len(x)).mean() for _ in range(B)]; return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

fam = {r["env"]: r["fam"] for r in rows}; succ = {r["env"]: r["succ"] for r in rows}
S0 = [e for e in fam if fam[e] in ("EXCH", "UNLOCK2") and succ[e] == 0]; SC = [e for e in fam if fam[e] in ("EXCH", "UNLOCK2") and succ[e] not in (0, None)]; SQ = [e for e in fam if fam[e] == "SEQ"]
print("environnements : EXCH/UNLOCK2 succ=0 :", len(S0), "| succ≠0 :", len(SC), "| SEQ :", len(SQ))
print("succ par env :", {e: succ[e] for e in sorted(fam)})
tab = {}
for c, N in (("L0", 900), ("L0i", 900), ("L1r", 900), ("L1", 900), ("L1C", 900), ("L1W", 900), ("L1Cx", 900), ("L0", 100), ("L0i", 100), ("L1r", 100), ("L1", 100), ("L1C", 100), ("L1W", 100), ("L1Cx", 100), ("O0", 2700), ("O1", 2700)):
    tab[(c, N)] = agg(c, N)
print("\nQ moyen (précision équilibrée sur la tranche) par famille :")
for (c, N), d in tab.items():
    print("  %-5s N=%-5d" % (c, N), " ".join("%s %.2f (n=%d)" % (f, np.mean([d[e] for e in d if fam[e] == f]) if any(fam[e] == f for e in d) else float("nan"), sum(1 for e in d if fam[e] == f)) for f in ("EXCH", "UNLOCK2", "SEQ")))
def frac(cond, N, envs, thr, above=True):
    d = tab[(cond, N)]; v = [d[e] for e in envs if e in d]
    return (np.mean([x >= thr if above else x < thr for x in v]) if v else float("nan")), len(v)
f1, n1 = frac("O1", 2700, S0, 0.90); f0, n0 = frac("O0", 2700, S0, 0.70, False); fs, ns = frac("O1", 2700, SQ, 0.90, False)
print("\nE1 : Q(O1)≥0,90 : %.2f (n=%d) [seuil 0,70] ; Q(O0)<0,70 : %.2f (n=%d) [seuil 0,70] ; SEQ Q(O1)<0,90 : %.2f (n=%d) [seuil 0,80] -> %s" % (f1, n1, f0, n0, fs, ns, "CONFIRMEE" if f1 >= .7 and f0 >= .7 and fs >= .8 else "REFUTEE"))
f2, n2 = frac("L1", 900, S0, 0.85); d = [tab[("L1", 900)][e] - tab[("L0", 900)][e] for e in S0 if e in tab[("L1", 900)] and e in tab[("L0", 900)]]; m, lo, hi = ci(d)
print("E2 : Q(L1,900)≥0,85 : %.2f (n=%d) [seuil 0,50] ; L1−L0 = %.3f [%.3f ; %.3f] [seuil 0,20, IC>0] -> %s" % (f2, n2, m, lo, hi, "CONFIRMEE" if f2 >= .5 and m >= .2 and lo > 0 else "REFUTEE"))
allenv = [e for e in fam]
ok3 = True
for other in ("L0i", "L1r"):
    d = [tab[("L1", 900)][e] - tab[(other, 900)][e] for e in allenv if e in tab[("L1", 900)] and e in tab[(other, 900)]]; m, lo, hi = ci(d); print("E3 : L1 − %s = %.3f [%.3f ; %.3f]" % (other, m, lo, hi)); ok3 &= lo > 0
print("E3 ->", "CONFIRMEE" if ok3 else "REFUTEE")
def diff(a, b, N, envs):
    return [tab[(a, N)][e] - tab[(b, N)][e] for e in envs if e in tab[(a, N)] and e in tab[(b, N)]]
m1, l1, h1 = ci(diff("L1C", "L1", 100, allenv)); m2, l2, h2 = ci(diff("L1C", "L1W", 100, allenv)); m3, l3, h3 = ci(diff("L1Cx", "L1", 100, allenv))
print("E4 : L1C−L1 = %.3f [%.3f ; %.3f] ; L1C−L1W = %.3f [%.3f ; %.3f] ; L1Cx−L1 = %.3f [%.3f ; %.3f] -> %s" % (m1, l1, h1, m2, l2, h2, m3, l3, h3, "CONFIRMEE" if m1 >= .10 and l1 > 0 and m2 >= .05 and l2 > 0 and m3 <= .03 else "REFUTEE"))
m5, l5, h5 = ci(diff("O1", "L1", 2700, S0) if False else [tab[("O1", 2700)][e] - tab[("L1", 900)][e] for e in S0 if e in tab[("O1", 2700)] and e in tab[("L1", 900)]])
print("E5 : Q(O1) − Q(L1,900) = %.3f [%.3f ; %.3f] -> %s" % (m5, l5, h5, "déficit D2 (induction/données)" if (f1 >= .7 and m5 > .10) else "pas de déficit D2 déclaré"))
def brier(cond, N, envs):
    d = agg(cond, N, "brier"); return {e: d[e] for e in envs if e in d}
b1 = brier("L1", 900, SC); b0 = brier("L0", 900, SC); dd = [b1[e] - b0[e] for e in b1 if e in b0]; m6, l6, h6 = ci(dd)
print("E6 : succ≠0 (n=%d) Brier(L1) − Brier(L0) = %.3f [%.3f ; %.3f] [seuil ≤ +0,02] -> %s" % (len(dd), m6, l6, h6, "CONFIRMEE" if dd and m6 <= .02 else "REFUTEE"))
# reproductibilité N=100
gaps = []
for e in allenv:
    v = [r["Q"] for r in rows if r["env"] == e and r["cond"] == "L1" and r["N"] == 100 and "Q" in r]
    if len(v) == 2: gaps.append(abs(v[0] - v[1]))
print("reproductibilité (L1, N=100) : écart > 0,15 dans %.0f %% des environnements (critère d'échec si > 30 %%)" % (100 * np.mean([g > .15 for g in gaps]) if gaps else float("nan")))
print("\nenvironnements sans tranche définie (positifs ou négatifs absents) :", sorted({r["env"] for r in rows if "Q" not in r}))
print("\ncomplexité et calcul (L1, N=900) : bits moyens %.0f ; littéraux %.1f ; évaluations %.0f" % tuple(np.mean([r[k] for r in rows if r["cond"] == "L1" and r["N"] == 900]) for k in ("bits", "nlits", "evals")))
print("\nrègles O1 :")
for r in rows:
    if r["cond"] == "O1": print("  ", r["env"], "succ", r["succ"], "Q=%.2f" % r.get("Q", float("nan")), r["rules"][:2])
