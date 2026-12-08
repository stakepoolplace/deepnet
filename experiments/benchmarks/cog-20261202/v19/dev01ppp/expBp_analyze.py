"""Analyse préenregistrée de B′ (unité = graine ; bootstrap 10 000, graine 1905 ; censure 8000)."""
import json, sys, numpy as np, warnings; warnings.filterwarnings("ignore")
rng = np.random.default_rng(1905); R = [json.loads(l) for l in open(sys.argv[1])]; R = [r for r in R if "ERR" not in r]; n = len(R); out = {}
def ci(x):
    x = np.array([v for v in x if v == v], float)
    if not len(x): return (float("nan"),) * 3
    m = [rng.choice(x, len(x)).mean() for _ in range(10000)]; return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
f = lambda t: "%.3f [%.3f ; %.3f]" % t
def first(p, i=1, th=.7, c=8000):
    for t in p:
        if t[i] >= th: return t[0]
    return c
def crit(nm, ok, v=""): out[nm] = bool(ok); print("   -> %-78s %s %s" % (nm, "OK" if ok else "NON", v))
KS = ("C1", "C1_Vs", "B1", "B1b", "Rand", "P"); M = {k: np.array([first(r[k]["p2"]) for r in R], float) for k in KS}
HAS0 = np.array([r["avail"]["lit"] for r in R]); HASs = np.array([r["avail_Vs"]["lit"] for r in R])
print("graines :", n, "| allumage acquis V0 %s ; Vs %s | validité P maîtrise %s" % (f(ci(HAS0.astype(float))), f(ci(HASs.astype(float))), f(ci((M["P"] < 8000).astype(float)))))
crit("Validité P ≥ 0,90", ci((M["P"] < 8000).astype(float))[0] >= .9)
print("\n== W2 avec leurres (plot connu inerte, bloc inerte) ; coût = premier point de contrôle (sonde ≥ 0,7) ; censure 8000 :")
for k in KS: print("   %-6s maîtrisé %s | coût médian %.0f | RMST %.0f | sonde finale %s | calcul %.1f s" % (k, f(ci((M[k] < 8000).astype(float))), np.median(M[k]), M[k].mean(), f(ci([r[k]["p2"][-1][1] for r in R])), np.mean([r[k]["secs2"] for r in R])))
print("   proportion maîtrisée selon le budget (≤ b ET non censuré) :")
for k in KS: print("      %-6s %s" % (k, {b: round(float(np.mean((M[k] <= b) & (M[k] < 8000))), 3) for b in (500, 1000, 2000, 4000, 7999)}))
def d(a, b, mask=None): return ci([float(x < 8000) - float(y < 8000) for x, y, h in zip(M[a], M[b], (mask if mask is not None else [True] * n)) if h])
rr = lambda a, b, m=None: (M[a][m].mean() / M[b][m].mean()) if m is not None else (M[a].mean() / M[b].mean())
print("\n== Différences appariées (fraction maîtrisée ; rapport des RMST) :")
for a, b in (("C1", "B1"), ("C1_Vs", "B1"), ("C1_Vs", "C1"), ("C1", "Rand"), ("C1_Vs", "Rand"), ("B1b", "B1")): print("   %s − %s : %s ; RMST %.2f" % (a, b, f(d(a, b)), rr(a, b)))
# interaction : (C1_Vs − B1) − (C1 − B1)
inter = ci([(float(a < 8000) - float(b < 8000)) - (float(c < 8000) - float(b < 8000)) for a, c, b in zip(M["C1_Vs"], M["C1"], M["B1"])]); print("   Interaction simplification × réutilisation = (C1_Vs − B1) − (C1 − B1) : %s" % f(inter))
for A, H in (("C1", HAS0), ("C1_Vs", HASs)):
    print("\n== Critères historiques (réplication) pour %s :" % A)
    x = d(A, "B1"); crit("%s B-P1 %s − B1 ≥ +0,10 (IC>0) et RMST ≤ 0,7" % (A, A), x[0] >= .10 and x[1] > 0 and rr(A, "B1") <= .7, "%s ; %.2f" % (f(x), rr(A, "B1")))
    x = d(A, "Rand"); crit("%s B-P2 %s − Rand ≥ +0,10 (IC>0) et RMST ≤ 0,8" % (A, A), x[0] >= .10 and x[1] > 0 and rr(A, "Rand") <= .8, "%s ; %.2f" % (f(x), rr(A, "Rand")))
    x = d(A, "B1", H); crit("%s B-P3 conditionnel (compétence acquise, n=%d) ≥ +0,20 (IC>0)" % (A, H.sum()), x[0] >= .2 and x[1] > 0, f(x))
    x = d(A, "B1"); crit("%s B-P4 non-infériorité ≥ −0,05 (borne basse ≥ −0,12)" % A, x[0] >= -.05 and x[1] >= -.12, f(x))
    pa = [r[A]["p1_after"] / max(1e-9, (r["p1"] if A == "C1" else r["p1_Vs"])) for r, h in zip(R, H) if h and (r["p1"] if A == "C1" else r["p1_Vs"]) > 0 and r[A]["p1_after"] is not None]; crit("%s B-P5 conservation ≥ 0,8" % A, np.mean(pa) >= .8, "%.2f (n=%d)" % (np.mean(pa), len(pa)))
    # hypothèse distincte d'efficacité : RMST ≤ 0,7 × B1 ET non-infériorité de la maîtrise (marge 0,10), idem Rand (RMST ≤ 0,8)
    x = d(A, "B1"); y = d(A, "Rand")
    crit("%s H-eff : RMST ≤ 0,7 × B1 et non-infériorité (borne basse ≥ −0,10) vs B1" % A, rr(A, "B1") <= .7 and x[1] >= -.10, "RMST %.2f ; %s" % (rr(A, "B1"), f(x)))
    crit("%s H-eff : RMST ≤ 0,8 × Rand et non-infériorité (borne basse ≥ −0,10) vs Rand" % A, rr(A, "Rand") <= .8 and y[1] >= -.10, "RMST %.2f ; %s" % (rr(A, "Rand"), f(y)))
print("\n== Précision des domaines (leurres) et disponibilité (sur les graines où la compétence d'allumage existe) :")
def dom(r, key):
    sh = r["shapes2"]; true = {sh["block"], sh["pad"]}; fake = {sh["fakepad"], sh["fakeblock"]} if "fakepad" in sh else set(); res = []
    for name, ns, cls in r[key]["lit_skills_w2"]:
        allc = set(x for c in cls for x in c); res.append((bool(allc & fake), bool(sh["block"] in set(cls[0]) | set(cls[-1]) and sh["pad"] in set(cls[0]) | set(cls[-1])) if cls else False, (len(allc & true) / len(allc)) if allc else float("nan")))
    return res
for A, H in (("C1", HAS0), ("C1_Vs", HASs)):
    rows = [x for r, h in zip(R, H) if h for x in dom(r, A)]; print("   %s : fausse généralisation (leurre dans le domaine) %.2f ; couverture (bloc et plot dans le domaine) %.2f ; précision moyenne des formes du domaine %.2f (n=%d compétences)" % (A, np.mean([x[0] for x in rows]), np.mean([x[1] for x in rows]), np.nanmean([x[2] for x in rows]), len(rows)))
    crit("%s domaine : fausse généralisation ≤ 0,15 et couverture ≥ 0,70" % A, np.mean([x[0] for x in rows]) <= .15 and np.mean([x[1] for x in rows]) >= .7)
print("\n== Coûts totaux (interactions) : acquisition en W1 + W2 (graines avec compétence), et budget complet de développement (8 000) + W2 :")
for A, H, key in (("C1", HAS0, "acq1"), ("C1_Vs", HASs, "acq1_Vs")):
    tt = []
    for r, h in zip(R, H):
        if h:
            t1 = next((a[1] for a in r[key] if len(a) > 2 and a[2] == "lit"), None)
            if t1 is not None: tt.append((t1 + first(r[A]["p2"]), first(r["B1"]["p2"])))
    print("   %s : acquisition+W2 médian %.0f contre B1 (W2 seul) %.0f ; rapport des moyennes %.2f ; développement complet (8000)+W2 moyen %.0f contre B1 %.0f ; nombre de transferts de rentabilité ≈ %.1f" % (A, np.median([a for a, _ in tt]), np.median([b for _, b in tt]), np.mean([a for a, _ in tt]) / np.mean([b for _, b in tt]), 8000 + M[A].mean(), M["B1"].mean(), 8000 / max(1, M["B1"].mean() - M[A].mean())))
print("== Compétences non pertinentes / aléatoires : Rand maîtrisé %s ; RMST %.0f" % (f(ci((M["Rand"] < 8000).astype(float))), M["Rand"].mean()))
print("\nRÉPLICATION C1 (B-P1…B-P5) :", all(out[k] for k in out if k.startswith("C1 B-P")), "| C1_Vs (B-P1…B-P5) :", all(out[k] for k in out if k.startswith("C1_Vs B-P")), "| H-eff C1_Vs :", all(out[k] for k in out if k.startswith("C1_Vs H-eff")))
