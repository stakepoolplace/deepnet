"""Analyse préenregistrée de l'expérience B (unité = graine ; bootstrap 10 000, graine 1904). Censure 8000."""
import json, sys, numpy as np, warnings; warnings.filterwarnings("ignore")
rng = np.random.default_rng(1904); R = [json.loads(l) for l in open(sys.argv[1])]; R = [r for r in R if "ERR" not in r]; n = len(R); out = {}
def ci(x):
    x = np.array([v for v in x if v == v], float)
    if not len(x): return (float("nan"),) * 3
    m = [rng.choice(x, len(x)).mean() for _ in range(10000)]; return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
f = lambda t: "%.3f [%.3f ; %.3f]" % t
def first(p, i=1, th=.7, c=8000):
    for t in p:
        if t[i] >= th: return t[0]
    return c
def crit(nm, ok, v=""): out[nm] = bool(ok); print("   -> %-70s %s %s" % (nm, "OK" if ok else "NON", v))
KS = ("A1", "C1", "C1cp", "B1", "Rand", "P"); M = {k: np.array([first(r[k]["p2"]) for r in R], float) for k in KS}; HAS = np.array([r["avail"]["lit"] for r in R])
print("graines :", n, "| compétence d'allumage acquise (V0) :", f(ci(HAS.astype(float))), "| (Vcp) :", f(ci([float(r["avail_cp"]["lit"]) for r in R])))
crit("Validité P maîtrise ≥ 0,90", ci((M["P"] < 8000).astype(float))[0] >= .9, f(ci((M["P"] < 8000).astype(float))))
print("\n== W2 (coût = premier point de contrôle avec sonde ≥ 0,7, censuré à 8000) :")
for k in KS: print("   %-5s maîtrisé %s | coût médian %.0f | RMST(8000) %.0f | sonde finale %s | cond. maîtrisé %s" % (k, f(ci((M[k] < 8000).astype(float))), np.median(M[k]), np.mean(M[k]), f(ci([r[k]["p2"][-1][1] for r in R])), f(ci((M[k][HAS] < 8000).astype(float)))))
print("   proportion maîtrisée selon le budget (1000, 2000, 4000, 8000) : " + " ; ".join("%s %s" % (k, [round(float(np.mean(M[k] <= b)), 2) for b in (1000, 2000, 4000, 8000)]) for k in KS))
def d(a, b, m=None): return ci([float(x < 8000) - float(y < 8000) for x, y, h in zip(M[a], M[b], HAS) if m is None or h == m])
def rr(a, b, m=None): return np.mean([x for x, h in zip(M[a], HAS) if m is None or h == m]) / np.mean([y for y, h in zip(M[b], HAS) if m is None or h == m])
print("\n== Différences appariées (fraction maîtrisée ; rapport des RMST) :")
for a, b in (("A1", "B1"), ("C1", "A1"), ("C1", "B1"), ("C1", "Rand"), ("C1cp", "C1"), ("C1cp", "B1")): print("   %s − %s : %s ; RMST %.2f" % (a, b, f(d(a, b)), rr(a, b)))
x = d("C1", "B1"); crit("B-P1 C1 − B1 ≥ +0,10 (IC>0) et RMST ≤ 0,7 × B1", x[0] >= .10 and x[1] > 0 and rr("C1", "B1") <= .7, "%s ; %.2f" % (f(x), rr("C1", "B1")))
x = d("C1", "Rand"); crit("B-P2 C1 − Rand ≥ +0,10 (IC>0) et RMST ≤ 0,8 × Rand", x[0] >= .10 and x[1] > 0 and rr("C1", "Rand") <= .8, "%s ; %.2f" % (f(x), rr("C1", "Rand")))
x = d("C1", "B1", True); crit("B-P3 conditionnel (compétence acquise) C1 − B1 ≥ +0,20 (IC>0)", x[0] >= .2 and x[1] > 0, "%s ; n=%d ; RMST %.2f" % (f(x), HAS.sum(), rr("C1", "B1", True)))
x = d("C1", "B1"); crit("B-P4 non-infériorité C1 − B1 ≥ −0,05 (borne basse ≥ −0,12)", x[0] >= -.05 and x[1] >= -.12, f(x))
pa = [r["C1"]["p1_after"] / max(1e-9, r["p1"]) for r in R if r["avail"]["lit"] and r["p1"] > 0 and r["C1"]["p1_after"] is not None]; crit("B-P5 conservation de W1 (sonde après ≥ 0,8 × avant)", np.mean(pa) >= .8, "%.2f (n=%d)" % (np.mean(pa), len(pa)))
# coût total (§14) : acquisition W1 + W2 pour les graines où la compétence a été acquise
tt = []
for r in R:
    if r["avail"]["lit"]:
        t1 = next((a[1] for a in r["acq1"] if len(a) > 2 and a[2] == "lit"), None)
        if t1 is not None: tt.append((t1 + first(r["C1"]["p2"]), first(r["B1"]["p2"])))
print("\n== Coût total (graines avec compétence acquise, n=%d) : C1 = acquisition W1 + coût W2 : médian %.0f ; B1 (coût W2 seul) : médian %.0f ; rapport des moyennes %.2f" % (len(tt), np.median([a for a, _ in tt]), np.median([b for _, b in tt]), np.mean([a for a, _ in tt]) / np.mean([b for _, b in tt])))
both = [(a, b) for a, b in zip(M["C1"], M["B1"]) if a < 8000 and b < 8000]; print("== Vitesse à maîtrise comparable (les deux maîtrisent, n=%d) : coût médian C1 %.0f ; B1 %.0f" % (len(both), np.median([a for a, _ in both]), np.median([b for _, b in both])))
print("== Effets contrôlables détectés en W2 : " + " ; ".join("%s %.1f" % (k, np.mean([r[k]["cls2"]["tp"] for r in R])) for k in KS) + " | ouvrir (sonde finale) : " + " ; ".join("%s %.2f" % (k, np.mean([r[k]["p2"][-1][2] for r in R])) for k in KS))
print("\nPASSAGE à l'expérience de cascade (B-P1 ∧ B-P2 ∧ B-P3 ∧ B-P4 ∧ B-P5) :", all(out[k] for k in out if k.startswith("B-P")))
