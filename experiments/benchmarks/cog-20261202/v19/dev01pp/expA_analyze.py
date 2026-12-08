"""Analyse préenregistrée de l'expérience A (unité = graine ; bootstrap 10 000, graine 1903)."""
import json, sys, numpy as np, warnings; warnings.filterwarnings("ignore")
rng = np.random.default_rng(1903); R = [json.loads(l) for l in open(sys.argv[1])]; R = [r for r in R if "ERR" not in r]; n = len(R); out = {}
def ci(x):
    x = np.array([v for v in x if v == v], float)
    if not len(x): return (float("nan"),) * 3
    m = [rng.choice(x, len(x)).mean() for _ in range(10000)]; return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
f = lambda t: "%.3f [%.3f ; %.3f]" % t
useful = lambda r, k: float(r[k]["lit"] and r[k]["lit_own_success"] >= .8 and r[k]["lit_domain_exact"])
print("graines :", n); KS = ("V0", "Vh", "Vs", "Vr", "Vcu", "Vcp", "Vall", "Vp", "Vsp", "Vallp")
KS = [k for k in KS if k in R[0]]
for k in KS:
    tm = [r[k]["lit_time"] for r in R if r[k]["lit"] and r[k].get("lit_time")]
    print("   %-6s grip %s | lit acquis %s | lit utile %s | domaine exact (parmi acquis) %.2f | nslots %.2f | temps médian %.0f" % (k, f(ci([float(r[k]["grip"]) for r in R])), f(ci([float(r[k]["lit"]) for r in R])), f(ci([useful(r, k) for r in R])), np.mean([r[k]["lit_domain_exact"] for r in R if r[k]["lit"]]), np.mean([r[k]["lit_nslots"] for r in R if r[k]["lit"]]), np.median(tm) if tm else float("nan")))
print("\n== Différences appariées vs V0 (acquisition d'une compétence d'allumage UTILE) :")
for k in KS[1:]:
    d = ci([useful(r, k) - useful(r, "V0") for r in R]); d2 = ci([float(r[k]["lit"]) - float(r["V0"]["lit"]) for r in R]); dg = ci([float(r[k]["grip"]) - float(r["V0"]["grip"]) for r in R])
    print("   %-6s utile %s | acquis %s | saisie %s" % (k, f(d), f(d2), f(dg))); out[k] = (d[0] >= .15 and d[1] > 0 and dg[0] >= -.05)
for a, b in (("Vcp", "Vcu"), ("Vall", "Vh")):
    if a in KS and b in KS: print("   %s − %s : %s" % (a, b, f(ci([useful(r, a) - useful(r, b) for r in R]))))
print("\n== Entonnoir (candidats d'allumage : nombre de vérifications par réussites 0..5) V0 :", np.bincount([x[2] for r in R for x in r["V0"]["funnel"] if x[0] == "lit"], minlength=6).tolist(), "| moyenne de candidats par graine %.2f" % np.mean([sum(1 for x in r["V0"]["funnel"] if x[0] == "lit") for r in R]))
print("\nMécanismes satisfaisant le critère (utile ≥ +0,15, IC>0, saisie non dégradée) :", [k for k, v in out.items() if v] or "aucun")
print("Calcul (s/graine, toutes variantes) : %.1f" % np.mean([sum(r[k]["secs"] for k in KS) for r in R]))
