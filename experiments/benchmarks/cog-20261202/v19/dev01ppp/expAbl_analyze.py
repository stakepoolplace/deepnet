"""Analyse préenregistrée des ablations de prédispositions (unité = graine ; bootstrap 10 000, graine 1906)."""
import json, sys, numpy as np, warnings; warnings.filterwarnings("ignore")
rng = np.random.default_rng(1906); R = [json.loads(l) for l in open(sys.argv[1])]; R = [r for r in R if "ERR" not in r]; n = len(R)
def ci(x):
    x = np.array([v for v in x if v == v], float); m = [rng.choice(x, len(x)).mean() for _ in range(10000)]; return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
f = lambda t: "%.3f [%.3f ; %.3f]" % t
useful = lambda x: float(x["lit"] and x.get("lit_own_success", 0) >= .8 and x.get("lit_domain_exact", False))
rec = lambda x: x["cls"]["tp"] / max(1, x["cls"]["tp"] + x["cls"]["fn"])
print("graines :", n); out = {}
for vn in ("V0", "Vs"):
    print("\n== Développement %s :" % vn)
    base = [r["full|" + vn] for r in R]
    for cn in ("full", "no_contact", "abs_coords", "nopref", "random_start", "ctx_action_only"):
        x = [r["%s|%s" % (cn, vn)] for r in R]
        d_u = ci([useful(a) - useful(b) for a, b in zip(x, base)]); d_g = ci([float(a["grip"]) - float(b["grip"]) for a, b in zip(x, base)]); d_r = ci([float(a["reach"]) - float(b["reach"]) for a, b in zip(x, base)])
        print("   %-16s REACH %s | saisie %s | allumage utile %s | rappel contrôlabilité %.2f | Δutile vs full %s" % (cn, f(ci([float(a["reach"]) for a in x])), f(ci([float(a["grip"]) for a in x])), f(ci([useful(a) for a in x])), np.mean([rec(a) for a in x]), f(d_u)))
        if cn != "full": out[(vn, cn)] = d_u[2] <= -0.15 or d_g[2] <= -0.15 or d_r[2] <= -0.15
print("\nDépendance (borne haute de la baisse ≤ −0,15 sur REACH, saisie ou allumage utile) :", {f"{k[0]}|{k[1]}": v for k, v in out.items()})
