"""Analyse de C5a′ (unité = monde ; IC95 % bootstrap 10 000, graine 1806). Usage : python3 c5ap_analyze.py <struct> <fichier.jsonl>..."""
import json, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
rng = np.random.default_rng(1806)
struct = sys.argv[1]; R = [json.loads(l) for f in sys.argv[2:] for l in open(f)]; n = len(R)
TH = json.load(open("theta.json")) if False else None
def ci(x):
    x = np.array([v for v in x if v == v], float)
    if not len(x): return (float("nan"),) * 3
    m = [rng.choice(x, len(x)).mean() for _ in range(10000)]; return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def f(t): return "%.3f [%.3f ; %.3f]" % t
ARMS = ("A", "B", "Z", "G", "C", "D", "Dor", "Cor")
theta = R[0]["theta"]
def states(r, arm, k="main"): return r[k]["arms"][arm]["states"]
def top1_avail(r, arm, only_present=False, k="main"):
    s = [x for x in states(r, arm, k) if x["n_dis"] > 0]
    if only_present and not r[k]["arms"][arm]["retained_func"]: return float("nan")
    return float(np.mean([x["top1"] for x in s])) if s else float("nan")
def rand_avail(r, k="main"):
    s = [x for x in states(r, "B", k) if x["n_dis"] > 0]; return float(np.mean([x["rand_top1"] for x in s])) if s else float("nan")
print("structure :", struct, "| mondes :", n, "| T :", {t: sum(1 for r in R if r["T"] == t) for t in ("col", "shpr", "ori")}, "| θ :", theta)
print("\n== Génération fonctionnelle (hyp6, Δ=16) :", f(ci([float(r["main"]["gen_func"]) for r in R])), "| positifs de porte observés (moy.) : %.1f" % np.mean([r["main"]["n_gate_pos"] for r in R]))
print("== Conservation fonctionnelle de la bonne hypothèse (monde à chimère) :")
for a in ARMS: print("   %-4s %s%s" % (a, f(ci([float(r["main"]["arms"][a]["retained_func"]) for r in R])), "   (fam. C5a : %s)" % f(ci([float(r["main"]["arms"][a]["retained_fam"]) for r in R])) if a in ("A", "B") else ""))
print("   n familles / modèles (hyp6) : %.1f / %.1f ; variantes dans Δ par famille (moy., max) : %.1f / %.0f" % (np.mean([r["main"]["arms"]["D"]["n_fam"] for r in R]), np.mean([r["main"]["arms"]["D"]["n_models"] for r in R]), np.mean([np.mean(r["main"]["arms"]["D"]["fam_variants"]) for r in R]), np.mean([max(r["main"]["arms"]["D"]["fam_variants"]) for r in R])))
print("== Top-1 discriminant (états où une expérience discriminante existe ; rétention/sélection ratée comptée 0) et espérance du hasard :")
print("   hasard : %s" % f(ci([rand_avail(r) for r in R])))
for a in ARMS: print("   %-4s %s ; AUC %s ; actif %s ; parasite %s ; gain sur hasard %s" % (a, f(ci([top1_avail(r, a) for r in R])), f(ci([np.nanmean([x["auc"] for x in states(r, a) if x["n_dis"] > 0] or [np.nan]) for r in R])), f(ci([np.mean([x["active"] for x in states(r, a)]) for r in R])), f(ci([np.nanmean([x["par"] for x in states(r, a)] or [np.nan]) for r in R])), f(ci([top1_avail(r, a) - rand_avail(r) for r in R]))))
print("== Top-1 conditionnel à la présence de la bonne hypothèse (sous-ensemble 4 : présente ET expérience disponible) :")
for a in ARMS:
    v = [top1_avail(r, a, True) for r in R]; print("   %-4s %s (n=%d mondes)" % (a, f(ci(v)), int(np.sum(~np.isnan(v)))))
print("== Différences appariées de top-1 (états discriminants) :")
for a, b in (("B", "A"), ("C", "B"), ("D", "B"), ("D", "C"), ("C", "Z"), ("G", "Z"), ("C", "G"), ("Dor", "D"), ("Cor", "C")): print("   %s − %s : %s" % (a, b, f(ci([top1_avail(r, a) - top1_avail(r, b) for r in R]))))
print("== Désaccord à deux niveaux (D2/D1 : masse interne aux familles / masse entre familles, moyenne sur états actifs) :")
d1 = [np.mean([x["maxD"] for x in states(r, "C")]) for r in R]; d2 = [np.mean(r["main"]["arms"]["C"]["D2mass"]) for r in R]; print("   D1 max moyen %.3f ; D2 max moyen %.3f" % (np.mean(d1), np.mean(d2)))
if R[0].get("noch"):
    print("== Fausses annonces (monde sans expérience discriminante ; part d'états avec désaccord > 0 ; et décision E = maxD ≥ θ) :")
    for a in ARMS: print("   %-4s actif %s" % (a, f(ci([np.mean([x["active"] for x in states(r, a, "noch")]) for r in R]))))
    for a in ("C", "D"):
        print("   E[%s] (θ=%.3f) : fausses annonces %s ; rappel sur états discriminants %s ; couverture (engagements/états) %s ; précision de l'engagement %s" % (a, theta[a], f(ci([np.mean([x["maxD"] >= theta[a] for x in states(r, a, "noch")]) for r in R])),
          f(ci([np.mean([x["maxD"] >= theta[a] for x in states(r, a) if x["n_dis"] > 0] or [np.nan]) for r in R])), f(ci([np.mean([x["maxD"] >= theta[a] for k in ("main", "noch") for x in states(r, a, k)]) for r in R])),
          f(ci([ (lambda L: np.mean([d for _, d in L]) if L else np.nan)([(x["maxD"], x["n_dis"] > 0) for k in ("main", "noch") for x in states(r, a, k) if x["maxD"] >= theta[a]]) for r in R]))))
        tp1 = [np.mean([x["top1"] for x in states(r, a) if x["n_dis"] > 0 and x["maxD"] >= theta[a]] or [np.nan]) for r in R]; print("        top-1 conditionnel à l'engagement : %s" % f(ci(tp1)))
print("== Hold-out interne (précision équilibrée de la famille de tête sur le dernier tiers des vies) : %s ; < 0,8 : %s" % (f(ci([r["main"]["holdout_ba"] for r in R])), f(ci([float(r["main"]["holdout_ba"] < .8) for r in R]))))
print("== Oracle de sélection : une expérience discriminante existe ET le registre D voit un désaccord sur elle : %s" % f(ci([np.mean([v for v in r["main"]["selection_oracle_resolvable"] if v is not None] or [np.nan]) for r in R])))
print("== Par T (conservation D / top-1 D / top-1 B) :", {t: (round(np.mean([r["main"]["arms"]["D"]["retained_func"] for r in R if r["T"] == t]), 2), round(np.nanmean([top1_avail(r, "D") for r in R if r["T"] == t]), 2), round(np.nanmean([top1_avail(r, "B") for r in R if r["T"] == t]), 2)) for t in ("col", "shpr", "ori")})
print("== Calcul (évaluations, secondes) : A %.0f/%.1f ; B %.0f/%.1f ; hyp6 %.0f/%.1f" % (np.mean([r["main"]["arms"]["A"]["evals"] for r in R]), np.mean([r["main"]["arms"]["A"]["secs"] for r in R]), np.mean([r["main"]["arms"]["B"]["evals"] for r in R]), np.mean([r["main"]["arms"]["B"]["secs"] for r in R]), np.mean([r["main"]["arms"]["D"]["evals"] for r in R]), np.mean([r["main"]["arms"]["D"]["secs"] for r in R])))
