"""Analyse préenregistrée de C5a. Unité = monde (graine). IC95 % bootstrap 10 000 (graine 1805)."""
import json, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
rng = np.random.default_rng(1805)
R = [json.loads(l) for l in open(sys.argv[1])]; n = len(R)
def ci(x):
    x = np.array([v for v in x if v == v], float)
    if not len(x): return (float("nan"),) * 3
    m = [rng.choice(x, len(x)).mean() for _ in range(10000)]; return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def f(t): return "%.3f [%.3f ; %.3f]" % t
print("mondes :", n, "| T :", {t: sum(1 for r in R if r["T"] == t) for t in ("col", "shpr", "ori")})
print("\n== P1 génération (famille vraie générée parmi les hypothèses compressives, R1w) :", f(ci([float(r["ch_R1w"]["gen_true"]) for r in R])))
print("== P2 conservation de la famille vraie (monde à chimère) :")
for a in ("R0", "R1", "R1w"): print("   %-4s %s ; classes %.1f ; variantes syntaxiques dans Δ %.0f" % (a, f(ci([float(r["ch_" + a]["retained"]) for r in R])), np.mean([r["ch_" + a]["n_classes"] for r in R]), np.mean([r["ch_" + a]["n_syn"] for r in R])))
d = [float(r["ch_R1w"]["retained"]) - float(r["ch_R0"]["retained"]) for r in R]; print("   R1w − R0 : %s" % f(ci(d)))
def avail(r, arm, sc, key):
    v = [s[sc][key] for s in r["ch_" + arm]["states"] if s["n_dis"] > 0]
    if key == "top_dissoc": v = [0.0 if x != x else x for x in v]
    return float(np.mean(v)) if v else float("nan")
print("== P3 sélection dans les états où une expérience discriminante existe (échec de sélection ou de rétention compté 0) :")
arms = [("R0", "Du"), ("R1", "Du"), ("R1w", "Du"), ("R1w", "Dw"), ("R1w", "He"), ("R1", "Dw")]
for a, sc in arms: print("   %-4s %-2s top-1 discriminant %s ; AUC (conditionnel à la rétention) %s ; part active %s" % (a, sc, f(ci([avail(r, a, sc, "top_dissoc") for r in R])), f(ci([avail(r, a, sc, "auc") for r in R])), f(ci([avail(r, a, sc, "active") for r in R]))))
dd = [avail(r, "R1w", "Dw", "top_dissoc") - avail(r, "R0", "Du", "top_dissoc") for r in R]; print("   R1w/Dw − R0/Du (top-1) : %s" % f(ci(dd)))
print("== Situations (états à main imposée, 4 par monde) A absente / B présente sans expérience / C présente et discriminante :")
for a in ("R0", "R1", "R1w"):
    c = {k: sum(1 for r in R for s in r["ch_" + a]["states"] if s["sit"] == k) for k in "ABC"}; cn = {k: sum(1 for r in R for s in r["noch_" + a]["states"] if s["sit"] == k) for k in "ABC"}; print("   %-4s monde à chimère %s ; monde sans chimère %s" % (a, c, cn))
print("== P4 fausses annonces d'expérience discriminante (monde sans aucune expérience discriminante ; Dw pour R1w, Du pour R0) :")
for a, sc in (("R0", "Du"), ("R1w", "Du"), ("R1w", "Dw"), ("R1", "Dw")): print("   %-4s %-2s %s" % (a, sc, f(ci([np.mean([s[sc]["active"] for s in r["noch_" + a]["states"]]) for r in R]))))
print("== Désaccord parasite (part des actions à désaccord > 0 qui ne dissocient pas), monde à chimère :")
for a, sc in (("R0", "Du"), ("R1w", "Du"), ("R1w", "Dw")): print("   %-4s %-2s %s" % (a, sc, f(ci([np.nanmean([s[sc]["par_share"] for s in r["ch_" + a]["states"]] or [np.nan]) for r in R]))))
print("== P5 fuite (modèles R1w identiques si l'étiquette `after` des sondes est perturbée) :", sum(r["leak_identical"] for r in R), "/", n)
print("== P6 persistance (famille vraie conservée à 150 événements) : R1w re-induit %s ; R2 persistant %s ; R2 − R1w %s ; phase 1 conservée : %s" % (f(ci([float(r["persist"]["R1_retained"]) for r in R])), f(ci([float(r["persist"]["R2_retained"]) for r in R])), f(ci([float(r["persist"]["R2_retained"]) - float(r["persist"]["R1_retained"]) for r in R])), f(ci([float(r["persist"]["phase1_retained"]) for r in R]))))
print("== Par T (conservation R1w / top-1 R1w-Dw) :", {t: (round(np.mean([r["ch_R1w"]["retained"] for r in R if r["T"] == t]), 2), round(np.nanmean([avail(r, "R1w", "Dw", "top_dissoc") for r in R if r["T"] == t]), 2)) for t in ("col", "shpr", "ori")})
print("== Calcul : évaluations R1w %.0f ; secondes %.1f ; R0 %.0f / %.1f" % (np.mean([r["ch_R1w"]["evals"] for r in R]), np.mean([r["ch_R1w"]["secs"] for r in R]), np.mean([r["ch_R0"]["evals"] for r in R]), np.mean([r["ch_R0"]["secs"] for r in R])))
lo = lambda t: t[1]
P1 = ci([float(r["ch_R1w"]["gen_true"]) for r in R])[1] >= .9 or ci([float(r["ch_R1w"]["gen_true"]) for r in R])[0] >= .9
P2 = ci([float(r["ch_R1w"]["retained"]) for r in R])[0] >= .8 and ci(d)[0] >= .15 and ci(d)[1] > 0
t3 = ci([avail(r, "R1w", "Dw", "top_dissoc") for r in R])[0]; a3 = ci([avail(r, "R1w", "Dw", "auc") for r in R])[0]; P3 = t3 >= .6 and a3 >= .7 and ci(dd)[0] >= .25 and ci(dd)[1] > 0
P5 = all(r["leak_identical"] for r in R)
print("\n== CRITÈRES (seuils : PREREGISTRATION_V18_C5A.md) : P1 génération moy ≥ 0,90 : %s | P2 conservation ≥ 0,80 et diff ≥ 0,15 (IC>0) : %s | P3 top-1 ≥ 0,60, AUC ≥ 0,70, diff ≥ 0,25 (IC>0) : %s | P5 fuite 100 %% : %s" % (P1, P2, P3, P5))
print("PASSAGE C5b (P1∧P2∧P3∧P5) :", P1 and P2 and P3 and P5)
