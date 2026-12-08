"""Évaluation mécanique des seuils de PREREGISTRATION_V18_C5AP.md (aucun seuil modifié)."""
import json, numpy as np, warnings; warnings.filterwarnings("ignore")
rng = np.random.default_rng(1806)
def ci(x):
    x = np.array([v for v in x if v == v], float); m = [rng.choice(x, len(x)).mean() for _ in range(10000)]; return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
L = lambda f: [json.loads(l) for l in open(f)]
eq, an, cx = L("results-eq.jsonl"), L("results-and.jsonl"), L("results-ctx.jsonl"); fam = json.load(open("results-fam.json")); th = eq[0]["theta"]
S = lambda r, a, k="main": r[k]["arms"][a]["states"]
def top1(r, a): s = [x["top1"] for x in S(r, a) if x["n_dis"] > 0]; return np.mean(s) if s else np.nan
def fa(r, a): return np.mean([x["active"] for x in S(r, a, "noch")])
def rand(r): return np.mean([x["rand_top1"] for x in S(r, "B") if x["n_dis"] > 0])
out = {}
def rec(name, val, ok): out[name] = bool(ok); print("%-62s %-34s -> %s" % (name, val, "OK" if ok else "NON"))
# références (eq, fonctionnelles)
g = np.mean([r["main"]["gen_func"] for r in eq]); rec("Réf. génération fonctionnelle ≥ 0,90", "%.3f" % g, g >= .9)
best = {a: np.mean([r["main"]["arms"][a]["retained_func"] for r in eq]) for a in ("B", "C", "D", "Dor", "Cor")}; rec("Réf. conservation (meilleure condition réelle) ≥ 0,80", "%.3f (%s)" % (max(best[a] for a in ("B", "C", "D")), max(("B", "C", "D"), key=lambda a: best[a])), max(best[a] for a in ("B", "C", "D")) >= .8)
t = {a: np.nanmean([top1(r, a) for r in eq]) for a in ("B", "C", "D")}; rec("Réf. top-1 (états à expérience) ≥ 0,60 (meilleure condition)", "%.3f (%s)" % (max(t.values()), max(t, key=t.get)), max(t.values()) >= .6)
au = {a: np.nanmean([np.nanmean([x["auc"] for x in S(r, a) if x["n_dis"] > 0] or [np.nan]) for r in eq]) for a in ("B", "C", "D")}; rec("Réf. AUC ≥ 0,70 (meilleure condition)", "%.4f (%s)" % (max(au.values()), max(au, key=au.get)), max(au.values()) >= .7)
rec("Fuite (36/36 registres identiques)", "%d/%d" % (sum(r["leak_identical"] for r in fam), len(fam)), all(r["leak_identical"] for r in fam))
# R1, R2
ok = {}
for k in ("best_flat", "best_fam", "best_famcx", "worst_flat", "worst_fam", "worst_famcx"):
    v = [r["FAM01_06"][k] for r in fam if k in r["FAM01_06"]]; ok[k] = (np.nanmean([x["action_changed"] for x in v]), np.nanmean([x["maxD_shift"] for x in v]))
rec("R1 invariance à la duplication (fam, famcx)", "max changement %.3f, décalage %.1e" % (max(ok[k][0] for k in ok if not k.endswith("flat")), max(ok[k][1] for k in ok if not k.endswith("flat"))), all(ok[k][0] <= .02 and ok[k][1] <= 1e-6 for k in ok if not k.endswith("flat")))
rec("R1 sensibilité du test (poids plats)", "changement %.3f, décalage %.3f" % (ok["worst_flat"][0], ok["best_flat"][1]), ok["worst_flat"][0] >= .05 or ok["best_flat"][1] >= .02 or ok["worst_flat"][1] >= .02)
o = np.nanmean([r["FAM12_order"]["same_top_action"] for r in fam]); rn = np.nanmean([r["FAM12_rename"]["same_top_action"] for r in fam]); rec("R2 ordre/renommage ≥ 0,95", "%.3f / %.3f" % (o, rn), o >= .95 and rn >= .95)
# R3
for nm, W, ratio in (("eq", eq, .70), ("and", an, .80)):
    c = np.mean([fa(r, "C") for r in W]); b = np.mean([fa(r, "B") for r in W]); d = ci([fa(r, "C") - fa(r, "B") for r in W]); rec("R3 faux positifs %s : C ≤ %.2f×B et IC diff < 0" % (nm, ratio), "C %.3f B %.3f ratio %.2f diff %.3f [%.3f ; %.3f]" % (c, b, c / b, *d), c <= ratio * b and d[2] < 0)
# R4
for nm, W in (("eq", eq), ("and", an)):
    d = ci([top1(r, "C") - top1(r, "B") for r in W]); rec("R4 préservation %s : C−B moy ≥ −0,05, bas ≥ −0,10" % nm, "%.3f [%.3f ; %.3f]" % d, d[0] >= -.05 and d[1] >= -.10)
# R5
for nm, W in (("eq", eq), ("and", an)):
    d = ci([top1(r, "C") - rand(r) for r in W]); rec("R5 gain sur le hasard %s : ≥ +0,20, IC > 0" % nm, "%.3f [%.3f ; %.3f]" % d, d[0] >= .2 and d[1] > 0)
# R6, R7
for nm, W in (("eq", eq), ("and", an)):
    d = ci([top1(r, "C") - top1(r, "B") for r in W]); rec("R6 normalisation %s : C−B ≥ +0,10, IC > 0" % nm, "%.3f [%.3f ; %.3f]" % d, d[0] >= .1 and d[1] > 0)
    d = ci([top1(r, "D") - top1(r, "C") for r in W]); rec("R7 contre-exemples %s : D−C ≥ +0,05, IC > 0" % nm, "%.3f [%.3f ; %.3f]" % d, d[0] >= .05 and d[1] > 0)
# R8
thc = th["C"]; fa8 = ci([np.mean([x["maxD"] >= thc for x in S(r, "C", "noch")]) for r in eq]); rc = ci([np.mean([x["maxD"] >= thc for x in S(r, "C") if x["n_dis"] > 0] or [np.nan]) for r in eq])
tc = ci([np.mean([x["top1"] for x in S(r, "C") if x["n_dis"] > 0 and x["maxD"] >= thc] or [np.nan]) for r in eq])
rec("R8 abstention E[C] eq : fausses annonces ≤ 0,20", "%.3f [%.3f ; %.3f]" % fa8, fa8[0] <= .2); rec("R8 rappel ≥ 0,40", "%.3f [%.3f ; %.3f]" % rc, rc[0] >= .4); rec("R8 top-1 conditionnel à l'engagement ≥ 0,60", "%.3f [%.3f ; %.3f]" % tc, tc[0] >= .6)
# R9
fc = np.mean([r["main"]["holdout_ba"] < .8 for r in cx]); fe = np.mean([r["main"]["holdout_ba"] < .8 for r in eq]); rec("R9 insuffisance : détectée ≥ 50 % (ctx) et ≤ 20 % (eq)", "ctx %.3f ; eq %.3f" % (fc, fe), fc >= .5 and fe <= .2)
req = ["Réf. génération fonctionnelle ≥ 0,90", "Réf. conservation (meilleure condition réelle) ≥ 0,80", "Réf. top-1 (états à expérience) ≥ 0,60 (meilleure condition)", "Réf. AUC ≥ 0,70 (meilleure condition)", "Fuite (36/36 registres identiques)", "R1 invariance à la duplication (fam, famcx)", "R2 ordre/renommage ≥ 0,95"]
keys = list(out); need = [k for k in keys if k.split()[0] in ("Réf.", "Fuite", "R1", "R2") and "sensibilité" not in k] + [k for k in keys if k.startswith(("R3", "R4", "R5", "R8"))]
print("\nPASSAGE C5b (références ∧ R1 ∧ R2 ∧ R3 ∧ R4 ∧ R5 ∧ R8 ∧ fuite) :", all(out[k] for k in need)); print("conditions non satisfaites :", [k[:40] for k in need if not out[k]])
