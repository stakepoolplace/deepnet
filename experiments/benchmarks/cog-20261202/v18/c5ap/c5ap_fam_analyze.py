import json, sys, numpy as np, warnings; warnings.filterwarnings("ignore")
R = json.load(open(sys.argv[1])); n = len(R)
print("mondes :", n)
ok = {}
for k in ("best_flat", "best_fam", "best_famcx", "worst_flat", "worst_fam", "worst_famcx"):
    v = [r["FAM01_06"][k] for r in R if k in r["FAM01_06"]]; ch = np.nanmean([x["action_changed"] for x in v]); sh = np.nanmean([x["maxD_shift"] for x in v]); ok[k] = (ch, sh); print("FAM-01/06 %-12s action changée %.3f ; décalage de D max %.6f" % (k, ch, sh))
r1 = all(ok[k][0] <= .02 and ok[k][1] <= 1e-6 for k in ok if k.endswith("fam") or k.endswith("famcx")); sens = ok["worst_flat"][0] >= .05 or ok["best_flat"][1] >= .02 or ok["worst_flat"][1] >= .02
print("R1 invariance (fam, famcx) : %s ; sensibilité du test (flat) : %s" % (r1, sens))
o = np.nanmean([r["FAM12_order"]["same_top_action"] for r in R]); rn = np.nanmean([r["FAM12_rename"]["same_top_action"] for r in R]); print("FAM-12 ordre : même action %.3f ; renommage : %.3f ; R2 (≥0,95 les deux) : %s" % (o, rn, o >= .95 and rn >= .95))
print("Fuite (registre identique sous perturbation des `after` des sondes) : %d / %d ; R0 fuite : %s" % (sum(r["leak_identical"] for r in R), n, all(r["leak_identical"] for r in R)))
f = [r["FAM02_03_04"] for r in R]; print("FAM-02/03/04 : familles %.1f ; modèles %.1f ; variantes dans Δ %.0f ; familles de même extension (équivalence observationnelle séparée) %.1f ; familles avec ≥ 2 variantes distinctes conservées %.1f" % (np.mean([x["n_fam"] for x in f]), np.mean([x["n_models"] for x in f]), np.mean([x["n_in_delta"] for x in f]), np.mean([x["fams_same_ext"] for x in f]), np.mean([x["variants_distinct_kept"] for x in f])))
g = [r["FAM10"] for r in R if r.get("FAM10")]; print("FAM-10 : actions exécutées %d ; vraies discriminantes %d ; vraie famille avant/après : %d/%d ; ouverture observée %d" % (len(g), sum(x["was_discriminating"] for x in g), sum(x["true_before"] for x in g), sum(x["true_after"] for x in g), sum(x["outcome_open"] for x in g)))
