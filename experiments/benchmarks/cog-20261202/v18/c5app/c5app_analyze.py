"""Analyse de C5a″ (unité = monde, IC95 % bootstrap 10 000, graine 1807). Usage : python3 c5app_analyze.py  (lit results-eq/and/ctx.jsonl, results-fam.json de c5ap_fam sur les nouvelles graines, theta.json)."""
import json, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
rng = np.random.default_rng(1807)
L = lambda f: [json.loads(l) for l in open(f)]
eq, an, cx = L("results-eq.jsonl"), L("results-and.jsonl"), L("results-ctx.jsonl"); TH = json.load(open("theta.json")); out = {}
def ci(x):
    x = np.array([v for v in x if v == v], float)
    if not len(x): return (float("nan"),) * 3
    m = [rng.choice(x, len(x)).mean() for _ in range(10000)]; return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
f = lambda t: "%.3f [%.3f ; %.3f]" % t
def S(r, reg, k, kk="main"): return r[kk]["regs"][reg]["D"][k]["states"]
def top1(r, reg, k, only_ret=False, kk="main"):
    if only_ret and not r[kk]["regs"][reg]["retained_body"]: return float("nan")
    s = [x["top1"] for x, d in zip(S(r, reg, k, kk), r[kk]["dis_any"]) if d]; return float(np.mean(s)) if s else float("nan")
def rnd(r): return float(np.mean([x["rand_top1"] for x, d in zip(S(r, "R0", "D0"), r["main"]["dis_any"]) if d] or [np.nan]))
def auc(r, reg, k): s = [x["auc"] for x, d in zip(S(r, reg, k), r["main"]["dis_any"]) if d]; return float(np.nanmean(s)) if s else float("nan")
def fa(r, reg, k): return float(np.mean([x["maxD"] >= TH[reg + "/" + k] for x in S(r, reg, k, "noch")]))
def active(r, reg, k, kk): return float(np.mean([x["active"] for x in S(r, reg, k, kk)]))
def crit(name, val, ok): out[name] = bool(ok); print("   -> %-58s %s" % (name, "OK" if ok else "NON"))
ALL = eq + an
print("mondes : eq %d, and %d, ctx %d" % (len(eq), len(an), len(cx)))
print("\n== §8 Chaîne de capacités (eq ; fraction de mondes où l'étape est satisfaite — l'échec d'une étape n'est pas propagé aux suivantes) :")
def stage(W, nm):
    st = [("1-2 règle correcte dans l'espace exhaustif (VS, ≤3 littéraux)", [r["main"]["vs"]["exists_correct_any"] for r in W]), ("3 générée par le moteur (corps ; Δ non limité)", [r["main"]["engine"]["generated_body"] for r in W]),
          ("3b générée par le moteur (prédiction binaire C5a′)", [r["main"]["engine"]["generated_bin"] for r in W]), ("4 conservée R0 (corps)", [r["main"]["regs"]["R0"]["retained_body"] for r in W]), ("4 conservée R1 complet", [r["main"]["regs"]["R1"]["retained_body"] for r in W]),
          ("4 conservée R2 adaptatif", [r["main"]["regs"]["R2"]["retained_body"] for r in W]), ("4 conservée VS (≤12 familles)", [r["main"]["regs"]["VS"]["retained_body"] for r in W]), ("5 correction binaire p≥0,5 des conservées R0", [r["main"]["regs"]["R0"]["retained_bin"] for r in W]),
          ("6 divergence visible (R0/D2 actif sur état discriminant)", [any(x["active"] for x, d in zip(S(r, "R0", "D2"), r["main"]["dis_any"]) if d) for r in W]), ("7 intervention discriminante disponible", [any(r["main"]["dis_any"]) for r in W]),
          ("8 sélection top-1 > 0 (R0/D2)", [top1(r, "R0", "D2") > 0 for r in W])]
    print("  ", nm); [print("     %-62s %s" % (a, f(ci([float(v) for v in b])))) for a, b in st]
stage(eq, "eq"); stage(an, "and")
print("\n== ÉTAPE A — désaccord à registre constant (R0 ; top-1 sur états discriminants, rétention/visibilité ratées comptées 0 ; eq+and) :")
for k in ("D0", "D1", "D2"): print("   %s : %s ; AUC %s ; hasard %s" % (k, f(ci([top1(r, "R0", k) for r in ALL])), f(ci([auc(r, "R0", k) for r in ALL])), f(ci([rnd(r) for r in ALL]))))
for a, b in (("D1", "D0"), ("D2", "D0"), ("D2", "D1")): print("   %s − %s : %s" % (a, b, f(ci([top1(r, "R0", a) - top1(r, "R0", b) for r in ALL]))))
neut = ci([float(r["main"]["regs"]["R0"]["retained_body"] and not r["main"]["regs"]["R0"]["retained_bin"]) for r in ALL]); print("   hypothèses correctes (corps) conservées mais neutralisées par le seuil binaire : %s des mondes" % f(neut))
kbest = max(("D0", "D1", "D2"), key=lambda k: np.nanmean([top1(r, "R0", k) for r in ALL])); gA = ci([top1(r, "R0", kbest) - top1(r, "R0", "D0") for r in ALL]); print("   meilleur désaccord (règle préenregistrée : moyenne la plus haute, égalité → D2) :", kbest)
crit("A1 meilleur(D1,D2) − D0 ≥ +0,15, IC > 0", f(gA), gA[0] >= .15 and gA[1] > 0)
print("\n== ÉTAPE B — rétention (désaccord = %s ; eq+and) :" % kbest)
for m in ("R0", "R1", "R2", "VS"): print("   %-3s conservation (corps) %s ; top-1 %s ; AUC %s ; familles %.1f/%.1f ; modèles %.1f ; mémoire %.0f ko ; secondes registre %.2f" % (m, f(ci([float(r["main"]["regs"][m]["retained_body"]) for r in ALL])), f(ci([top1(r, m, kbest) for r in ALL])), f(ci([auc(r, m, kbest) for r in ALL])),
      np.mean([r["main"]["regs"][m]["n_fam"] for r in ALL]), np.mean([r["main"]["regs"][m]["n_fam_all"] or 0 for r in ALL]), np.mean([r["main"]["regs"][m]["n_models"] for r in ALL]), np.mean([r["main"]["regs"][m]["mem_bytes"] or 0 for r in ALL]) / 1e3, np.mean([r["main"]["regs"][m]["secs"] for r in ALL])))
d1 = ci([float(r["main"]["regs"]["R1"]["retained_body"]) - float(r["main"]["regs"]["R0"]["retained_body"]) for r in ALL]); d2 = ci([float(r["main"]["regs"]["R2"]["retained_body"]) - float(r["main"]["regs"]["R0"]["retained_body"]) for r in ALL]); r2 = ci([float(r["main"]["regs"]["R2"]["retained_body"]) for r in ALL])
mr = np.mean([r["main"]["regs"]["R2"]["mem_bytes"] for r in ALL]) / max(1, np.mean([r["main"]["regs"]["R0"]["mem_bytes"] for r in ALL]))
print("   R1 − R0 (troncature) : %s ; R2 − R0 : %s ; mémoire R2/R0 : %.2f" % (f(d1), f(d2), mr))
crit("B1 R1 − R0 ≥ +0,20, IC > 0 (troncature explicative)", f(d1), d1[0] >= .2 and d1[1] > 0)
crit("B2 R2 ≥ 0,80 et R2 − R0 ≥ +0,15 (IC > 0) et mémoire ≤ 3×R0", "R2 %s ; diff %s ; mém %.2f" % (f(r2), f(d2), mr), r2[0] >= .8 and d2[0] >= .15 and d2[1] > 0 and mr <= 3)
sel = ci([top1(r, "R2", kbest, True) for r in ALL]); print("   top-1 conditionnel à la présence de la bonne hypothèse (R2) : %s ; (R1) %s ; (R0) %s" % (f(sel), f(ci([top1(r, "R1", kbest, True) for r in ALL])), f(ci([top1(r, "R0", kbest, True) for r in ALL]))))
print("\n== ÉTAPE V — référence d'induction alternative (espace de versions exhaustif ≤3 littéraux, mêmes observations) :")
print("   règle correcte présente dans l'espace cohérent : eq %s ; and %s ; épuisement de budget (recherche incomplète) : %s ; nombre de règles cohérentes (moy.) %.0f" % (f(ci([float(r["main"]["vs"]["exists_correct_any"]) for r in eq])), f(ci([float(r["main"]["vs"]["exists_correct_any"]) for r in an])), f(ci([float(r["main"]["vs"].get("exhausted", False)) for r in ALL])), np.mean([r["main"]["vs"].get("n_rules", 0) for r in ALL])))
print("   génération moteur (corps) : %s ; VS − moteur : %s" % (f(ci([float(r["main"]["engine"]["generated_body"]) for r in ALL])), f(ci([float(r["main"]["vs"]["exists_correct_any"]) - float(r["main"]["engine"]["generated_body"]) for r in ALL]))))
gv = ci([top1(r, "VS", kbest) - top1(r, "R0", kbest) for r in ALL]); print("   top-1 VS − R0 : %s ; VS − R2 : %s" % (f(gv), f(ci([top1(r, "VS", kbest) - top1(r, "R2", kbest) for r in ALL]))))
crit("V1 VS : règle correcte dans l'espace exhaustif ≥ 0,90 et VS − moteur ≥ +0,20 (IC>0)", "", ci([float(r["main"]["vs"]["exists_correct_any"]) for r in ALL])[0] >= .9 and ci([float(r["main"]["vs"]["exists_correct_any"]) - float(r["main"]["engine"]["generated_body"]) for r in ALL])[0] >= .2 and ci([float(r["main"]["vs"]["exists_correct_any"]) - float(r["main"]["engine"]["generated_body"]) for r in ALL])[1] > 0)
crit("V2 top-1 VS − R0 ≥ +0,15, IC > 0", f(gv), gv[0] >= .15 and gv[1] > 0)
print("\n== INSUFFISANCE DU REGISTRE (§6 ; signaux autonomes) : S1 = aucune règle cohérente couvrant ≥ 80 % des positifs (VS vide) ; S3 = hold-out C5a′ (non rejoué ici) ; eq/and représentables, ctx non :")
s1 = lambda W: [float(r["main"]["vs"].get("n_rules", 0) == 0) for r in W]; print("   S1 : eq %s ; and %s ; ctx %s" % (f(ci(s1(eq))), f(ci(s1(an))), f(ci(s1(cx)))))
print("   règle correcte dans l'espace exhaustif (instrument) : ctx %s" % f(ci([float(r["main"]["vs"]["exists_correct_any"]) for r in cx])))
crit("R9′ S1 : ≥ 0,50 des mondes ctx et ≤ 0,20 des mondes eq+and", "", ci(s1(cx))[0] >= .5 and ci(s1(eq + an))[0] <= .2)
print("\n== RÉFÉRENCES POUR C5b (fonctionnelles, corps ; meilleure condition parmi R0/R1/R2/VS × D0/D1/D2 sur eq, choisie sur la moyenne du top-1) :")
combos = [(m, k) for m in ("R0", "R2", "VS") for k in ("D0", "D1", "D2")]; bm, bk = max(combos, key=lambda c: np.nanmean([top1(r, c[0], c[1]) for r in eq])); print("   meilleure condition :", bm, bk)
g = ci([float(r["main"]["engine"]["generated_body"]) for r in eq]); gvs = ci([float(r["main"]["vs"]["exists_correct_any"]) for r in eq]); ret = ci([float(r["main"]["regs"][bm]["retained_body"]) for r in eq]); t1 = ci([top1(r, bm, bk) for r in eq]); au = ci([auc(r, bm, bk) for r in eq])
crit("Réf. génération ≥ 0,90 (moteur) ", f(g), g[0] >= .9); crit("Réf. génération ≥ 0,90 (espace exhaustif VS, diagnostic)", f(gvs), gvs[0] >= .9)
crit("Réf. conservation ≥ 0,80 (meilleure condition)", f(ret), ret[0] >= .8); crit("Réf. top-1 ≥ 0,60 (meilleure condition)", f(t1), t1[0] >= .6); crit("Réf. AUC ≥ 0,70 (meilleure condition)", f(au), au[0] >= .7)
gh = ci([top1(r, bm, bk) - rnd(r) for r in ALL]); crit("Gain sur le hasard ≥ +0,20, IC > 0 (meilleure condition)", f(gh), gh[0] >= .2 and gh[1] > 0)
th = TH[bm + "/" + bk]; fa_ = ci([fa(r, bm, bk) for r in eq]); rc = ci([np.mean([x["maxD"] >= th for x, d in zip(S(r, bm, bk), r["main"]["dis_any"]) if d] or [np.nan]) for r in eq]); tc = ci([np.mean([x["top1"] for x, d in zip(S(r, bm, bk), r["main"]["dis_any"]) if d and x["maxD"] >= th] or [np.nan]) for r in eq])
crit("Abstention : fausses annonces ≤ 0,20", f(fa_), fa_[0] <= .2); crit("Abstention : rappel ≥ 0,40", f(rc), rc[0] >= .4); crit("Abstention : top-1 conditionnel à l'engagement ≥ 0,60", f(tc), tc[0] >= .6)
fam = json.load(open("results-fam.json")); leak = all(r["leak_identical"] for r in fam); o = np.nanmean([r["FAM12_order"]["same_top_action"] for r in fam]); rn = np.nanmean([r["FAM12_rename"]["same_top_action"] for r in fam])
k = [r["FAM01_06"] for r in fam]; inv = all(np.nanmean([x[kk]["action_changed"] for x in k if kk in x]) <= .02 and np.nanmean([x[kk]["maxD_shift"] for x in k if kk in x]) <= 1e-6 for kk in ("best_fam", "worst_fam", "best_famcx", "worst_famcx"))
crit("Fuite : registres identiques (nouvelles graines)", "%d/%d" % (sum(r["leak_identical"] for r in fam), len(fam)), leak); crit("Invariance duplication (fam)", "", inv); crit("Invariance ordre/renommage ≥ 0,95", "%.3f/%.3f" % (o, rn), o >= .95 and rn >= .95)
need = [k for k in out if k.startswith(("Réf. génération ≥ 0,90 (moteur)", "Réf. conservation", "Réf. top-1", "Réf. AUC", "Gain", "Abstention", "Fuite", "Invariance"))]
print("\nPASSAGE C5b :", all(out[k] for k in need)); print("non satisfaits :", [k[:48] for k in need if not out[k]])
print("\n== Calcul : moteur (mine_all) %.1f s ; VS %.1f s ; évaluations moteur %.0f ; VS %.0f" % (np.mean([r["main"]["engine"]["secs"] for r in ALL]), np.mean([r["main"]["vs"]["secs"] for r in ALL]), np.mean([r["main"]["engine"]["evals"] for r in ALL]), np.mean([r["main"]["vs"]["evals"] for r in ALL])))
print("== Par T (eq) conservation R0/R2/VS (corps) :", {t: tuple(round(np.mean([r["main"]["regs"][m]["retained_body"] for r in eq if r["T"] == t]), 2) for m in ("R0", "R2", "VS")) for t in ("col", "shpr", "ori")})
