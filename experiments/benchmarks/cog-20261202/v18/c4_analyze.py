"""Analyse préenregistrée de C4 (PREREGISTRATION_V18_C4.md). Unité = environnement ; IC95 % bootstrap 10 000."""
import json, os, collections
import numpy as np
rng = np.random.default_rng(1804)
rows = [json.loads(l) for l in open("results-c4-run.jsonl")]
PRIM = {r["env"] for r in rows if r["env"].split("-")[0] in ("01", "02", "04", "08", "12")}; REG = {r["env"] for r in rows if r["env"].split("-")[0] in ("06", "16")}
CONDS = ("A0", "A", "B3", "A4", "A15", "Bm", "C", "Cx", "D", "E", "F", "O")
def ci(x, B=10000):
    x = np.array([v for v in x if v == v], float)
    if len(x) == 0: return float("nan"), float("nan"), float("nan")
    m = [rng.choice(x, len(x)).mean() for _ in range(B)]; return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def ok(r, key="Q", pos="n_pos", neg="n_neg"): return r[pos] >= 5 and r[neg] >= 5 and r.get(key, float("nan")) == r.get(key, float("nan"))
def val(c, envs, key="Q", pos="n_pos", neg="n_neg"):
    d = collections.defaultdict(list)
    for r in rows:
        if r["cond"] == c and r["env"] in envs and ok(r, key, pos, neg): d[r["env"]].append(r[key])
    return {e: float(np.mean(v)) for e, v in d.items() if len(v) >= 2}
def vd(name, a, b, thr, envs, minenv, key="Q", second=None):
    A = val(a, envs, key); B = val(b, envs, key); ks = sorted(set(A) & set(B)); d = [A[k] - B[k] for k in ks]; m, lo, hi = ci(d); stat = lo > 0; thr_ok = m >= thr and lo > 0
    st = ("SEUIL ATTEINT" if thr_ok else "seuil non atteint") + (" (IC>0)" if stat else " (IC∋0)")
    if len(ks) < minenv: st = "NON ÉVALUABLE (n=%d < %d) [mécanique : %s]" % (len(ks), minenv, st)
    print("  %-46s n=%2d  %+.3f [%+.3f ; %+.3f] seuil %+.2f -> %s" % (name, len(ks), m, lo, hi, thr, st)); return len(ks) >= minenv and thr_ok
print("lignes :", len(rows), "| primaire :", len(PRIM), "environnements ; régimes :", len(REG))
for label, envs, mn in (("PRIMAIRE (succ constant)", PRIM, 12), ("SECONDAIRE (régimes)", REG, 3)):
    print("\n==", label, "== Q moyen sur la tranche (y_loc), environnements évaluables")
    print("  " + "  ".join("%s %.3f(n=%d)" % (c, np.mean(list(val(c, envs).values())) if val(c, envs) else float("nan"), len(val(c, envs))) for c in CONDS))
    print("  Q ≥ 0,85 : " + "  ".join("%s %d/%d" % (c, sum(v >= .85 for v in val(c, envs).values()), len(val(c, envs))) for c in CONDS))
    print(" Hypothèses")
    h1 = vd("H4-1 C − A (décomposition, budget égal)", "C", "A", .10, envs, mn); h2 = vd("H4-2 C − A4 (contre budget ×4)", "C", "A4", .05, envs, mn); h3 = vd("H4-3 C − Bm (jointe contre marginale)", "C", "Bm", .05, envs, mn)
    h4 = vd("H4-4 D − C (pool corrigé, Q)", "D", "C", .05, envs, mn); h5 = vd("H4-5 E − C (rééquilibrage)", "E", "C", .05, envs, mn)
    h6a = vd("H4-6a F − B3", "F", "B3", .05, envs, mn); h6b = vd("H4-6b F − A", "F", "A", .10, envs, mn)
    for a, b, nm in (("Cx", "C", "Cx − C (budget multiplié)"), ("Cx", "A", "Cx − A"), ("B3", "A", "B3 − A (rééquilibrage C3)"), ("A4", "A", "A4 − A"), ("A15", "A", "A15 − A"), ("A", "A0", "A − A0 (correctif d'étiquette et d'identité)"), ("O", "A", "O − A (écart privilégié)"), ("Bm", "A", "Bm − A")): vd("(info) " + nm, a, b, 0, envs, mn)
    qF = val("F", envs); f85 = np.mean([v >= .85 for v in qF.values()]) if qF else float("nan"); print("  H4-6c Q(F) ≥ 0,85 dans %.0f %% (seuil 50 %%, n=%d) -> %s" % (100 * f85, len(qF), "SEUIL ATTEINT" if f85 >= .5 and len(qF) >= mn else "seuil non atteint"))
    # effets principaux
    q = {c: val(c, envs) for c in ("C", "D", "E", "F")}; ks = sorted(set.intersection(*[set(v) for v in q.values()]))
    if ks:
        mp = [(q["D"][k] + q["F"][k]) / 2 - (q["C"][k] + q["E"][k]) / 2 for k in ks]; mr = [(q["E"][k] + q["F"][k]) / 2 - (q["C"][k] + q["D"][k]) / 2 for k in ks]; it = [q["F"][k] - q["D"][k] - q["E"][k] + q["C"][k] for k in ks]
        print("  ablation 2×2 : effet principal du pool %+.3f [%+.3f ; %+.3f] ; du rééquilibrage %+.3f [%+.3f ; %+.3f] ; interaction %+.3f [%+.3f ; %+.3f] (n=%d)" % (*ci(mp), *ci(mr), *ci(it), len(ks)))
    # G
    QA = val("A", envs); QO = val("O", envs); print("  Écart comblé G = (Q − Q_A)/(Q_O − Q_A), défini si Q_O − Q_A ≥ 0,15 (par environnement) :")
    for c in ("B3", "A4", "Bm", "C", "Cx", "D", "E", "F"):
        Qc = val(c, envs); ks = [k for k in QA if k in QO and k in Qc and QO[k] - QA[k] >= .15]; g = [(Qc[k] - QA[k]) / (QO[k] - QA[k]) for k in ks]
        print("    %-3s G = %+.2f [%+.2f ; %+.2f] (n=%d)%s" % (c, *ci(g), len(ks), "  <- seuil G(F) ≥ 0,50 : %s" % ("ATTEINT" if c == "F" and ci(g)[0] >= .5 and len(ks) >= mn else "non atteint") if c == "F" else ""))
    # autres événements
    print("  Autres événements (hors cibles conditionnelles) : Q_autres moyen / exactitude : " + "  ".join("%s %.2f/%.2f" % (c, np.nanmean([r["Q_other"] for r in rows if r["cond"] == c and r["env"] in envs]), np.nanmean([r["acc_other"] for r in rows if r["cond"] == c and r["env"] in envs])) for c in CONDS))
    QoA = val("A", envs, "Q_other", "n_other", "n_other"); QoF = val("F", envs, "Q_other", "n_other", "n_other"); ks = sorted(set(QoA) & set(QoF)); dd = [QoF[k] - QoA[k] for k in ks]
    print("  Non-destruction : Q_autres(F) − Q_autres(A) = %+.3f [%+.3f ; %+.3f] (seuil ≥ −0,05) -> %s ; Q_autres(O) − Q_autres(A) = %+.3f" % (*ci(dd), "SEUIL ATTEINT" if ci(dd)[0] >= -.05 else "non atteint", ci([ (val('O', envs, 'Q_other', 'n_other', 'n_other').get(k, float('nan')) - QoA[k]) for k in ks])[0]))
    # règles, budgets, audit
    print("  Règles et ressources par condition : relationnelle ; attribut d'appariement seul ; leurre seul ; évaluations totales ; problèmes ; temps")
    for c in CONDS:
        rr = [r for r in rows if r["cond"] == c and r["env"] in envs]
        print("    %-3s %.2f ; %.2f ; %.2f ; %7.0f ; %.1f ; %.0f s ; budgets %s" % (c, np.mean([r["has_rel"] for r in rr]), np.mean([r["rel_P"] for r in rr]), np.mean([r["rel_Q"] for r in rr]), np.mean([r["evals"] for r in rr]), np.mean([r["nprob"] for r in rr]), np.mean([r["time"] for r in rr]), sorted({tuple(r["budgets"][:2]) for r in rr})[:2]))
    print("  Audit par étapes (règle correcte : représentable → dans le pool → évaluée → conservée → sélectionnée) :")
    for c in CONDS:
        au = [r["audit"] for r in rows if r["cond"] == c and r["env"] in envs and "audit" in r]; rp = [a for a in au if a.get("representable")]
        if rp: print("    %-3s n=%3d représentable %.2f | pool %.2f | évaluée %.2f | conservée %.2f | sélectionnée %.2f" % (c, len(au), len(rp) / len(au), np.mean([a["in_pool"] for a in rp]), np.mean([a["evaluated"] for a in rp]), np.mean([a["kept"] for a in rp]), np.mean([a["selected"] for a in rp])))
    gj = [r for r in rows if r["cond"] == "C" and r["env"] in envs and "gate_complete" in r]
    if gj: print("  Validité de la décomposition (classe modale des ouvertures) : complétude %.2f ; précision %.2f ; classes par environnement %.1f" % (np.mean([r["gate_complete"] for r in gj]), np.mean([r["gate_precise"] for r in gj]), np.mean([r["nprob"] for r in gj])))
    for c in ("A", "C", "F"):
        a = val(c, envs, "Q_lv01"); b = val(c, envs, "Q_lv2p"); ks = sorted(set(a) & set(b)); print("  généralisation entre niveaux %s : Q(niv ≥ 2) − Q(niv 0-1) = %+.3f [%+.3f ; %+.3f] (n=%d)" % (c, *ci([b[k] - a[k] for k in ks]), len(ks)))
print("\n== Régimes, sous-tranche succ ≠ 0 ==")
for c in CONDS:
    v = val(c, REG, "Q_succ1", "n_pos_succ1", "n_neg_succ1"); print("  %-3s Q(succ≠0) %.3f (n=%d ; ≥ 3 requis)" % (c, np.mean(list(v.values())) if v else float("nan"), len(v)))
if os.path.exists("c4-synth.json"):
    S = json.load(open("c4-synth.json")); print("\n== Généralisation, mondes minimaux (12 graines) ==")
    for k in ("transfer", "decoy"): print("  %s : " % k + "  ".join("%s %.3f" % (c, np.nanmean([r[k + "_" + c] for r in S])) for c in ("A", "C", "Cx")))
    print("  critère : Q(C, transfert) ≥ Q(A, transfert) − 0,05 -> %s" % ("SEUIL ATTEINT" if np.nanmean([r["transfer_C"] for r in S]) >= np.nanmean([r["transfer_A"] for r in S]) - .05 else "non atteint"))
