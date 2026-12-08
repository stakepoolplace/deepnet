"""Analyse préenregistrée de C3 (PREREGISTRATION_V18_C3.md). Unité = environnement ; IC95 % bootstrap 10 000."""
import json, os, collections
import numpy as np
rng = np.random.default_rng(1803)
def rd(f): return [json.loads(l) for l in open(f)] if os.path.exists(f) else []
run = rd("results-c3-run.jsonl"); ceil = [r for r in rd("results-c3-ceil.jsonl") if "error" not in r]; aud = [r for r in rd("results-c3-audit.jsonl") if "env" in r]
PRIM = {e for e in {r["env"] for r in run} if e.split("-")[0] in ("01", "02", "04", "08", "12")}; REG = {e for e in {r["env"] for r in run} if e.split("-")[0] in ("06", "16")}
def ci(x, B=10000):
    x = np.array([v for v in x if v == v], float)
    if len(x) == 0: return float("nan"), float("nan"), float("nan")
    m = [rng.choice(x, len(x)).mean() for _ in range(B)]; return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def okr(r, key="Q", pos="n_pos", neg="n_neg"): return r[pos] >= 5 and r[neg] >= 5 and r.get(key, float("nan")) == r.get(key, float("nan"))
def val(cond, N, envs, key="Q", pos="n_pos", neg="n_neg"):
    d = collections.defaultdict(list)
    for r in run:
        if r["cond"] == cond and r["N"] == N and r["env"] in envs and okr(r, key, pos, neg): d[r["env"]].append(r[key])
    return {e: float(np.mean(v)) for e, v in d.items() if len(v) >= 2}
def verdict(name, a, b, thr, envs, N=400, minenv=12, ka="Q", extra=True):
    A = val(a, N, envs); B = val(b, N, envs); ks = sorted(set(A) & set(B)); d = [A[k] - B[k] for k in ks]; m, lo, hi = ci(d); mech = m >= thr and lo > 0
    st = ("CONFIRMEE" if mech else "REFUTEE") if len(ks) >= minenv else "NON ÉVALUABLE (n=%d < %d) [verdict mécanique : %s]" % (len(ks), minenv, "CONFIRMEE" if mech else "REFUTEE")
    print("  %-40s n=%2d  %+.3f [%+.3f ; %+.3f]  seuil %+.2f -> %s" % (name, len(ks), m, lo, hi, thr, st)); return len(ks) >= minenv and mech
print("lignes :", len(run), "| ensemble primaire (succ constant) :", len(PRIM), "environnements ; régimes :", len(REG))
for label, envs in (("PRIMAIRE (succ constant)", PRIM), ("SECONDAIRE (régimes, tâches 6 et 16)", REG)):
    print("\n==", label, "== Q moyen par condition et N (environnements évaluables)")
    for N in (100, 400):
        print("  N=%d : " % N + "  ".join("%s %.3f(n=%d)" % (c, np.mean(list(val(c, N, envs).values())) if val(c, N, envs) else float("nan"), len(val(c, N, envs))) for c in ("C00", "C10", "C01", "C11", "W", "B", "GATE")))
    mn = 12 if label.startswith("PRIM") else 3
    print(" Hypothèses (N=400)")
    hOa = verdict("H-O(a) GATE − C00", "GATE", "C00", .15, envs, minenv=mn); hOb = verdict("H-O(b) C10 − C00", "C10", "C00", .10, envs, minenv=mn)
    hS = verdict("H-S    C01 − C00 (effet de S)", "C01", "C00", .05, envs, minenv=mn); hD = verdict("H-D    B − C00", "B", "C00", .10, envs, minenv=mn); hR = verdict("H-R    W − C00", "W", "C00", .05, envs, minenv=mn)
    verdict("(info) C11 − C00", "C11", "C00", .0, envs, minenv=mn); verdict("(info) GATE − C11", "GATE", "C11", .0, envs, minenv=mn)
    q = {c: val(c, 400, envs) for c in ("C00", "C10", "C01", "C11")}; ks = sorted(set.intersection(*[set(v) for v in q.values()]))
    if ks:
        it = [q["C11"][k] - q["C10"][k] - q["C01"][k] + q["C00"][k] for k in ks]; mo = [(q["C10"][k] + q["C11"][k]) / 2 - (q["C00"][k] + q["C01"][k]) / 2 for k in ks]; ms = [(q["C01"][k] + q["C11"][k]) / 2 - (q["C00"][k] + q["C10"][k]) / 2 for k in ks]
        print("  effet principal de O %+.3f [%+.3f ; %+.3f] ; de S %+.3f [%+.3f ; %+.3f] ; interaction O×S %+.3f [%+.3f ; %+.3f] (n=%d)" % (*ci(mo), *ci(ms), *ci(it), len(ks)))
    # H-F
    qc = val("C11", 400, envs); f85 = np.mean([v >= .85 for v in qc.values()]) if qc else float("nan")
    rows = [r for r in run if r["cond"] == "C11" and r["N"] == 400 and r["env"] in envs and r["has_rel"]]; sp = np.mean([r["rel_P"] for r in rows]) if rows else float("nan"); sq = np.mean([r["rel_Q"] for r in rows]) if rows else float("nan")
    sds = []
    for e in envs:
        v = [r["Q"] for r in run if r["cond"] == "C11" and r["N"] == 400 and r["env"] == e and okr(r) and not (r["tpr"] == 0 or r["tnr"] == 0)]
        if len(v) >= 2: sds.append(float(np.std(v)))
    hF = len(qc) >= mn and f85 >= .5 and sp >= .7 and sq <= .15 and (np.median(sds) <= .10 if sds else False)
    print("  H-F  C11 : Q ≥ 0,85 dans %.0f %% (n=%d ; seuil 50 %%) ; règles à égalité n=%d : attribut d'appariement %.2f (≥ 0,70), leurre seul %.2f (≤ 0,15) ; écart-type médian %.3f (≤ 0,10) -> %s" % (100 * f85, len(qc), len(rows), sp, sq, np.median(sds) if sds else float("nan"), "CONFIRMEE" if hF else ("REFUTEE" if len(qc) >= mn else "NON ÉVALUABLE")))
    print("  répartition Q ≥ 0,85 :", {c: "%d/%d" % (sum(v >= .85 for v in val(c, 400, envs).values()), len(val(c, 400, envs))) for c in ("C00", "C10", "C01", "C11", "W", "B", "GATE")})
    for c in ("C00", "C10", "C01", "C11", "W", "B", "GATE"):
        rr = [r for r in run if r["cond"] == c and r["N"] == 400 and r["env"] in envs]
        if rr: print("   %-5s TPR %.2f TNR %.2f couverture %.2f | règle relationnelle %.2f ; attribut d'appariement %.2f ; leurre seul %.2f ; littéral positionnel parasite %.2f | évaluations %.0f ; temps %.1f s ; part de poids des portes %.2f (fréquence %.2f)" % (c, np.nanmean([r["tpr"] for r in rr]), np.nanmean([r["tnr"] for r in rr]), np.mean([r["cov"] for r in rr]), np.mean([r["has_rel"] for r in rr]), np.mean([r["rel_P"] for r in rr]), np.mean([r["rel_Q"] for r in rr]), np.mean([r["spur"] for r in rr]), np.mean([r["evals"] for r in rr]), np.mean([r["time"] for r in rr]), np.mean([r["wshare_gate"] for r in rr]), np.mean([r["freq_gate"] for r in rr])))
    spC = np.mean([r["spur"] for r in run if r["cond"] == "C01" and r["N"] == 400 and r["env"] in envs and r["has_rel"]] or [float("nan")]); spB = np.mean([r["spur"] for r in run if r["cond"] == "C00" and r["N"] == 400 and r["env"] in envs and r["has_rel"]] or [float("nan")])
    print("  H-S (volet parasites) : part de règles relationnelles à littéral positionnel : C01 %.2f contre C00 %.2f (seuil : C01 ≤ C00 − 0,05) -> %s" % (spC, spB, "CONFIRMEE" if spC <= spB - .05 else "REFUTEE"))
    # courbe
    for c in ("C00", "C11"):
        a = val(c, 100, envs); b = val(c, 400, envs); ks = sorted(set(a) & set(b)); print("  courbe %s : Q(100) %.3f → Q(400) %.3f ; N* = %s" % (c, np.mean([a[k] for k in ks]) if ks else float("nan"), np.mean([b[k] for k in ks]) if ks else float("nan"), next((N for N, v in ((100, a), (400, b)) if v and np.median(list(v.values())) >= .85), "non atteint")))
# régimes : sous-tranche succ≠0
print("\n== Régimes, sous-tranche succ ≠ 0 (N=400) ==")
for c in ("C00", "C10", "C01", "C11", "GATE"):
    v = val(c, 400, REG, "Q_succ1", "n_pos_succ1", "n_neg_succ1"); print("  %-5s Q(succ≠0) %.3f (n=%d ; évaluable si ≥ 3)" % (c, np.mean(list(v.values())) if v else float("nan"), len(v)))
# R et audit
Rv = collections.defaultdict(list)
for r in ceil:
    if r["R"] == r["R"]: Rv[r["env"]].append(r["R"])
Rv = {e: float(np.mean(v)) for e, v in Rv.items() if len(v) >= 2 and e in PRIM}; qc = val("C11", 400, PRIM)
print("\nR (plafond de représentabilité, primaire) : moyenne %.3f ; ≥ 0,90 dans %.0f %% (n=%d) ; R − C11 = %+.3f [%+.3f ; %+.3f]" % (np.mean(list(Rv.values())) if Rv else float("nan"), 100 * np.mean([v >= .9 for v in Rv.values()]) if Rv else float("nan"), len(Rv), *ci([Rv[k] - qc[k] for k in Rv if k in qc])))
cat = collections.Counter(r["cat"].split(" ")[0] for r in aud if r["env"] in PRIM and "cat" in r); n = sum(cat.values())
print("Audit C00 (primaire, %d couples environnement×graine) : " % n + ", ".join("%s : %d (%.0f %%)" % (k, v, 100 * v / n) for k, v in sorted(cat.items())) if n else "audit : aucune ligne")
# dissociation
if os.path.exists("c3-dissoc.json"):
    D = json.load(open("c3-dissoc.json")); f = lambda c, k: float(np.nanmean([r[c][k] for r in D]))
    print("\n== Dissociation (mondes minimaux, %d graines) ==" % len(D))
    for c in ("C00", "C10", "C01", "C11"): print("  %s : Q phase 1 %.2f ; Q phases 1+2 %.2f ; explications avec poids ≥ 0,2 après phase 1 : %.2f ; poids couleur+position après phase 2 : %.2f ; poids forme : %.2f" % (c, f(c, "Q_phase1"), f(c, "Q_phase12"), f(c, "rival1"), f(c, "lure2"), f(c, "forme2")))
    pq = float(np.nanmean([r["pos_C11"]["Q"] for r in D])); pp = float(np.mean([r["pos_C11"]["positional"] for r in D]))
    print("  H-X1 (≥ 1,5 explications ≥ 0,2) : %.2f -> %s ; H-X2 (Q ≥ 0,90 et poids parasites ≤ 0,15) : Q %.2f, poids %.2f -> %s ; H-X3 (position pertinente : Q ≥ 0,85 et conservée ≥ 70 %%) : Q %.2f, conservée %.2f -> %s" % (f("C11", "rival1"), "CONFIRMEE" if f("C11", "rival1") >= 1.5 else "REFUTEE", f("C11", "Q_phase12"), f("C11", "lure2"), "CONFIRMEE" if f("C11", "Q_phase12") >= .9 and f("C11", "lure2") <= .15 else "REFUTEE", pq, pp, "CONFIRMEE" if pq >= .85 and pp >= .7 else "REFUTEE"))
