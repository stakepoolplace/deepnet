"""Analyse préenregistrée de C2 (PREREGISTRATION_V18_C2.md §5-6). Unité = environnement ; IC95 % bootstrap 10 000 ; évaluabilité distincte du verdict mécanique."""
import json, os, collections, math
import numpy as np
rng = np.random.default_rng(18)
def rd(f): return [json.loads(l) for l in open(f)] if os.path.exists(f) else []
main = rd("results-c2-main.jsonl"); o1 = rd("results-c2-o1.jsonl"); rand = rd("results-c2-rand.jsonl"); ceil = [r for r in rd("results-c2-ceil.jsonl") if "error" not in r]; state = rd("results-c2-state.jsonl"); seq = [r for r in rd("results-c2-seq.jsonl") if "error" not in r]; unl = [r for r in rd("results-c2-unlock.jsonl") if "error" not in r]
errs = [r for f in ("ceil", "state", "unlock", "seq") for r in rd("results-c2-%s.jsonl" % f) if "error" in r]
def ci(x, B=10000):
    x = np.array([v for v in x if v == v], float)
    if len(x) == 0: return float("nan"), float("nan"), float("nan")
    m = [rng.choice(x, len(x)).mean() for _ in range(B)]; return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def envval(rows, cond, N, key="Q", pos="n_pos", neg="n_neg"):
    d = collections.defaultdict(list)
    for r in rows:
        if r["cond"] == cond and r["N"] == N and r.get(key, float("nan")) == r.get(key, float("nan")) and r.get(pos, 0) >= 5 and r.get(neg, 0) >= 5: d[r["env"]].append(r[key])
    return {e: float(np.mean(v)) for e, v in d.items() if len(v) >= 2}
def diff(a, b):
    ks = sorted(set(a) & set(b)); return [a[k] - b[k] for k in ks], ks
def verdict(name, d, thr, minenv=12):
    m, lo, hi = ci(d)
    if len(d) < minenv: print("  %-44s n=%2d  %+.3f [%+.3f ; %+.3f]  -> NON ÉVALUABLE (< %d environnements)%s" % (name, len(d), m, lo, hi, minenv, " [verdict mécanique : %s]" % ("CONFIRMEE" if m >= thr and lo > 0 else "REFUTEE")))
    else: print("  %-44s n=%2d  %+.3f [%+.3f ; %+.3f]  -> %s" % (name, len(d), m, lo, hi, "CONFIRMEE" if m >= thr and lo > 0 else "REFUTEE"))
    return len(d) >= minenv and m >= thr and lo > 0
print("erreurs de tâches :", [(r["env"], r["error"][:60]) for r in errs]); print("environnements EXU dans main :", len({r["env"] for r in main}), "| lignes", len(main))
Q = {c: {N: envval(main, c, N) for N in (10, 20, 50, 100, 200, 400)} for c in ("P0-L0", "P1-L0", "P0-L1", "P1-L1")}
print("\nCourbes d'acquisition (Q moyen sur environnements évaluables ; n) — graines moyennées")
for c in Q: print("  %-6s " % c + "  ".join("N=%-3d %.3f(n=%d)" % (N, np.mean(list(Q[c][N].values())) if Q[c][N] else float("nan"), len(Q[c][N])) for N in Q[c]))
print("\nH1 effet de la perception / H1b effet du langage / interaction (N=400)")
d1, k1 = diff(Q["P1-L1"][400], Q["P0-L1"][400]); h1 = verdict("H1  P1-L1 − P0-L1", d1, .10)
d1b, _ = diff(Q["P1-L1"][400], Q["P1-L0"][400]); h1b = verdict("H1b P1-L1 − P1-L0", d1b, .10)
dp0, _ = diff(Q["P1-L0"][400], Q["P0-L0"][400]); dp1, _ = diff(Q["P1-L1"][400], Q["P0-L1"][400]); ks = sorted(set(Q["P1-L0"][400]) & set(Q["P0-L0"][400]) & set(Q["P1-L1"][400]) & set(Q["P0-L1"][400]))
inter = [(Q["P1-L1"][400][k] - Q["P0-L1"][400][k]) - (Q["P1-L0"][400][k] - Q["P0-L0"][400][k]) for k in ks]; print("  interaction (P1−P0 | L1) − (P1−P0 | L0) = %+.3f [%+.3f ; %+.3f] n=%d (sans seuil)" % (*ci(inter), len(inter)))
print("  perception sous L0 : P1-L0 − P0-L0 = %+.3f [%+.3f ; %+.3f]" % ci(dp0))
q4 = Q["P1-L1"][400]; sd = collections.defaultdict(list)
for r in main:
    if r["cond"] == "P1-L1" and r["N"] == 400 and r.get("Q", float("nan")) == r.get("Q", float("nan")) and r["n_pos"] >= 5 and r["n_neg"] >= 5: sd[r["env"]].append(r["Q"])
sds = [float(np.std(v)) for v in sd.values() if len(v) >= 2]
f2 = np.mean([v >= .85 for v in q4.values()]) if q4 else float("nan"); h2 = len(q4) >= 12 and f2 >= .6 and np.median(sds) <= .10
print("H2 induction fiable : Q(P1-L1,400) ≥ 0,85 dans %.0f %% (n=%d ; seuil 60 %%) ; écart-type médian entre graines %.3f (seuil 0,10) -> %s" % (100 * f2, len(q4), np.median(sds) if sds else float("nan"), "CONFIRMEE" if h2 else ("REFUTEE" if len(q4) >= 12 else "NON ÉVALUABLE")))
cl = collections.Counter(r["attrcls"] for r in main if r["cond"] == "P1-L1" and r["N"] == 400 and r["attrcls"] != "none"); tot = sum(cl.values())
sP = cl["P"] / tot if tot else float("nan"); sQ = cl["Q"] / tot if tot else float("nan"); h3 = tot and sP >= .70 and sQ <= .15
print("H3 attribut : règles P1-L1 N=400 avec égalité (n=%d) : exclusivement pairing %.2f (seuil 0,70), exclusivement leurre %.2f (seuil ≤ 0,15) ; détail %s ; sans égalité %d -> %s" % (tot, sP, sQ, dict(cl), sum(1 for r in main if r["cond"] == "P1-L1" and r["N"] == 400 and r["attrcls"] == "none"), "CONFIRMEE" if h3 else "REFUTEE"))
Rv = collections.defaultdict(list)
for r in ceil: Rv[r["env"]].append(r["R"]) if r["R"] == r["R"] else None
Rv = {e: float(np.mean(v)) for e, v in Rv.items() if len(v) >= 2}; fR = np.mean([v >= .9 for v in Rv.values()]) if Rv else float("nan")
d4, _ = diff(Rv, q4); m4 = ci(d4); h4 = len(Rv) >= 12 and fR >= .7 and m4[0] >= .10 and m4[1] > 0
print("H4 écart d'induction : R ≥ 0,90 dans %.0f %% (n=%d ; seuil 70 %%) ; R − Q(P1-L1,400) = %+.3f [%+.3f ; %+.3f] n=%d -> %s" % (100 * fR, len(Rv), *m4, len(d4), "CONFIRMEE" if h4 else ("REFUTEE" if len(Rv) >= 12 else "NON ÉVALUABLE")))
O1 = {r["env"]: r["Q"] for r in o1 if r.get("Q", float("nan")) == r.get("Q", float("nan")) and r["n_pos"] >= 5 and r["n_neg"] >= 5}
d5, _ = diff(O1, q4); h5 = verdict("H5  P1-O1(N=2000) − P1-L1(N=400) [situation C]", d5, .10)
med = {N: (float(np.median(list(Q["P1-L1"][N].values()))) if Q["P1-L1"][N] else float("nan")) for N in Q["P1-L1"]}; nstar = next((N for N in sorted(med) if med[N] >= .85), None)
print("  Q médian P1-L1 par N :", {N: round(v, 3) for N, v in med.items()}, "| N* (médiane ≥ 0,85) =", nstar)
stab = collections.defaultdict(dict)
for r in main:
    if r["cond"] == "P1-L1": stab[(r["env"], r["seed"])][r["N"]] = r["rules"][0] if r["rules"] else ""
nst = []; same = []
for k, v in stab.items():
    Ns = sorted(v); fin = v[Ns[-1]]; n_ = next((N for i, N in enumerate(Ns) if all(v[M] == fin for M in Ns[i:])), Ns[-1]); nst.append(n_)
print("  N de stabilisation de la règle principale (P1-L1) : médiane %s ; répartition %s" % (np.median(nst) if nst else None, dict(collections.Counter(nst))))
byenv = collections.defaultdict(set)
for r in main:
    if r["cond"] == "P1-L1" and r["N"] == 400 and r["rules"]: byenv[r["env"]].add(r["rules"][0])
print("  stabilité entre graines (N=400) : part d'environnements à règle principale identique : %.2f" % np.mean([len(v) == 1 for v in byenv.values()]))
for c in ("P1-L1",):
    ev = [r for r in main if r["cond"] == c and r["N"] == 400]; print("  coûts P1-L1 N=400 : évaluations moyennes %.0f ; littéraux candidats %.0f ; attributs %d ; temps moyen %.1f s ; TPR moyen %.2f ; TNR moyen %.2f ; couverture %.2f" % (np.mean([r["evals"] for r in ev]), np.mean([r["nlits"] for r in ev]), ev[0]["nattr"], np.mean([r["time"] for r in ev]), np.nanmean([r["tpr"] for r in ev]), np.nanmean([r["tnr"] for r in ev]), np.mean([r["cov"] for r in ev])))
    for N in (20, 100, 400):
        ev = [r for r in main if r["cond"] == c and r["N"] == N]; print("    N=%d : gate-événements dans l'entraînement %.1f (sur N) ; TPR %.2f ; TNR %.2f" % (N, np.mean([r["ntrain_gate"] for r in ev]), np.nanmean([r["tpr"] for r in ev]), np.nanmean([r["tnr"] for r in ev])))
RR = envval(rand, "P1-L1-rand", 400); dd = [abs(RR[e] - q4[e]) for e in RR if e in q4]
l01 = envval(main, "P1-L1", 400, "Q_lv01"); l2 = envval(main, "P1-L1", 400, "Q_lv2p"); dl = [l2[e] - l01[e] for e in l01 if e in l2]
print("H6 généralisation : médiane |Q mixte − Q aléatoire| = %.3f (n=%d ; seuil 0,10) ; Q(niv ≥ 2) − Q(niv 0-1) = %+.3f [%+.3f ; %+.3f] n=%d (seuil ≥ −0,10) -> %s" % (np.median(dd) if dd else float("nan"), len(dd), *ci(dl), len(dl), ("CONFIRMEE" if dd and len(dd) >= 12 and np.median(dd) <= .10 and ci(dl)[0] >= -.10 else "REFUTEE") if len(dd) >= 12 else "NON ÉVALUABLE"))
# H7
s1 = {}
dd7 = collections.defaultdict(list)
for r in main:
    if r["cond"] == "P1-L1" and r["N"] == 400 and r.get("Q_succ1", float("nan")) == r.get("Q_succ1", float("nan")) and r["n_pos_succ1"] >= 5 and r["n_neg_succ1"] >= 5: dd7[r["env"]].append(r["Q_succ1"])
s1 = {e: float(np.mean(v)) for e, v in dd7.items() if len(v) >= 2}
cs = collections.defaultdict(lambda: collections.defaultdict(list))
for r in ceil:
    if r["n_succ1"] and r["pos_succ1"] >= 5 and r["n_succ1"] - r["pos_succ1"] >= 5:
        for k in ("R_succ1", "Rreg_succ1", "Rmap_succ1"):
            if r[k] == r[k]: cs[k][r["env"]].append(r[k])
cm = {k: {e: float(np.mean(v)) for e, v in d.items() if len(v) >= 2} for k, d in cs.items()}
print("H7 régimes succ≠0 : environnements évaluables n=%d (minimum 3)" % len(s1), "| Q(P1-L1,400, succ≠0) moyen %.3f" % (np.mean(list(s1.values())) if s1 else float("nan")), "-> %s" % ("NON ÉVALUABLE" if len(s1) < 3 else ("CONFIRMEE" if np.mean(list(s1.values())) >= .8 else "REFUTEE")))
print("    contrôles privilégiés sur succ≠0 :", {k: (round(float(np.mean(list(v.values()))), 3), len(v)) for k, v in cm.items()}, "| D si Rreg ≥ 0,80 et moteur < 0,80 ; E si Rreg < 0,80 et Rmap ≥ 0,90")
# H8 / H9
ex = [r for r in state if "error" not in r and r["env"] in {r2["env"] for r2 in main}]; sq = [r for r in state if "error" not in r and r["env"] not in {r2["env"] for r2 in main}]
cov_ok = [r for r in ex if r["n_states_click"] >= 500 and r["n_multi_hist"] >= 20]
print("\nH9 suffisance de l'état instantané (EXU) : environnements couverts %d/%d (≥ 500 couples, ≥ 20 multi-historiques) ; régimes ≥ 2 dans %d environnements (minimum 5)" % (len(cov_ok), len(ex), sum(1 for r in ex if len(r["regimes"]) >= 2)))
print("    conflits instantanés (état perçu+clic, issue différente) : total %d dans %d environnements ; avec 2 clics d'historique : %d" % (sum(r["conflicts_inst"] for r in ex), sum(1 for r in ex if r["conflicts_inst"]), sum(r["conflicts_hist2"] for r in ex)))
print("    couverture moyenne : %.0f événements, %.0f couples distincts, %.0f répétés, %.0f à historiques multiples ; niveaux atteints %s" % (np.mean([r["n_events"] for r in ex]), np.mean([r["n_states_click"] for r in ex]), np.mean([r["n_repeated"] for r in ex]), np.mean([r["n_multi_hist"] for r in ex]), sorted({l for r in ex for l in r["levels"]})))
st9 = "NON ÉVALUABLE" if len(cov_ok) < 12 or sum(1 for r in ex if len(r["regimes"]) >= 2) < 5 else ("CONFIRMEE (0 conflit)" if sum(r["conflicts_inst"] for r in ex) == 0 else "REFUTEE (conflits : mémoire/état latent nécessaire)")
print("    H9 ->", st9)
for r in ex:
    if r["conflicts_inst"]: print("    exemple conflit", r["env"], r.get("example"))
uf = [r["unsep_frac"] for r in ex if r.get("slice_n", 0) >= 30 and r["unsep_frac"] == r["unsep_frac"]]; fu = np.mean([u <= .02 for u in uf]) if uf else float("nan")
print("H8 suffisance expressive de L1 (EXU) : fraction non séparable médiane %.3f ; ≤ 0,02 dans %.0f %% des environnements (n=%d ; seuil 80 %%) -> %s" % (np.median(uf) if uf else float("nan"), 100 * fu, len(uf), "NON ÉVALUABLE" if len(uf) < 12 else ("CONFIRMEE" if fu >= .8 else "REFUTEE (insuffisance exprimable)")))
for r in ex:
    if r.get("unsep_example") and r["unsep_frac"] > .02: print("    contre-exemple non séparable", r["env"], "frac %.3f" % r["unsep_frac"], r["unsep_example"]); break
# SEQ
print("\nH10 SEQ : environnements SEQ avec état/couverture :", len(sq), "| conflits instantanés total %d (%d environnements) | non séparable médian %.3f" % (sum(r["conflicts_inst"] for r in sq), sum(1 for r in sq if r["conflicts_inst"]), np.median([r["unsep_frac"] for r in sq if r.get("unsep_frac") == r.get("unsep_frac")]) if sq else float("nan")))
sv = collections.defaultdict(lambda: collections.defaultdict(list))
for r in seq:
    if r.get("n", 0) >= 5:
        sv[r["L"]]["acc"].append(r["acc"]); sv[r["L"]]["base"].append(r["base_majorite"]); sv[r["L"]]["Q"].append(r["Q"])
        for k, v in r.items():
            if k.startswith("s_") and v[0] >= 3: sv[r["L"]][k].append(v[1])
for L in ("L0", "L1"):
    if sv[L]: print("   %s : exactitude %.3f (base majorité %.3f) ; Q %.3f ; strates : %s" % (L, np.mean(sv[L]["acc"]), np.mean(sv[L]["base"]), np.nanmean(sv[L]["Q"]), {k[2:]: round(float(np.mean(v)), 2) for k, v in sv[L].items() if k.startswith("s_")}))
qs = np.nanmean(sv["L1"]["Q"]) if sv["L1"] else float("nan"); nseq = len({r["env"] for r in seq if r.get("n", 0) >= 5})
us = np.median([r["unsep_frac"] for r in sq if r.get("unsep_frac") == r.get("unsep_frac")]) if sq else float("nan")
print("   critères : Q(L1) %.3f (seuil 0,75) ; non séparable %.3f (seuil 0,05) ; conflits instantanés %d ; environnements SEQ évaluables %d (minimum 6) ->" % (qs, us, sum(r["conflicts_inst"] for r in sq), nseq),
      "NON ÉVALUABLE" if nseq < 6 else ("extension du langage nécessaire" if qs < .75 and us > .05 else "pas d'extension démontrée"), "|", "mémoire/état latent nécessaire" if sum(r["conflicts_inst"] for r in sq) > 0 else "pas de conflit instantané")
# H11
print("\nH11 Unlock2/Exch : faux positifs P1-L1 N=400 par catégorie (somme des graines)")
cat = collections.Counter(); ex_ = {}
for r in unl:
    for k, v in r["cats"].items(): cat[k] += v
    for c, e in r["examples"].items(): ex_.setdefault(c, (r["env"], r["seed"], e))
for fam in ("Unlock2", "Exch"):
    tot = {k.split("|")[1]: v for k, v in cat.items() if k.startswith(fam)}; fp = sum(v for k, v in tot.items() if k.startswith("FP")); print("  %s : %s ; faux positifs %d" % (fam, dict(sorted(tot.items())), fp))
for c, (e, sd, x) in ex_.items(): print("    contre-exemple minimal %s (env %s graine %s) : %s" % (c, e, sd, x))
print("\nRÈGLES DE DÉCISION (§6) : A = H1∧H2∧H3 -> %s ; B = H4 -> %s ; C = H5 -> %s" % (h1 and h2 and bool(h3), h4, h5))
