#!/usr/bin/env python3
# ICL-01a″ : analyse (unité = initialisation ; bootstrap à deux niveaux graines puis instances). Usage : rel_analyze.py <répertoire jsonl> [refs.txt]
import json, sys, glob, random, collections
import statistics as st
random.seed(2003)
R = collections.defaultdict(list)           # (modèle, graine) -> lignes
for f in sorted(glob.glob(sys.argv[1] + "/eval_*.jsonl")):
    for l in open(f):
        l = l.strip()
        if l: r = json.loads(l); R[(r["model"], r["seed"])].append(r)
models = sorted({m for m, _ in R}); seeds = {m: sorted({s for mm, s in R if mm == m}) for m in models}
def boot(vals_by_seed, B=4000):
    """vals_by_seed : {graine: [valeurs par instance]} -> (moyenne, bas, haut)"""
    ks = [k for k in vals_by_seed if vals_by_seed[k]]
    if not ks: return (float("nan"),) * 3
    mean = st.mean(st.mean(vals_by_seed[k]) for k in ks); out = []
    for _ in range(B):
        ss = [random.choice(ks) for _ in ks]; out.append(st.mean(st.mean(random.choices(vals_by_seed[s], k=len(vals_by_seed[s]))) for s in ss))
    out.sort(); return mean, out[int(.025 * B)], out[int(.975 * B)]
def f(t): return "%.3f [%.3f ; %.3f]" % t
def sel(m, **kw):
    d = {}
    for s in seeds[m]:
        d[s] = [r for r in R[(m, s)] if all(r.get(k) == v for k, v in kw.items())]
    return d
def vals(m, key, **kw): return {s: [r[key] for r in rs if key in r] for s, rs in sel(m, **kw).items()}
def paired(m, fn, **kw): return {s: [fn(r) for r in rs] for s, rs in sel(m, **kw).items()}
def diff(a, b):
    ks = [k for k in a if a[k] and b.get(k)]; mean = st.mean(st.mean(a[k]) - st.mean(b[k]) for k in ks); out = []
    for _ in range(4000):
        ss = [random.choice(ks) for _ in ks]; out.append(st.mean(st.mean(random.choices(a[s], k=len(a[s]))) - st.mean(random.choices(b[s], k=len(b[s]))) for s in ss))
    out.sort(); return mean, out[100], out[3900]
print("modèles :", {m: seeds[m] for m in models})
for m in models:
    print("\n== modèle", m)
    for rule in ("pol", "world"):
        if not sel(m, rule=rule, cat="D", var="std", mode="ALL")[seeds[m][0]]: continue
        print(" règle", rule, "— succès (mode ALL)")
        for cat in ("S", "D", "N", "M"):
            print("   %s : std %s | leurre %s | valeurs inédites %s" % (cat, f(boot(vals(m, "succ", rule=rule, cat=cat, var="std", mode="ALL"))), f(boot(vals(m, "succ", rule=rule, cat=cat, var="decoy", mode="ALL"))), f(boot(vals(m, "succ", rule=rule, cat=cat, var="newv", mode="ALL")))))
        for cat in ("D", "N", "M"):
            print("   modes de conséquence, %s std : " % cat + " | ".join("%s %s" % (md, f(boot(vals(m, "succ", rule=rule, cat=cat, var="std", mode=md)))) for md in ("ALL", "MARK", "STRUCT", "RAW", "MASK", "PERM")))
    if sel(m, rule="world", cat="D", var="std", mode="ALL")[seeds[m][0]]:
        print(" qualité prédictive (monde, D/N/M std ALL) : AUC (rang de l'action réellement réussie) %s ; p(OK) action réussie %s ; p(OK) actions échouées %s ; log-perte moyenne %s" % (
            f(boot({s: sum([[r["auc"] for r in R[(m, s)] if r.get("rule") == "world" and r["cat"] in "DNM" and r["var"] == "std" and r["mode"] == "ALL"]], []) for s in seeds[m]})),
            f(boot({s: [r["ptrue"] for r in R[(m, s)] if r.get("rule") == "world" and r["cat"] in "DNM" and r["var"] == "std" and r["mode"] == "ALL"] for s in seeds[m]})),
            f(boot({s: [r["pwrong"] for r in R[(m, s)] if r.get("rule") == "world" and r["cat"] in "DNM" and r["var"] == "std" and r["mode"] == "ALL"] for s in seeds[m]})),
            f(boot({s: [r["ll"] for r in R[(m, s)] if r.get("rule") == "world" and r["cat"] in "DNM" and r["var"] == "std" and r["mode"] == "ALL"] for s in seeds[m]}))))
    cf = sel(m, cat="CF")
    if cf[seeds[m][0]]:
        if "s1" in cf[seeds[m][0]][0]:
            print(" contrefactuel (politique) : succès dans les deux mondes %s ; décisions différentes %s" % (f(boot(paired(m, lambda r: float(r["s1"] and r["s2"]), cat="CF"))), f(boot(paired(m, lambda r: float(r["diff"]), cat="CF")))))
        if "a1c1" in cf[seeds[m][0]][0]:
            print(" contrefactuel (monde) : p(OK) de l'action cohérente avec P1 : contexte 1 %s contre contexte 2 %s ; discrimination (les deux directions) %s" % (f(boot(vals(m, "a1c1", cat="CF"))), f(boot(vals(m, "a1c2", cat="CF"))), f(boot(paired(m, lambda r: float(r["a1c1"] > r["a1c2"] and r["a2c2"] > r["a2c1"]), cat="CF")))))
    inv = sel(m, cat="INV")
    if inv[seeds[m][0]] and "pD" in inv[seeds[m][0]][0]:
        print(" invariance (même requête et même P, contextes S/D/N/M) : même décision pour les 4 %s ; succès pour les 4 %s" % (f(boot(paired(m, lambda r: float(len({r["pS"], r["pD"], r["pN"], r["pM"]}) == 1), cat="INV"))), f(boot(paired(m, lambda r: float(r["sS"] and r["sD"] and r["sN"] and r["sM"]), cat="INV")))))
