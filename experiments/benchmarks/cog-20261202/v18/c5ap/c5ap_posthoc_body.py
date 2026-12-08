"""POST-HOC (diagnostique, NON préenregistré ; ne modifie aucun verdict de C5a′). Constat : la règle canonique [eq(T) ∧ zone de main] a un corps correct sur toutes les portes des états construits mais P(y|corps) = 0,37–0,53,
car elle est aussi vraie quand on clique l'acteur resté en place (y = 0). La prédiction binaire `p ≥ 0,5` (convention de v17 ; critère de correction fonctionnelle ET désaccord de C5a/C5a′) la fait prédire 0 partout.
Ici : prédiction = « le corps est vrai » (règle qui se déclenche), sur les mêmes flux eq 601–636. Évalue génération/conservation, top-1 et fausses annonces (D1 'fam' ; C du préenregistrement)."""
import sys, os, json; sys.path.insert(0, '.')
import numpy as np, c5ap as A, hyp6 as H6, lang as L
from lang import ghost, body_true
def pfm_body(reg, cds):
    if cds.lits is None: cds.build()
    tn = {l["name"]: l for l in cds.lits}; N = cds.N; out = []
    for fi, f in enumerate(reg.fams):
        for v in f["vars"]:
            h = v["h"]; lits = []; ok = True
            for n in h.names():
                l = tn.get(n) or ghost(cds, n)
                if l is None: ok = False; break
                lits.append(l)
            b = body_true(cds, lits) if ok else np.zeros(N, bool); out.append((fi, v, b, b.astype(float)))
    return out, 0.0
def make_correct_body(cds, states):
    tn = {l["name"]: l for l in cds.lits}; gr = np.concatenate([s["rows"][s["gate"]] for s in states]); gt = np.concatenate([s["truth"][s["gate"]] for s in states])
    def c(h):
        lits = []
        for n in h.names():
            l = tn.get(n) or ghost(cds, n)
            if l is None: return False
            lits.append(l)
        return bool((body_true(cds, lits)[gr] == gt).all())
    return c
def job(sd):
    T = A.TS[sd % 3]; res = {"seed": sd}
    for tag, nch in (("main", None), ("noch", 0)):
        w, ev = A.stream("eq", T, sd, nch); cds, states = A.build_states(w); cb = make_correct_body(cds, states); reg = H6.mine6(ev, sd, audit_fn=cb)
        keep = H6.predict_family_matrix; H6.predict_family_matrix = lambda rg, cd: pfm_body(rg, cd)
        try: D1, _, _, _ = H6.disagree(reg, cds, "fam")
        finally: H6.predict_family_matrix = keep
        ms = [A.metrics(D1, st) for st in states]
        res[tag] = {"gen_body": bool(reg.good), "ret_body": any(cb(v["h"]) for f in reg.fams for v in f["vars"]), "top1": [m["top1"] for m in ms if m["n_dis"] > 0], "rand": [m["rand_top1"] for m in ms if m["n_dis"] > 0], "active": [m["active"] for m in ms], "maxD": [m["maxD"] for m in ms], "par": [m["par"] for m in ms]}
    return res
if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(8) as p: R = p.map(job, range(601, 637))
    json.dump(R, open("c5ap-posthoc-body.json", "w"))
    m = lambda f: float(np.nanmean([f(r) for r in R]))
    print("POST-HOC prédiction par corps (eq, 36 mondes) : génération %.3f ; conservation %.3f" % (m(lambda r: r["main"]["gen_body"]), m(lambda r: r["main"]["ret_body"])))
    print("   top-1 (états à expérience, rétention ratée comptée 0) %.3f ; hasard %.3f ; actif monde à chimère %.3f ; fausses annonces (sans chimère) %.3f ; engagement θ=0,15 : fausses annonces %.3f, rappel %.3f" % (
        m(lambda r: np.mean(r["main"]["top1"]) if r["main"]["top1"] else np.nan), m(lambda r: np.mean(r["main"]["rand"]) if r["main"]["rand"] else np.nan), m(lambda r: np.mean(r["main"]["active"])), m(lambda r: np.mean(r["noch"]["active"])),
        m(lambda r: np.mean([d >= .15 for d in r["noch"]["maxD"]])), m(lambda r: np.mean([d >= .15 for d, t in zip(r["main"]["maxD"], [1] * 4)]))))
