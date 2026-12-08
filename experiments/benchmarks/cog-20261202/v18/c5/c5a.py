"""C5a : conservation des hypothèses et évaluation du désaccord dans des ÉTATS CONSTRUITS (aucune exploration). Voir PREREGISTRATION_V18_C5A.md.
Instruments (jamais fournis au moteur) : T, w.dissoc, w.hand imposé. Usage : python3 c5a.py <sortie.jsonl> <graine_min> <graine_max>"""
import sys, os, json, random
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "v17", "lang"))
import numpy as np
import lang as L, world5 as W, hyp5 as H
TS = ("col", "shpr", "ori"); N0 = 150
def auc(score, lab):
    s = np.asarray(score, float); l = np.asarray(lab, bool)
    if l.all() or (~l).all(): return float("nan")
    pos = s[l]; neg = s[~l]; return float(np.mean([(p > n) + .5 * (p == n) for p in pos for n in neg]))
def stream(T, sd, nch):
    w = W.Chim(T, sd, nch=nch, persist=True); env = W.Env(w); r = random.Random(sd + 1000); evs = [env.step(r.choice(w.render())["key"]) for _ in range(N0 + 40)]
    evs = [e for e in evs if not e["_dissoc"]][:N0]; return w, evs       # aucune intervention dissociante passée : l'ambiguïté est réelle
def state_metrics(w, M, T):
    out = []
    for j in range(w.p):
        w.reset(); w.hand = j; st = w.render(); keys = [x["key"] for x in st]; dis = np.array([w.dissoc(k) for k in keys])
        if not M.items: out.append({"sit": "A", "n_dis": int(dis.sum()), **{k: {"maxD": 0.0, "active": False, "top_dissoc": float("nan"), "auc": float("nan"), "par_share": float("nan")} for k in ("Du", "Dw", "He")}}); continue
        retained = any(H.fam_of(m["h"]) == frozenset({T}) for m in M.items)
        Du, He, Dw = H.disagreement(M, L.Dataset(H.cand_events(st), "L1")); sit = "A" if not retained else ("C" if dis.any() else "B"); rec = {"sit": sit, "n_dis": int(dis.sum())}
        for nm, D in (("Du", Du), ("Dw", Dw), ("He", He)):
            mx = float(D.max()); top = np.where(D >= mx - 1e-12)[0] if mx > 0 else np.array([], int); pos = D > 1e-12
            rec[nm] = {"maxD": mx, "active": bool(mx > 0), "top_dissoc": float(dis[top].mean()) if len(top) else float("nan"), "auc": auc(D, dis) if dis.any() else float("nan"), "par_share": float((~dis[pos]).mean()) if pos.any() else float("nan")}
        out.append(rec)
    return out
def job(sd):
    T = TS[sd % 3]; res = {"seed": sd, "T": T}
    w1, ev1 = stream(T, sd, 1); w0, ev0 = stream(T, sd, 0)
    for nm, w, ev in (("ch", w1, ev1), ("noch", w0, ev0)):
        for mode in ("R0", "R1", "R1w"):
            M = H.mine(ev, mode, sd, T=T); fm = [H.fam_of(m["h"]) for m in M.items]
            res[f"{nm}_{mode}"] = {"gen_true": M.info.get("gen_true"), "retained": any(f == frozenset({T}) for f in fm), "n_models": len(M.items), "n_classes": M.info.get("n_classes", 0), "n_syn": M.info.get("n_syntactic_in_delta", 0),
                                   "n_fam": len({f for f in fm if len(f) == 1}), "states": state_metrics(w, M, T), "evals": M.evals, "secs": round(M.secs, 1)}
    # fuite : les modèles R1 ne dépendent pas des 'after' des sondes
    A = H.mine(ev1, "R1w", sd); B = H.mine(ev1, "R1w", sd, perturb=True)
    res["leak_identical"] = [[str(n) for n in m["h"].names()] for m in A.items] == [[str(n) for n in m["h"].names()] for m in B.items]
    # persistance : R1 (re-induction depuis zéro) vs R2 (hypothèses antérieures réévaluées), phase 1 = 100 événements, phase 2 = 150
    P1 = H.mine(ev1[:100], "R1w", sd, T=T); R1f = H.mine(ev1, "R1w", sd + 1, T=T); R2f = H.mine(ev1, "R2", sd + 1, T=T, prev=P1.items)
    res["persist"] = {"phase1_retained": any(H.fam_of(m["h"]) == frozenset({T}) for m in P1.items), "R1_retained": any(H.fam_of(m["h"]) == frozenset({T}) for m in R1f.items), "R2_retained": any(H.fam_of(m["h"]) == frozenset({T}) for m in R2f.items),
                      "R1_nfam": len({H.fam_of(m["h"]) for m in R1f.items}), "R2_nfam": len({H.fam_of(m["h"]) for m in R2f.items})}
    return res
if __name__ == "__main__":
    from multiprocessing import Pool
    out = sys.argv[1]; s0, s1 = int(sys.argv[2]), int(sys.argv[3])
    with Pool(8) as p, open(out, "a") as f:
        for r in p.imap_unordered(job, range(s0, s1 + 1)): f.write(json.dumps(r, default=str) + "\n"); f.flush(); print("ok", r["seed"], flush=True)
