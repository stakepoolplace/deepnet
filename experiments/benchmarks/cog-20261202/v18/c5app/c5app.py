"""C5a″ : validité fonctionnelle, désaccord (D0/D1/D2), rétention (R0/R1/R2) et référence d'induction alternative (espace de versions, VS). Usage : python3 c5app.py <sortie.jsonl> <struct> <graine_min> <graine_max>."""
import sys, os, json, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "c5ap")); sys.path.insert(0, os.path.join(HERE, "..", "c5")); sys.path.insert(0, os.path.join(HERE, "..", "..", "v17", "lang"))
import numpy as np
import lang as L, c5ap as A, hyp7 as H7, vs as VS
from lang import ghost, body_true
def make_checks(cds, states):
    tn = {l["name"]: l for l in cds.lits}; gr = np.concatenate([s["rows"][s["gate"]] for s in states]); gt = np.concatenate([s["truth"][s["gate"]] for s in states])
    def lits_of(h):
        out = []
        for n in h.names():
            l = tn.get(n) or ghost(cds, n)
            if l is None: return None
            out.append(l)
        return out
    def correct_body(h):          # applicabilité + conséquence positive : corps = vérité sur toutes les portes ET P(y|corps) > P(y|¬corps) + 0,05
        lt = lits_of(h)
        if lt is None or not (h.probs[True] > h.probs[False] + 0.05): return False
        return bool((body_true(cds, lt)[gr] == gt).all())
    def correct_bin(h):           # critère binaire de C5a′ (p ≥ 0,5)
        lt = lits_of(h)
        if lt is None: return False
        b = body_true(cds, lt); p = np.where(b, h.probs[True], h.probs[False]); return bool(((p >= .5)[gr] == gt).all())
    return correct_body, correct_bin
def evaluate(struct, T, sd, nch):
    w, ev = A.stream(struct, T, sd, nch); cds, states = A.build_states(w); cb, cbin = make_checks(cds, states); out = {"nch": nch, "n_pos": int(sum(1 for e in ev if e["click"] in w.gate_keys() and e["after"] != e["before"]))}
    hs, ds, Nr, evals, secs = H7.mine_all(ev, sd); out["engine"] = {"n_hyp": len(hs), "evals": evals, "secs": round(secs, 1), "generated_body": any(cb(h) for h in hs), "generated_bin": any(cbin(h) for h in hs)}
    regs = {}; t0 = time.time()
    for m in ("R0", "R1", "R2"):
        t1 = time.time(); regs[m] = H7.registry(hs, ds, Nr, ev, m); regs[m].secs = time.time() - t1
    rules, vinfo, vds = VS.vs_mine(ev, sd); vreg = H7.vs_registry(rules, vds, Nr, ev); regs["VS"] = vreg
    out["vs"] = dict(vinfo); out["vs"]["correct_body"] = any(cb(h) for f in vreg.fams for v in f["vars"] for h in [v["h"]]) or any(cb(r2) for r2 in [])
    # existence dans l'ensemble exhaustif : une règle cohérente correcte parmi TOUTES (pas seulement les 12 familles conservées)
    out["vs"]["exists_correct_any"] = False
    tn = {l["name"]: l for l in cds.lits}; gr = np.concatenate([s["rows"][s["gate"]] for s in states]); gt = np.concatenate([s["truth"][s["gate"]] for s in states])
    for r in rules:
        try: lt = [tn[n] for n in r["names"]]
        except KeyError: continue
        if (body_true(cds, lt)[gr] == gt).all(): out["vs"]["exists_correct_any"] = True; break
    out["regs"] = {}
    for m, rg in regs.items():
        rec = {"n_fam": len(rg.fams), "n_models": sum(len(f["vars"]) for f in rg.fams), "n_fam_all": rg.info.get("n_fam_all"), "mem_bytes": rg.info.get("mem_bytes"), "secs": round(getattr(rg, "secs", 0.0), 2),
               "retained_body": any(cb(v["h"]) for f in rg.fams for v in f["vars"]), "retained_bin": any(cbin(v["h"]) for f in rg.fams for v in f["vars"]), "D": {}}
        for k in ("D0", "D1", "D2"):
            t1 = time.time(); D = H7.disagree3(rg, cds, k); rec["D"][k] = {"secs": round(time.time() - t1, 2), "states": [A.metrics(D, st) for st in states]}
        out["regs"][m] = rec
    out["dis_any"] = [bool(st["dis"].any()) for st in states]; out["n_cand"] = [int(len(st["dis"])) for st in states]
    return out
def job(a):
    struct, sd = a; T = A.TS[sd % 3]; res = {"seed": sd, "T": T, "struct": struct}; res["main"] = evaluate(struct, T, sd, None)
    if struct in ("eq", "and"): res["noch"] = evaluate(struct, T, sd, 0)
    return res
if __name__ == "__main__":
    from multiprocessing import Pool
    out, struct, s0, s1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    with Pool(int(os.environ.get("NP", 8))) as p, open(out, "a") as f:
        for r in p.imap_unordered(job, [(struct, sd) for sd in range(s0, s1 + 1)]): f.write(json.dumps(r, default=str) + "\n"); f.flush(); print("ok", r["seed"], flush=True)
