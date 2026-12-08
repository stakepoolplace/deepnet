"""v18 C3 : plan factoriel objectif × sélection à langage L1, perception P1 et données constants (PREREGISTRATION_V18_C3.md). Usage : python3 c3_run.py <fichier_sortie> <N1,N2> <graines> [--proto]"""
import sys, os, json, time, pickle, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import c2lib, lang, lang3
from c2_run import load, lvl_succ, prep_env, measure, classify, ATTR_SETS, NTEST
from c2_gen import EXU, DATA
CAP = 8
def balanced(stream_uniq, n, cap=CAP):
    ds = lang.Dataset([x["P1"] for x in stream_uniq], "L1"); cnt = collections.Counter(); out = []
    for i, x in enumerate(stream_uniq):
        if not ds.xvalid[i]: continue
        j = ds.xi[i]; k = ((int(ds.attr["col"][i, j]), int(ds.attr["shp"][i, j]), int(ds.attr["n"][i, j])), bool(ds.y[i]))
        if cnt[k] >= cap: continue
        cnt[k] += 1; out.append(x)
        if len(out) >= n: break
    return out
COND = {"C00": dict(), "C10": dict(objective="new"), "C01": dict(selection="new"), "C11": dict(objective="new", selection="new"), "W": dict(budget=4 * lang.EVAL_BUDGET, nlit_kind=3 * lang.NLIT_KIND), "B": dict(), "GATE": dict(gate=True)}
def spur(names_list):
    return any(n[0] in ("cY", "cX", "tY", "tX") and n[1] in ("x", "y") for n in names_list)
def rule_cls(st_names, env):
    P = ATTR_SETS.get(env.P, set()); Q = ATTR_SETS.get(env.Q, set()); A = {n[1] for n in st_names if n[0] == "eq"} | {n[2] for n in st_names if n[0] == "eq"}
    return "none" if not A else "P" if A & P and not A & Q else "Q" if A & Q and not A & P else "mixed" if A & P and A & Q else "other"
def job(a):
    e, protos = a; rows = []
    try:
        d = load(e); ls, env, sets = prep_env(e, d); NS_, SEEDS_ = protos["N"], protos["seeds"]
        for sd in SEEDS_:
            tr_all, te = sets[sd]; full = c2lib.uniq(d["train"][sd])
            for N in NS_:
                for cond, kw in COND.items():
                    t0 = time.time(); kw = dict(kw)
                    trN = balanced(full, N) if cond == "B" else tr_all[:N]
                    ds = lang.Dataset([x["P1"] for x in trN], "L1"); gate = kw.pop("gate", False); mask0 = np.array([x["truth"]["gate"] for x in trN]) & ds.xvalid if gate else None
                    m = lang3.induce3(ds, mask0=mask0, **kw); dte = lang.Dataset([x["P1"] for x in te], "L1"); r = measure(m, dte, te, ls)
                    names = [st[0].names() for st in m.stages]; cls = [rule_cls(n, env) for n in names]
                    rel = [c for c in cls if c != "none"]
                    r.update({"env": e, "seed": sd, "N": N, "cond": cond, "evals": int(m.evals), "rules": [str(n) for n in names], "cls": cls, "has_rel": bool(rel), "rel_P": ("P" in rel), "rel_Q": ("Q" in rel and "P" not in rel),
                              "spur": any(spur(n) for n, c in zip(names, cls) if c != "none"), "ntrain": len(trN), "wshare_gate": float((lang3.weights(ds)[[bool(x["truth"]["gate"]) for x in trN]]).sum() / lang3.weights(ds).sum()), "freq_gate": sum(1 for x in trN if x["truth"]["gate"]) / max(1, len(trN)), "ntrain_gate": sum(1 for x in trN if x["truth"]["gate"]), "time": round(time.time() - t0, 1), "env_P": env.P, "env_Q": env.Q})
                    rows.append(r)
        with open(protos["out"], "a") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        return e, "ok"
    except Exception as ex: return e, "ERR " + repr(ex)[:200]
if __name__ == "__main__":
    from multiprocessing import Pool
    out = sys.argv[1]; NS_ = tuple(int(x) for x in sys.argv[2].split(",")); SD = tuple(int(x) for x in sys.argv[3].split(","))
    if os.environ.get("C2SALT"): c2lib.SALT = os.environ["C2SALT"]
    envs = [e for e in EXU if os.path.exists(os.path.join(DATA, e + ".pkl"))]
    with Pool(8) as p:
        for r in p.imap_unordered(job, [(e, {"N": NS_, "seeds": SD, "out": out}) for e in envs], chunksize=1): print(*r, flush=True)
