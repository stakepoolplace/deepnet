"""v18 C2 : induction v17 inchangée, perception P0/P1, langages L0/L1 (PREREGISTRATION_V18_C2.md). Usage : python3 c2_run.py main | rand | o1"""
import sys, os, json, time, pickle, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import c2lib, lang
from c2_gen import EXU, SEQ, DATA
NS = (10, 20, 50, 100, 200, 400); SEEDS = (11, 12, 13); NTEST = 600
ATTR_SETS = {"shape": {"shp", "shpn", "shpr"}, "size": {"sz", "w", "h", "n"}, "rot": {"ori"}, "colour": {"col"}, "pos": {"x", "y"}}

def load(e): return pickle.load(open(os.path.join(DATA, e + ".pkl"), "rb"))
def lvl_succ(e):
    g = c2lib.game(e); out = {}
    for i, lv in enumerate(g.levels):
        out[i] = next((int(m.succ) for m in lv.mods if hasattr(m, "succ")), None)
    return out, g.env
def eq_attrs(rule_names):
    return {n[1] for n in rule_names if n[0] == "eq" and n[1] == n[2]} | {n[1] for n in rule_names if n[0] == "eq"}
def classify(rule_names, env):
    """Attribut(s) relationnel(s) d'une règle : pairing (P), leurre (Q) ou autre (instrument de mesure)."""
    A = eq_attrs(rule_names)
    if not A: return "none"
    P = ATTR_SETS.get(env.P, set()); Q = ATTR_SETS.get(env.Q, set())
    return "P" if A & P and not A & Q else "Q" if A & Q and not A & P else "mixed" if A & P and A & Q else "other"
def slice_mask(d, te, kind):
    return np.array([(ev["truth"]["gate"] if kind == "gate" else ev["truth"]["role"] == "item") and d.xvalid[i] for i, ev in enumerate(te)])
def measure(m, d, te, ds_lvl_succ, kind="gate"):
    p = m.predict(d); y = d.y; s = slice_mask(d, te, kind); r = {"n_slice": int(s.sum()), "n_pos": int(y[s].sum()), "n_neg": int((~y[s]).sum())}
    lv = np.array([ev["truth"]["level"] for ev in te]); sc = np.array([(ds_lvl_succ.get(ev["truth"]["level"]) or 0) != 0 for ev in te])
    def q(mask):
        mm = s & mask
        if mm.sum() and y[mm].sum() and (~y[mm]).sum(): return lang.balanced_acc(p[mm], y[mm])
        return (float("nan"),) * 3
    r["Q"], r["tpr"], r["tnr"] = q(np.ones(len(te), bool)); r["Q_succ0"] = q(~sc)[0]; r["Q_succ1"] = q(sc)[0]; r["Q_lv01"] = q(lv < 2)[0]; r["Q_lv2p"] = q(lv >= 2)[0]
    r["n_slice_succ1"] = int((s & sc).sum()); r["n_pos_succ1"] = int(y[s & sc].sum()); r["n_neg_succ1"] = int((~y[s & sc]).sum())
    r["cov"] = float(s.sum() / max(1, sum(1 for ev in te if (ev["truth"]["gate"] if kind == "gate" else ev["truth"]["role"] == "item"))))
    return r
def run_cell(e, env, ls, seed, N, cond, P, L, tr_all, te, kind="gate"):
    t0 = time.time(); tr = [x[P] for x in tr_all[:N]]; ds = lang.Dataset(tr, L); m = lang.induce(ds); d = lang.Dataset([x[P] for x in te], L); r = measure(m, d, te, ls, kind)
    names = [st[0].names() for st in m.stages]; r.update({"env": e, "seed": seed, "N": N, "cond": cond, "evals": int(m.evals), "bits": float(m.hyps[0].bits), "nlits": len(ds.lits) if ds.lits else 0, "nattr": len(ds.AT),
        "rules": [str(n) for n in names[:3]], "attrcls": classify(names[0], env), "time": round(time.time() - t0, 1), "ntrain_gate": sum(1 for x in tr_all[:N] if x["truth"]["gate"]), "kind": kind})
    return r
def prep_env(e, d):
    ls, env = lvl_succ(e); out = {}
    for sd in SEEDS:
        tr_all = c2lib.uniq(d["train"][sd])[:max(NS)]; ks = {c2lib.ukey(x) for x in tr_all}; te = c2lib.uniq(d["test"], ks)[:NTEST]; out[sd] = (tr_all, te)
    return ls, env, out
CONDS = (("P0-L0", "P0", "L0"), ("P1-L0", "P1", "L0"), ("P0-L1", "P0", "L1"), ("P1-L1", "P1", "L1"))
def job_main(e):
    try:
        d = load(e); ls, env, sets = prep_env(e, d); rows = []
        for sd in SEEDS:
            tr_all, te = sets[sd]
            for N in NS:
                for cond, P, L in CONDS: rows.append(run_cell(e, env, ls, sd, N, cond, P, L, tr_all, te))
        with open(os.path.join(HERE, "results-c2-main.jsonl"), "a") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        return e, "ok", len(rows)
    except Exception as ex: return e, "ERR " + repr(ex)[:200], 0
def job_o1(e):
    try:
        d = load(e); ls, env, sets = prep_env(e, d); tr_all = c2lib.uniq(d["o1"])[:2000]; tr_se = sets[11]; ks = {c2lib.ukey(x) for x in tr_all} | {c2lib.ukey(x) for x in tr_se[0]}
        te = c2lib.uniq(d["test"], ks)[:NTEST]
        # test de référence identique pour comparer : test de la graine 11 privé des clés de l'entraînement O1
        r = run_cell(e, env, ls, 14, len(tr_all), "P1-O1", "P1", "L1", tr_all, te)
        with open(os.path.join(HERE, "results-c2-o1.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")
        return e, "ok", 1
    except Exception as ex: return e, "ERR " + repr(ex)[:200], 0
def job_rand(e):
    try:
        d = load(e); ls, env, sets = prep_env(e, d); rows = []
        for sd in SEEDS:
            tr_all, te = sets[sd]; ks = {c2lib.ukey(x) for x in tr_all}; ter = c2lib.uniq(d["test_random"], ks)[:NTEST]; rows.append(run_cell(e, env, ls, sd, 400, "P1-L1-rand", "P1", "L1", tr_all, ter))
        with open(os.path.join(HERE, "results-c2-rand.jsonl"), "a") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        return e, "ok", len(rows)
    except Exception as ex: return e, "ERR " + repr(ex)[:200], 0
def job_seq(e):
    try:
        d = load(e); ls, env, sets = prep_env(e, d); rows = []
        for sd in SEEDS:
            tr_all, te = sets[sd]
            for cond, P, L in (("P1-L0", "P1", "L0"), ("P1-L1", "P1", "L1")): rows.append(run_cell(e, env, ls, sd, 400, cond, P, L, tr_all, te, kind="item"))
        with open(os.path.join(HERE, "results-c2-seq.jsonl"), "a") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        return e, "ok", len(rows)
    except Exception as ex: return e, "ERR " + repr(ex)[:200], 0
if __name__ == "__main__":
    from multiprocessing import Pool
    mode = sys.argv[1]; envs = EXU; fn = {"main": job_main, "o1": job_o1, "rand": job_rand}[mode]
    envs = [e for e in envs if os.path.exists(os.path.join(DATA, e + ".pkl"))]
    with Pool(8) as p:
        for r in p.imap_unordered(fn, envs, chunksize=1): print(*r, flush=True)
