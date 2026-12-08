"""v17 expérience 1 (PREREGISTRATION_V17.md §5). Usage : python3 exp1.py lib | python3 exp1.py run  -> results-exp1.jsonl"""
import sys, json, pickle, time, os
from multiprocessing import Pool
sys.dont_write_bytecode = True
import numpy as np
import world, lang

DEV_KEY = "01-0 02-0 03-0 04-0 05-0 06-0 08-0 11-0 12-0 14-0 15-0 01-3 02-3 03-3 04-3".split()
DEV_SWITCH = "01-1 02-1 04-1 05-1 06-1 08-1".split()
DEV_ARM = "04-2 11-2 13-2 16-2".split()
WRONG_DEV = "07-0 09-0 09-1 01-2 02-2 06-2".split()
EXCH = "02-6 03-6 06-6 08-6 12-6 04-7".split()
UNLOCK2 = "05-6 11-6 14-6 15-6 03-7 05-7".split()
SEQ = "01-7 02-7 06-7 08-7 12-7".split()
EVAL = [("EXCH", e) for e in EXCH] + [("UNLOCK2", e) for e in UNLOCK2] + [("SEQ", e) for e in SEQ]
EXCLUDED = {"01-6", "04-6", "09-6"}
assert not EXCLUDED & {e for _, e in EVAL}

def eid(s): return "cogd-" + s

def succ_of(e):
    """MESURE SEULEMENT : succ du module de porte au niveau 0 (None si sans objet)."""
    run = world.Run(eid(e)); lv = run.g.levels[0]
    for m in lv.mods:
        if hasattr(m, "succ"): return int(m.succ)
    return None

def slice_idx(e, ds):
    gk = world.gate_keys(eid(e)); return np.array([ev["click"] in gk and ds.xvalid[i] for i, ev in enumerate(ds.ev)])

def get_data(e, seed, N, nt=1500, ntrain_stream=None):
    n = ntrain_stream or max(3000, 8 * N)
    st = world.collect(eid(e), n, seed); stt = world.collect(eid(e), 6000, 900)
    return world.unique_split(st, stt, N, nt)

def measure(m, te, e):
    d = lang.Dataset(te, m.lang); p = m.predict(d); s = slice_idx(e, d); y = d.y
    r = {"n_slice": int(s.sum()), "n_pos": int(y[s].sum()), "n_neg": int((~y[s]).sum())}
    if r["n_pos"] and r["n_neg"]: r["Q"] = lang.balanced_acc(p[s], y[s])[0]; r["brier"] = lang.brier(p[s], y[s]); r["ppos"] = float(np.mean(p[s][y[s]] >= .5)); r["pneg"] = float(np.mean(p[s][~y[s]] < .5))
    r["bits"] = float(m.hyps[0].bits); r["nlits"] = int(sum(len(st[0].lits) for st in m.stages)); r["evals"] = int(m.evals); r["rules"] = [str(st[0].names()) for st in m.stages]
    return r

def lib_job(e):
    tr, te = get_data(e, 101, 900); m = lang.induce(lang.Dataset(tr, "L1")); r = measure(m, te, e); sk = []
    if r.get("Q", 0) >= 0.90:
        for st in m.stages:
            h = st[0]
            if len(h.lits) >= 2 and h.probs[True] > 0.5: sk.append(lang.abstract_skeleton(h))
    return e, r, sk

def build_libs():
    with Pool(8) as pool:
        good = pool.map(lib_job, DEV_KEY + DEV_SWITCH + DEV_ARM, chunksize=1)
        wrong = pool.map(lib_job_wrong, WRONG_DEV, chunksize=1)
    lib = [s for _, r, sk in good for s in sk]; wlib = [s for _, r, sk in wrong for s in sk]
    pickle.dump({"lib": lib, "wrong": wlib, "report": {e: r for e, r, _ in good}, "wreport": {e: r for e, r, _ in wrong}}, open("libs.pkl", "wb"))
    print("bibliothèque :", len(lib), "squelettes depuis", sum(1 for _, r, sk in good if sk), "environnements ; erronée :", len(wlib))
    for e, r, sk in good: print(e, "Q=%.2f" % r.get("Q", float("nan")), "squelettes", len(sk), r["rules"][:2])

def lib_job_wrong(e):
    """Bibliothèque erronée : règles induites sur Items/Match sans seuil de précision (aucune règle utile pour les portes) ; le critère Q ne s'applique pas."""
    tr, te = get_data(e, 101, 900); m = lang.induce(lang.Dataset(tr, "L1")); sk = []
    for st in m.stages:
        h = st[0]
        if len(h.lits) >= 2 and h.probs[True] > 0.5: sk.append(lang.abstract_skeleton(h))
    return e, {"rules": [str(st[0].names()) for st in m.stages]}, sk

def env_job(a):
    fam, e = a; libs = pickle.load(open("libs.pkl", "rb")); rows = []; s = succ_of(e); t0 = time.time()
    def rec(cond, N, rep, m, te):
        r = measure(m, te, e); r.update({"fam": fam, "env": e, "succ": s, "cond": cond, "N": N, "rep": rep}); rows.append(r)
    for N, seeds in ((100, (101, 102)), (900, (101,))):
        for rep, sd in enumerate(seeds):
            tr, te = get_data(e, sd, N)
            for cond, L, kw in (("L0", "L0", {}), ("L0i", "L0i", {}), ("L1r", "L1r", {}), ("L1", "L1", {}), ("L1C", "L1", {"lib": "lib"}), ("L1W", "L1", {"budget": 2 * lang.EVAL_BUDGET}), ("L1Cx", "L1", {"lib": "wrong"})):
                ds = lang.Dataset(tr, L); seeds_ = lang.instantiate(libs[kw["lib"]], ds) if "lib" in kw else None
                m = lang.induce(ds, budget=kw.get("budget", lang.EVAL_BUDGET), seeds=seeds_); rec(cond, N, rep, m, te)
    tr, te = get_data(e, 301, 2700, ntrain_stream=14000)
    for cond, L in (("O0", "L0"), ("O1", "L1")): rec(cond, 2700, 0, lang.induce(lang.Dataset(tr, L)), te)
    with open("results-exp1.jsonl", "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    return e, round(time.time() - t0)

if __name__ == "__main__":
    if sys.argv[1] == "lib": build_libs()
    else:
        with Pool(8) as pool:
            for e, t in pool.imap_unordered(env_job, EVAL, chunksize=1): print(e, t, "s", flush=True)
