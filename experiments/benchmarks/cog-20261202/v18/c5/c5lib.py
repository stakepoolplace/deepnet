"""C5 : politiques d'exploration, collecte active et évaluation par rejeu. Aucune politique (sauf PRIV, contrôle positif) n'accède au monde autrement que par `Env.step` et l'état perçu."""
import sys, os, random, time, collections, math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "v17", "lang"))
import numpy as np
import lang as L, world5 as W, hyp5 as H
M_ACT = 150; REFRESH = 10; CKPT = tuple(range(15, 151, 15)); WARM = 20
POLICIES = ("RAND", "FRONT", "NOVEL", "SURP", "DISC1", "DISC2", "DISC2E", "PRIV")
def esig(x): return (x["col"], x["shp"], x["n"])
def hsig(state):
    h = [x for x in state if x["key"] == (1, 14)]; return (h[0]["col"], h[0]["shp"]) if h else None
def run_policy(T, wseed, policy, seed, M=M_ACT, persist=False):
    w = W.Chim(T, wseed, persist=persist); env = W.Env(w); rr = random.Random(seed * 7 + sum(map(ord, policy))); evs = []; models = None; log = {"fallback": 0, "decisions": 0, "mine_s": 0.0, "mine_evals": 0, "maxD": []}
    cnt_nov = collections.Counter(); cnt_life = collections.Counter(); surp = collections.defaultdict(lambda: [0.0, 0]); last_life = 0
    while env.n < M:
        st = env.state()
        if env.life != last_life: cnt_life.clear(); last_life = env.life
        if env.n >= WARM and env.n % REFRESH == 0 and policy in ("DISC1", "DISC2", "DISC2E", "SURP") and (models is None or models[0] != env.n):
            mode = "R1" if policy in ("DISC2", "DISC2E") else "R0"; Mo = H.mine(evs, mode, seed + env.n); models = (env.n, Mo) if Mo.items else None; log["mine_s"] += Mo.secs; log["mine_evals"] += Mo.evals
        cand = [x["key"] for x in st]; ch = None
        if policy == "RAND" or (policy in ("DISC1", "DISC2", "DISC2E", "SURP") and models is None): ch = rr.choice(cand)
        elif policy == "FRONT":
            m = min(cnt_life[k] for k in cand); ch = rr.choice([k for k in cand if cnt_life[k] == m])
        elif policy == "NOVEL":
            hs = hsig(st); sg = {x["key"]: (esig(x), hs) for x in st}; m = min(cnt_nov[sg[k]] for k in cand); ch = rr.choice([k for k in cand if cnt_nov[sg[k]] == m])
        elif policy == "SURP":
            hs = hsig(st); sg = {x["key"]: (esig(x), hs) for x in st}; sc = {k: (surp[sg[k]][0] / surp[sg[k]][1] if surp[sg[k]][1] else 0.5) for k in cand}; m = max(sc.values()); ch = rr.choice([k for k in cand if sc[k] == m])
        elif policy == "PRIV":
            ds_ = [k for k in cand if w.dissoc(k)]; ch = rr.choice(ds_) if ds_ else rr.choice(cand)
        else:
            cds = L.Dataset(H.cand_events(st), "L1"); D, Hh, _Dw = H.disagreement(models[1], cds); sc = Hh if policy == "DISC2E" else D; log["decisions"] += 1; mx = float(sc.max()); log["maxD"].append(mx)
            if mx <= 1e-12: ch = rr.choice(cand); log["fallback"] += 1
            else: ch = rr.choice([cand[i] for i in range(len(cand)) if sc[i] >= mx - 1e-12])
        if policy == "SURP" and models is not None:
            cds1 = L.Dataset(H.cand_events(st), "L1"); P = models[1].predict(cds1); pi = cand.index(ch)
        ev = env.step(ch); evs.append(ev)
        cnt_nov[(esig(next(x for x in st if x["key"] == ch)), hsig(st))] += 1; cnt_life[ch] += 1
        if policy == "SURP" and models is not None:
            s = surp[(esig(next(x for x in st if x["key"] == ch)), hsig(st))]; yy = L.Dataset([ev], "L1").y[0]; s[0] += abs(float(yy) - float(P[pi])); s[1] += 1
    return evs, log
def fam_of(h):
    f = set()
    for n in h.names():
        if n[0] == "eq": f.add(n[1] if n[1] == n[2] else n[1] + "/" + n[2])
        elif n[0] == "regEq": f.add(n[3])
    return frozenset(f)
def test_set(T, wseed):
    te, gk = W.test_events(T, wseed + 5000); ds = L.Dataset(te, "L1"); ds.build(); return te, gk, ds
def q_of(P, ds, gk):
    p = np.asarray(P)[gk]; y = ds.y[gk]
    return L.balanced_acc(p, y)[0] if y.sum() and (~y).sum() else float("nan")
def evaluate(evs, T, tset, seed, engines=("V17", "R0", "R1")):
    te, gk, dte = tset; out = {}
    for eng in engines:
        t0 = time.time()
        if eng == "V17":
            ds = L.Dataset(evs, "L1"); m = L.induce(ds); P = m.predict(dte); ev_ = m.evals; rec = {"Q": q_of(P, dte, gk), "evals": ev_}
        else:
            Mo = H.mine(evs, eng, seed); P = Mo.predict(dte); fm = [fam_of(m_["h"]) for m_ in Mo.items]; w = Mo.weights() if Mo.items else np.array([])
            wT = float(sum(wi for wi, f in zip(w, fm) if f == frozenset({T}))); pres = any(f == frozenset({T}) for f in fm)
            famw = collections.defaultdict(float)
            for wi, f in zip(w, fm): famw[f] += wi
            top = max(famw.items(), key=lambda kv: kv[1]) if famw else (None, 0.0)
            Y, _ = Mo.predict_matrix(dte) if Mo.items else (np.zeros((0, dte.N), bool), None)
            amb = float(np.mean((Y[:, gk].any(0) & ~Y[:, gk].all(0)))) if Mo.items else 0.0
            rec = {"Q": q_of(P, dte, gk), "evals": Mo.evals, "preserved": bool(pres), "w_true": wT, "n_models": len(Mo.items), "n_classes": Mo.info.get("n_classes", 0), "n_syn": Mo.info.get("n_syntactic_in_delta", 0), "top_fam_wrong": bool(top[0] is not None and top[0] != frozenset({T}) and top[1] >= .9),
                   "ambig_test": amb, "adequacy": H.adequacy(Mo, evs)}
            if Mo.items:
                p = np.asarray(P)[gk]; y = dte.y[gk]; flag = Y[:, gk].any(0) & ~Y[:, gk].all(0); err = ((p >= .5) != y)
                rec["err_amb"] = float(err[flag].mean()) if flag.any() else float("nan"); rec["err_nonamb"] = float(err[~flag].mean()) if (~flag).any() else float("nan")
        rec["s"] = round(time.time() - t0, 2); out[eng] = rec
    return out
def b3_subset(evs, cap=8):
    ds = L.Dataset(evs, "L1"); cnt = collections.Counter(); keep = []
    for i, e in enumerate(evs):
        x = next((x for x in e["before"] if x["key"] == e["click"]), None)
        if x is None: continue
        k = (esig(x), bool(ds.y[i]))
        if cnt[k] >= cap: continue
        cnt[k] += 1; keep.append(e)
    return keep
