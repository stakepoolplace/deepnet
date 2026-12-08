"""v18 C2 : contrôles privilégiés (R, Rreg, Rmap), suffisance de l'état (H9), non-séparabilité L1 (H8), faux positifs Unlock2/Exch (H11). Usage : python3 c2_diag.py ceil|state|unlock"""
import sys, os, json, collections, pickle
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import c2lib, lang
from c2_run import load, lvl_succ, prep_env, NS, SEEDS, NTEST, slice_mask
from c2_gen import EXU, SEQ, DATA
ATT = ("col", "shp", "w", "h", "n", "shpn", "shpr", "ori", "sz")
def hand_ents(ents): return [y for y in ents if y["y"] >= 54]
def feat(ev, a, fmap=None):
    ents = ev["P1"]["before"]; X = c2lib.inside(ents, ev["truth"]["p"])
    if X is None: return None
    ys = hand_ents(ents)
    return any(y[a] == X[a] for y in ys) if fmap is None else any(fmap.get(y[a]) == X[a] for y in ys)
def bacc(pr, y):
    pr = np.array(pr, bool); y = np.array(y, bool)
    if y.sum() == 0 or (~y).sum() == 0: return float("nan")
    return ((pr & y).sum() / y.sum() + ((~pr) & (~y)).sum() / (~y).sum()) / 2
def learn_map(tr, a, reg, ls):
    cnt = collections.defaultdict(collections.Counter)
    for ev in tr:
        t = ev["truth"]
        if t["gate"] and t["prog"] and ((ls.get(t["level"]) or 0) != 0) == reg:
            X = c2lib.inside(ev["P1"]["before"], t["p"])
            if X is None: continue
            for y in hand_ents(ev["P1"]["before"]): cnt[y[a]][X[a]] += 1
    return {k: c.most_common(1)[0][0] for k, c in cnt.items()}
def fit(tr, ls, reg=None, mapped=False):
    best = (-1, None, None)
    for a in ATT:
        fm = learn_map(tr, a, reg, ls) if mapped else None
        sl = [ev for ev in tr if ev["truth"]["gate"] and (reg is None or (((ls.get(ev["truth"]["level"]) or 0) != 0) == reg))]
        pr = [bool(feat(ev, a, fm)) for ev in sl]; q = bacc(pr, [ev["truth"]["prog"] for ev in sl])
        if q == q and q > best[0]: best = (q, a, fm)
    return best
def job_ceil(e):
    try:
        d = load(e); ls, env, sets = prep_env(e, d); rows = []
        for sd in SEEDS:
            tr_all, te = sets[sd]; tr = tr_all[:400]; sl = [ev for ev in te if ev["truth"]["gate"]]; pooled = fit(tr, ls)
            regs = {r: fit(tr, ls, r) for r in (False, True)}; mregs = {r: fit(tr, ls, r, mapped=(r is True)) for r in (False, True)}
            def ev_(rule_fn, mask=lambda ev: True):
                s = [ev for ev in sl if mask(ev)]; pr = []; yy = []
                for x in s:
                    p = rule_fn(x)
                    if p is None: continue
                    pr.append(p); yy.append(x["truth"]["prog"])
                return bacc(pr, yy), len(yy), int(sum(yy))
            sc = lambda ev: (ls.get(ev["truth"]["level"]) or 0) != 0
            def by_reg(rules, mp):
                def f(x):
                    r = rules[sc(x)]
                    return feat(x, r[1], r[2] if mp and sc(x) else None) if r[1] else feat(x, pooled[1])
                return f
            R = ev_(lambda x: feat(x, pooled[1])); Rr = ev_(by_reg(regs, False)); Rm = ev_(by_reg(mregs, True))
            R1 = ev_(lambda x: feat(x, pooled[1]), sc); Rr1 = ev_(by_reg(regs, False), sc); Rm1 = ev_(by_reg(mregs, True), sc)
            rows.append({"env": e, "seed": sd, "R": R[0], "Rreg": Rr[0], "Rmap": Rm[0], "R_succ1": R1[0], "Rreg_succ1": Rr1[0], "Rmap_succ1": Rm1[0], "n_succ1": R1[1], "pos_succ1": R1[2], "attr": pooled[1], "attr_reg": {str(k): v[1] for k, v in regs.items()}})
        return rows
    except Exception as ex: return [{"env": e, "error": repr(ex)[:200]}]
def job_state(e):
    try:
        d = load(e); ls, env = lvl_succ(e); evs = []
        for sd in SEEDS: evs += d["train"][sd]
        evs += d["o1"] + d["test"] + d["test_random"]
        rep = lambda ev: frozenset((x["key"], x["col"], x["shp"], x["n"]) for x in ev["P1"]["before"])
        g1 = collections.defaultdict(set); g1h = collections.defaultdict(set); hs = collections.defaultdict(set); cnt = collections.Counter(); ex = {}
        for ev in evs:
            t = ev["truth"]; k = (rep(ev), t["click"]); out = (t["prog"], t["pen"]); g1[k].add(out); g1h[(k, t["hist"])].add(out); hs[k].add(t["hist"]); cnt[k] += 1; ex.setdefault(k, {}).setdefault(out, ev)
        bad = [k for k, v in g1.items() if len(v) > 1]; badh = [k for k, v in g1h.items() if len(v) > 1]
        r = {"env": e, "n_events": len(evs), "n_states_click": len(g1), "n_repeated": sum(1 for c in cnt.values() if c > 1), "n_multi_hist": sum(1 for v in hs.values() if len(v) > 1), "conflicts_inst": len(bad), "conflicts_hist2": len(badh),
             "regimes": sorted({str(ls.get(ev["truth"]["level"])) for ev in evs}), "levels": sorted({ev["truth"]["level"] for ev in evs}), "n_discr": sum(1 for k, v in g1.items() if len(v) > 1 or cnt[k] > 1)}
        r["example"] = [{"out": list(o), "level": x["truth"]["level"], "hist": [str(h) for h in x["truth"]["hist"]], "role": x["truth"]["role"]} for k in bad[:1] for o, x in ex[k].items()]
        # H8 : non-séparabilité sur la tranche (signature complète des littéraux L1), séquence d'entraînement 400 (graine 11) + test
        tr_all, te = prep_env(e, d)[2][11]; tr = [dict(x["P1"]) for x in tr_all[:400]]; tt = [dict(x["P1"], life=x["P1"]["life"] + 100000) for x in te]
        kind = "item" if e in SEQ else "gate"
        for part, name in ((tr, "tr"), (tt, "te")): pass
        full = tr + tt; ds = lang.Dataset(full, "L1"); ds.build(); idx = [i for i in range(len(full)) if ds.xvalid[i] and (i >= len(tr)) and ((te[i - len(tr)]["truth"]["gate"]) if kind == "gate" else (te[i - len(tr)]["truth"]["role"] == "item"))]
        xl = [l for l in ds.lits if not l["y"]]; yl = [l for l in ds.lits if l["y"]]; N = ds.N
        X = np.stack([np.asarray(l["arr"])[:, 0] for l in xl], 1) if xl else np.zeros((N, 0), bool)
        Yl = np.stack([np.asarray(l["arr"]) for l in yl], 2) if yl else np.zeros((N, ds.M, 0), bool)
        sigs = collections.defaultdict(set); members = collections.defaultdict(list)
        for i in idx:
            ys = frozenset(Yl[i, j].tobytes() for j in range(ds.M) if ds.notself[i, j]); s = (X[i].tobytes(), ys); sigs[s].add(bool(ds.y[i])); members[s].append(i)
        mixed = [s for s, v in sigs.items() if len(v) > 1]; r["slice_n"] = len(idx); r["unsep_frac"] = (sum(len(members[s]) for s in mixed) / len(idx)) if idx else float("nan"); r["unsep_groups"] = len(mixed)
        if mixed:
            ii = members[mixed[0]]; a = next(i for i in ii if ds.y[i]); b = next(i for i in ii if not ds.y[i]); f = lambda i: {k: te[i - len(tr)]["truth"][k] for k in ("level", "role", "fam", "prog", "pen")}
            r["unsep_example"] = [f(a), f(b)]
        return [r]
    except Exception as ex: return [{"env": e, "error": repr(ex)[:300]}]
def job_unlock(e):
    try:
        d = load(e); ls, env, sets = prep_env(e, d); g = c2lib.game(e); rows = []
        for sd in SEEDS:
            tr_all, te = sets[sd]; ds = lang.Dataset([x["P1"] for x in tr_all[:400]], "L1"); m = lang.induce(ds); dte = lang.Dataset([x["P1"] for x in te], "L1"); p = m.predict(dte); rule = str(m.stages[0][0].names()); cat = collections.Counter(); exs = {}
            for i, ev in enumerate(te):
                t = ev["truth"]
                if not t["gate"] or not dte.xvalid[i] or t["fam"] not in ("Unlock2", "Exch"): continue
                y = bool(dte.y[i]); pr = p[i] >= .5; kind = "TP" if pr and y else "TN" if (not pr and not y) else "FN" if (not pr and y) else "FP"
                c = kind
                if kind == "FP":
                    lv = g.levels[t["level"]]; mod = lv.mods[t["mod"]]; stt = t["state"][t["mod"]]; cell = lv.cell_at(*t["p"]); p_ = mod.p
                    if t["fam"] == "Unlock2":
                        h, u, co, go, ts = stt; na = mod.na
                        if h < 0: c = "FP:F1_main_vide"
                        elif t["role"] == "chest":
                            tt = mod.tix.get(cell)
                            if h >= na: c = "FP:F2_jeton_mauvaise_etape"
                            elif tt is not None and (co >> tt) & 1: c = "FP:F3_deja_ouvert"
                            elif tt is not None and mod.match(h, tt): c = "FP:F5_apparie_sans_progres"
                            else: c = "FP:F4_non_apparie_egalite_percue"
                        else:
                            gg = mod.gix.get(cell)
                            if h < na: c = "FP:F2_jeton_mauvaise_etape"
                            elif gg is not None and (go >> gg) & 1: c = "FP:F3_deja_ouvert"
                            elif gg is not None and gg == ((h - na) + mod.succ) % p_: c = "FP:F5_apparie_sans_progres"
                            else: c = "FP:F4_non_apparie_egalite_percue"
                    else:
                        tv, pv, om = stt; gg = mod.gix.get(cell)
                        if gg is not None and (om >> gg) & 1: c = "FP:F3_deja_ouvert"
                        elif gg is not None and tv < p_ and gg == (tv + mod.succ) % p_: c = "FP:F5_apparie_sans_progres"
                        else: c = "FP:F4_non_apparie_egalite_percue"
                    if c not in exs:
                        X = c2lib.inside(ev["P1"]["before"], t["p"]); H = hand_ents(ev["P1"]["before"])
                        exs[c] = {"level": t["level"], "role": t["role"], "state": str(stt), "X": {k: X[k] for k in ATT} if X else None, "hand": [{k: y[k] for k in ATT} for y in H], "p": round(float(p[i]), 2)}
                cat[(t["fam"], c)] += 1
            rows.append({"env": e, "seed": sd, "rule": rule, "cats": {"%s|%s" % k: v for k, v in cat.items()}, "examples": exs})
        return rows
    except Exception as ex: return [{"env": e, "error": repr(ex)[:300]}]
if __name__ == "__main__":
    from multiprocessing import Pool
    mode = sys.argv[1]; fn = {"ceil": job_ceil, "state": job_state, "unlock": job_unlock}[mode]
    envs = (EXU + SEQ) if mode == "state" else EXU; envs = [e for e in envs if os.path.exists(os.path.join(DATA, e + ".pkl"))]
    with Pool(8) as p, open(os.path.join(HERE, "results-c2-%s.jsonl" % mode), "w") as f:
        for rows in p.imap_unordered(fn, envs, chunksize=1):
            for r in rows: f.write(json.dumps(r) + "\n")
            f.flush(); print(rows[0]["env"], "ok" if "error" not in rows[0] else rows[0]["error"], flush=True)
