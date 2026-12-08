"""v18 / C1 : exécution préenregistrée (PREREGISTRATION_V18_C1.md, gel : freeze-c1.txt). Environnements de développement uniquement (indices < 6)."""
import sys, os, random, collections, json, math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "v17", "lang")); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "scripts"))
import devval; devval.patch("val")
import cogd_gen as G, world as W17, world18 as W18
ATT = ("col", "shp", "w", "h", "n", "shpn", "shpr", "ori", "sz")
TASKS = (1, 2, 4, 6, 8, 12); IDX = (0, 2, 3, 5)
def inside(ents, p):
    c = [e for e in ents if e["x"] <= p[0] < e["x"] + e["w"] and e["y"] <= p[1] < e["y"] + e["h"]]
    return min(c, key=lambda e: (e["x"] + e["w"] / 2 - p[0]) ** 2 + (e["y"] + e["h"] / 2 - p[1]) ** 2) if c else None
def gate_cells(m):
    n = type(m).__name__
    return set(m.gc) if n == "Exch" else set(m.tc) | set(m.gc) if n == "Unlock2" else set(m.tc) if n in ("Key", "Switch", "Arm", "Inhib", "Transport") else set()
def trace(e, n, seed):
    assert G.parse_id("cogd-" + e)[1] < 6, "indice réservé"
    rr = random.Random(seed); g = G.DGame("cogd-" + e); evs = []; hist = []; life = 0; raw = 0
    while raw < n:
        if g.state == "GAME_OVER": g.step("R"); hist = []; continue
        if g.state == "WIN": break
        fr = g.render(); e18 = W18.perceive(fr)
        if not e18: g.step("R"); hist = []; continue
        c = rr.choice(e18); lv = g.lvl(); lv0 = g.done; pr0 = sum(m.prog(s) for m, s in zip(lv.mods, g.cur))
        cell = lv.cell_at(*c["click"]); k = lv.owner.get(cell) if cell else None; m = lv.mods[k] if k is not None else None
        gate = bool(m is not None and cell in gate_cells(m)); succ = getattr(m, "succ", 0) if m is not None and hasattr(m, "succ") else 0
        e17 = W17.perceive(fr); st = tuple(sorted(lv.mods[0].tc)) if False else None
        g.step("C %d %d" % c["click"]); raw += 1
        pr1 = sum(mm.prog(s) for mm, s in zip(lv.mods, g.cur)) if g.done == lv0 else pr0 + 1
        rep = frozenset((x["key"], x["col"], x["shp"], x["n"]) for x in e18)
        evs.append({"lvl": lv0, "rep": rep, "ck": c["key"], "hist": tuple(hist[-2:]), "gate": gate, "succ": succ, "y": int(pr1 > pr0), "p": c["click"], "e17": e17, "e18": e18})
        hist.append(c["key"])
        if g.done != lv0: hist = []
    return evs
def uniq(evs, excl=None):
    seen = set(); out = []
    for ev in evs:
        k = (ev["rep"], ev["ck"], ev["hist"], ev["lvl"])
        if k in seen or (excl and k in excl): continue
        seen.add(k); out.append(ev)
    return out
def feat(ev, ents, a, fmap=None):
    X = inside(ents, ev["p"])
    if X is None: return None
    ys = [y for y in ents if y["y"] >= 54]
    if fmap is None: return any(y[a] == X[a] for y in ys)
    return any(fmap.get(y[a]) == X[a] for y in ys)
def bacc(pred, y):
    tp = sum(1 for p, t in zip(pred, y) if t and p); fn = sum(1 for p, t in zip(pred, y) if t and not p); tn = sum(1 for p, t in zip(pred, y) if not t and not p); fp = sum(1 for p, t in zip(pred, y) if not t and p)
    if tp + fn == 0 or tn + fp == 0: return float("nan"), float("nan"), float("nan")
    return (tp / (tp + fn) + tn / (tn + fp)) / 2, tp / (tp + fn), tn / (tn + fp)
def learn_map(tr, ents_key, a, regime):
    cnt = collections.defaultdict(collections.Counter)
    for ev in tr:
        if ev["gate"] and ev["y"] and ev["succ"] == regime:
            X = inside(ev[ents_key], ev["p"])
            if X is None: continue
            for y in ev[ents_key]:
                if y["y"] >= 54: cnt[y[a]][X[a]] += 1
    return {k: c.most_common(1)[0][0] for k, c in cnt.items()}
def best_rule(tr, ek, regime=None, mapped=False):
    best = (-1, None, None)
    for a in ATT:
        fm = learn_map(tr, ek, a, regime) if mapped else None
        sl = [ev for ev in tr if ev["gate"] and (regime is None or ev["succ"] == regime)]
        pr = [bool(feat(ev, ev[ek], a, fm)) for ev in sl]; q = bacc(pr, [ev["y"] for ev in sl])[0]
        if q == q and q > best[0]: best = (q, a, fm)
    return best
def env_job(e):
    try:
        tr = uniq(trace(e, 2600, 1))[:900]; ks = {(ev["rep"], ev["ck"], ev["hist"], ev["lvl"]) for ev in tr}; te = uniq(trace(e, 2600, 2), ks)[:900]
        g = G.DGame("cogd-" + e); succs = [getattr(m, "succ", 0) for lv in g.levels for m in lv.mods if hasattr(m, "succ")]; fam = sorted({type(m).__name__ for lv in g.levels for m in lv.mods} - {"Goal"})
        sl = [ev for ev in te if ev["gate"]]; ys = [ev["y"] for ev in sl]; res = {"env": e, "fam": fam, "succ_levels": succs, "label": g.env.label(), "ntr": len(tr), "nte": len(te), "slice": len(sl), "pos": sum(ys), "trivial_share": 1 - len(sl) / max(1, len(te)),
               "handobs": sum(1 for ev in sl if any(y["y"] >= 54 for y in ev["e18"])) / max(1, len(sl))}
        # fidélité de forme main/acteur en v17 (instrument) : part d'événements de la tranche dont la forme perçue de la main (v17) diffère de celle perçue en v18
        res["clip"] = sum(1 for ev in te if [y["shp"] for y in ev["e17"] if y["y"] >= 54] != [y["shp"] for y in ev["e18"] if y["y"] >= 54]) / max(1, len(te))
        def evalc(pred_fn):
            pr = []; yy = []
            for ev in sl:
                p = pred_fn(ev)
                if p is None: continue
                pr.append(p); yy.append(ev["y"])
            q, tpr, tnr = bacc(pr, yy); return {"Q": q, "TPR": tpr, "TNR": tnr, "cov": len(pr) / max(1, len(sl))}
        qA, aA, _ = best_rule(tr, "e17"); res["A"] = evalc(lambda ev: feat(ev, ev["e17"], aA)); res["A_attr"] = aA
        qB, aB, _ = best_rule(tr, "e18"); res["B"] = evalc(lambda ev: feat(ev, ev["e18"], aB)); res["B_attr"] = aB
        regs = sorted({ev["succ"] for ev in tr if ev["gate"]}); rc = {r: best_rule(tr, "e18", r) for r in regs}; rd = {r: best_rule(tr, "e18", r, mapped=(r != 0)) for r in regs}
        def pc(ev, rules, mapped):
            r = rules.get(ev["succ"])
            if r is None or r[1] is None: return feat(ev, ev["e18"], aB)
            return feat(ev, ev["e18"], r[1], r[2] if mapped and ev["succ"] != 0 else None)
        res["C"] = evalc(lambda ev: pc(ev, rc, False)); res["D"] = evalc(lambda ev: pc(ev, rd, True)); res["E"] = {"Q": 1.0}
        res["C_attrs"] = {str(r): rc[r][1] for r in regs}; res["D_attrs"] = {str(r): rd[r][1] for r in regs}
        return res
    except Exception as ex: return {"env": e, "error": repr(ex)[:200]}
if __name__ == "__main__":
    from multiprocessing import Pool
    envs = ["%02d-%d" % (t, i) for t in TASKS for i in IDX]
    with Pool(int(os.environ.get("NPROC", "6"))) as p: rows = p.map(env_job, envs, chunksize=1)
    with open(os.path.join(HERE, "results-c1.jsonl"), "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print("ok", len(rows))
