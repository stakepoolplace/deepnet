"""v18 C3 / §9 : dissociation de propriétés corrélées (mondes minimaux `langbench.Pair`, instruments de v17 ; aucun accès aux mécanismes). Phase 1 : forme, couleur et position co-varient avec l'appariement
(trois explications compatibles). Phase 2 : expériences qui dissocient (couleur et position décalées). Test : monde dissocié indépendant. Contrôle « position pertinente » : rôle par région (spec region)."""
import sys, os, random, json, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "v17", "lang"))
import numpy as np
import world, lang, langbench as B, lang3
FAM = {"shp": "forme", "shpn": "forme", "shpr": "forme", "col": "couleur", "x": "position", "y": "position", "w": "taille", "h": "taille", "n": "taille", "sz": "taille", "ori": "forme"}
def build(seed, corr):
    w = B.Pair(dict(pairing="shape", role="size", p=3, iseed=seed), seed); r = random.Random(seed); cols = r.sample(range(1, 16), 3); shapes = r.sample(range(20), 5)
    for j in range(3):
        sh = shapes[j]; ax = 4 * (j + 2) + 2; cj = cols[j] if corr else cols[(j + 1) % 3]; gx = ax if corr else 4 * (((j + 1) % 3) + 2) + 2
        a = B.mk(("a", j), cols[j], sh, 1, ax, 4 * 1 + 2); g = B.mk(("g", j), cj, sh, 2, gx, 4 * 5 + 2); w.actors[j] = a; w.gates[j] = g
    w.reset(); return w
def stream(w, n, seed, ks=None):
    return world.dedup(B.events(w, 4000, seed), ks)[:n]
def share(m):
    hs = [h for st in m.stages for h in st[:1]]; out = collections.Counter()
    for stg in m.stages:
        wts = lang.Model.weights_of(stg)
        for wt, h in zip(wts, stg):
            fams = {FAM[n[1]] for n in h.names() if n[0] == "eq"}
            for f in fams: out[f] += wt / len(m.stages)
    return dict(out)
def run(seed):
    res = {"seed": seed}
    w1 = build(seed, True); w2 = build(seed, False); tr1 = stream(w1, 150, 11); tr2 = stream(w2, 120, 13); ks = {e["_k"] for e in tr1 + tr2}; te = stream(build(seed, False), 400, 12, ks)
    gk = B.gate_slice(w2, te)
    def Q(m):
        d = lang.Dataset(te, "L1"); p = m.predict(d); s = np.array([e["click"] in gk and d.xvalid[i] for i, e in enumerate(te)])
        return lang.balanced_acc(p[s], d.y[s])[0] if s.sum() and d.y[s].sum() and (~d.y[s]).sum() else float("nan")
    for name, kw in (("C00", {}), ("C10", dict(objective="new")), ("C01", dict(selection="new")), ("C11", dict(objective="new", selection="new"))):
        m1 = lang3.induce3(lang.Dataset(tr1, "L1"), **kw); both = world.dedup(tr1 + tr2); m2 = lang3.induce3(lang.Dataset(both, "L1"), **kw)
        s1 = share(m1); s2 = share(m2)
        res[name] = {"Q_phase1": Q(m1), "Q_phase12": Q(m2), "share1": s1, "share2": s2, "rival1": sum(1 for f in ("couleur", "position") if s1.get(f, 0) >= .2) + (1 if s1.get("forme", 0) >= .2 else 0),
                     "lure2": s2.get("couleur", 0) + s2.get("position", 0), "forme2": s2.get("forme", 0), "rule2": str(m2.stages[0][0].names())}
    # contrôle : position réellement pertinente (rôle par région)
    spec = dict(pairing="shape", role="region", p=3, iseed=seed); w = B.Pair(spec, seed); trp = world.dedup(B.events(w, 4000, 21))[:250]; ksp = {e["_k"] for e in trp}; tep = world.dedup(B.events(w, 4000, 22), ksp)[:400]; gkp = B.gate_slice(w, tep)
    for name, kw in (("C00", {}), ("C11", dict(objective="new", selection="new"))):
        m = lang3.induce3(lang.Dataset(trp, "L1"), **kw); d = lang.Dataset(tep, "L1"); p = m.predict(d); s = np.array([e["click"] in gkp and d.xvalid[i] for i, e in enumerate(tep)])
        names = [n for st in m.stages for n in st[0].names()]
        res["pos_" + name] = {"Q": lang.balanced_acc(p[s], d.y[s])[0] if s.sum() and d.y[s].sum() and (~d.y[s]).sum() else float("nan"), "positional": any(n[0] in ("cY", "cX", "tX", "tY") and n[1] in ("x", "y") for n in names)}
    return res
if __name__ == "__main__":
    from multiprocessing import Pool
    seeds = list(range(1, 13))
    with Pool(8) as p: rows = p.map(run, seeds)
    json.dump(rows, open("c3-dissoc.json", "w"))
    for c in ("C00", "C10", "C01", "C11"):
        f = lambda k: float(np.nanmean([r[c][k] for r in rows]))
        print(c, "Q phase1 %.2f | Q phase1+2 %.2f | explications rivales ≥ 0,2 après phase 1 : %.1f | poids leurre après phase 2 : %.2f | poids forme : %.2f" % (f("Q_phase1"), f("Q_phase12"), f("rival1"), f("lure2"), f("forme2")))
    for c in ("C00", "C11"): print("position pertinente", c, "Q %.2f ; règle positionnelle conservée : %.2f" % (np.nanmean([r["pos_" + c]["Q"] for r in rows]), np.mean([r["pos_" + c]["positional"] for r in rows])))
