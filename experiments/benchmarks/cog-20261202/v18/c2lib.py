"""v18 C2 : instruments. Environnements de DÉVELOPPEMENT à graines salées (indépendantes de C1, de la validation et du test) ; collecteur privilégié
(passif) atteignant les niveaux avancés ; événements perçus par l'ancien (P0 : coupe 60) et le nouveau (P1 : coupe 62) perceur sur les MÊMES trames.
Les métadonnées du générateur (niveau, régime, rôle de cellule, résultat réel) ne vont jamais au mécanisme d'induction ; elles servent aux tranches d'évaluation."""
import sys, os, random, collections, hashlib
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "v17", "lang")); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "scripts"))
import devval, cogd_gen as G, cog_gen as CG, world as W17, world18 as W18
devval.patch("val")
SALT = "C2"
_orig_seed = CG.seed_of
def _salted(*p): return _orig_seed(SALT, *p) if SALT else _orig_seed(*p)
G.seed_of = _salted

def game(e):
    t, i, sp = G.parse_id("cogd-" + e)
    assert i < 6 and sp == "dev", "indice réservé (validation/test)"
    return G.DGame("cogd-" + e)

def cells_roles(m):
    """Rôle de chaque cellule d'un module (instrument)."""
    n = type(m).__name__; r = {}
    if n in ("Key", "Switch", "Arm", "Inhib", "Transport"):
        for c in m.ac: r[c] = "actor"
        for c in m.tc: r[c] = "target"
    elif n == "Unlock2":
        for c in m.ac: r[c] = "key1"
        for c in m.tc: r[c] = "chest"
        for c in m.k2c: r[c] = "key2"
        for c in m.gc: r[c] = "gate"
    elif n == "Exch":
        for c in m.pc: r[c] = "pad"
        for c in m.gc: r[c] = "gate"
    elif n == "Seq":
        for c in m.cells: r[c] = "item"
    else:
        for c in m.cells: r[c] = "other"
    return r
GATE_ROLES = {"target", "chest", "gate"}

def near(ents, c):
    cx, cy = G.OX + c[0] * G.CS + G.CS // 2, G.OY + c[1] * G.CS + G.CS // 2
    return min(ents, key=lambda e: (e["x"] + e["w"] / 2 - cx) ** 2 + (e["y"] + e["h"] / 2 - cy) ** 2) if ents else None

def inside(ents, p):
    c = [e for e in ents if e["x"] <= p[0] < e["x"] + e["w"] and e["y"] <= p[1] < e["y"] + e["h"]]
    return min(c, key=lambda e: (e["x"] + e["w"] / 2 - p[0]) ** 2 + (e["y"] + e["h"] / 2 - p[1]) ** 2) if c else None

def collect(e, n_raw, seed, mode="mixed", p_guided=0.5, eps=0.1):
    """mode : 'random' (joueur uniforme) ou 'mixed' (collecteur privilégié : une vie sur deux suit le chemin optimal du générateur avec déviation aléatoire eps)."""
    rr = random.Random(seed); g = game(e); evs = []; life = 0; hist = []; guided = False; step = 0; dev = False; path = None; runs = 0
    def newlife():
        nonlocal guided, step, dev, path
        guided = mode == "mixed" and rr.random() < p_guided; step = 0; dev = False; path = list(g.lvl().path) if guided else None
    newlife()
    while len(evs) < n_raw:
        if g.state == "GAME_OVER": g.step("R"); life += 1; hist = []; newlife(); continue
        if g.state == "WIN": g = game(e); runs += 1; life += 1; hist = []; newlife(); continue
        fr = g.render(); e18 = W18.perceive(fr)
        if not e18: g.step("R"); life += 1; hist = []; newlife(); continue
        lv = g.lvl(); lv0 = g.done; roles = {}
        for m in lv.mods: roles.update(cells_roles(m))
        if guided and not dev and step < len(path) and rr.random() > eps: tgt = near(e18, path[step]); c = tgt
        else: dev = True; c = rr.choice(e18)
        step += 1
        e17 = W17.perceive(fr); st0 = g.cur; pr0 = sum(m.prog(s) for m, s in zip(lv.mods, g.cur)); u0 = g.used
        cell = lv.cell_at(*c["click"]); k = lv.owner.get(cell) if cell else None; m = lv.mods[k] if k is not None else None
        role = roles.get(cell); succ = getattr(m, "succ", 0) if m is not None and hasattr(m, "succ") else None
        g.step("C %d %d" % c["click"]); pen = (g.used - u0 - 1) if g.done == lv0 else 0
        lvlup = g.done != lv0 or g.state == "WIN"
        pr1 = sum(mm.prog(s) for mm, s in zip(lv.mods, g.cur)) if not lvlup else pr0 + 1
        if lvlup: a18 = []; a17 = []; fr2 = None
        else: fr2 = g.render(); a18 = W18.perceive(fr2); a17 = W17.perceive(fr2)
        k17 = inside(e17, c["click"]); k17 = k17["key"] if k17 else c["key"]
        hand = [x for x in e18 if x["y"] >= 54]
        base = {"eid": e, "level": lv0, "life": life, "levelup": lvlup, "state": g.state}
        evs.append({"P0": dict(base, before=e17, after=a17, click=k17), "P1": dict(base, before=e18, after=a18, click=c["key"]),
                    "truth": {"level": lv0, "role": role, "fam": type(m).__name__ if m is not None else None, "gate": role in GATE_ROLES, "succ": succ, "prog": int(pr1 > pr0), "pen": int(pen > 0),
                              "click": c["key"], "p": c["click"], "life": life, "hist": tuple(hist[-2:]), "clip": [x["shp"] for x in e17 if x["y"] >= 54] != [x["shp"] for x in hand] and bool(hand), "guided": guided and not dev,
                              "nhand": len(hand), "state": st0, "mod": k}})
        hist.append(c["key"])
        if g.done != lv0: hist = []
    return evs

def ukey(ev):
    b = ev["P1"]; return (frozenset((x["key"], x["col"], x["shp"], x["n"]) for x in b["before"]), b["click"], ev["truth"]["hist"], ev["truth"]["level"])

def uniq(evs, excl=None):
    seen = set(); out = []
    for ev in evs:
        k = ukey(ev)
        if k in seen or (excl and k in excl): continue
        seen.add(k); out.append(ev)
    return out

def split(train_stream, test_stream, n_train, n_test):
    tr = uniq(train_stream)[:n_train]; ks = {ukey(e) for e in tr}; te = uniq(test_stream, ks)[:n_test]; return tr, te
