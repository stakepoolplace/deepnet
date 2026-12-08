"""v17 : benchmark LANG de construction conceptuelle. Mondes synthétiques minimaux, indépendants du générateur cogd, au même format d'événements.
Mondes « appariement » : p acteurs (valeur d'appariement j), p cibles ; un emplacement visible (ou masqué) mémorise le dernier acteur cliqué ;
une cible s'ouvre (réponse locale) si l'acteur mémorisé correspond. Options : attribut d'appariement P in {shape,size,col} tiré, attribut de rôle R,
précondition(s) (lampes à cliquer d'abord), emplacement masqué (état latent), ordre inversé (cible puis acteur), leurre corrélé,
précondition manquante (LANG-11). Les valeurs d'attributs sont retirées à chaque instance (identités distinctes entre instances)."""
import random, hashlib, sys
sys.dont_write_bytecode = True

def H(*a): return int(hashlib.md5(repr(a).encode()).hexdigest()[:6], 16)
NPIX = {0: 5, 1: 7, 2: 6, 3: 8, 4: 9, 5: 4, 6: 6, 7: 7, 8: 5, 9: 8}

def mk(key, col, shape, size, x, y, ori=0):
    return {"key": key, "col": col, "shp": H("shp", shape, size, ori), "w": 3 * size, "h": 3 * size, "n": NPIX[shape % 10] * size * size, "x": x, "y": y,
            "shpn": H("shpn", shape, ori), "shpr": H("shpr", shape), "ori": ori, "sz": size}

class Pair:
    """spec : dict(pairing='shape'|'size'|'col', role='size'|'col'|'region', p=3, cond=0|1|2, hidden=False, arm=False, decoy=False, miss=False, seed=int)"""
    def __init__(self, spec, seed):
        self.s = spec; r = random.Random(seed * 7919 + spec.get("iseed", 0)); self.r = r; p = spec.get("p", 3); self.p = p; P = spec.get("pairing", "shape"); R = spec.get("role", "size")
        shapes = r.sample(range(20), p + 2); cols = r.sample(range(1, 16), p + 6); sizes = [1, 2]
        self.pv = list(range(p)); self.keys = {}
        def look(role, j):
            sh, sz, co = shapes[-1], sizes[0], cols[-1]
            if P == "shape": sh = shapes[j]
            if P == "size": sz = sizes[j % 2] if p <= 2 else sizes[0]
            if P == "col": co = cols[j]
            if R == "size": sz = sizes[role] if P != "size" else sz
            if R == "col": co = cols[p + role] if P != "col" else co
            return co, sh, sz
        pos = [(i, j) for i in range(2, 10) for j in range(1, 6)]; r.shuffle(pos); self.ent = {}
        self.actors = {}; self.gates = {}
        for j in range(p):
            co, sh, sz = look(0, j); k = (pos.pop())
            self.actors[j] = mk(("a", j), co, sh, sz, 4 * k[0] + 2, 4 * k[1] + 2)
            co, sh, sz = look(1, j); k = pos.pop()
            if R == "region": self.gates[j] = mk(("g", j), co, sh, sz, 4 * (k[0] % 4 + 7) + 2, 4 * k[1] + 2); self.actors[j]["x"] = 4 * (j + 1) + 2
            else: self.gates[j] = mk(("g", j), co, sh, sz, 4 * k[0] + 2, 4 * k[1] + 2)
        self.lamps = [mk(("l", i), cols[-2 - i] if i < 2 else 3, shapes[-2], 1, 4 * (i + 1) + 2, 2) for i in range(spec.get("cond", 0))]
        self.decoy = mk(("d", 0), cols[-3], shapes[-2], 2, 52, 30) if spec.get("decoy") else None
        self.N = 0; self.reset()

    def reset(self):
        self.hand = -1; self.opened = set(); self.picked = set(); self.lit = set(range(len(self.lamps))) if self.s.get("prelit") else set(); self.armed = -1; self.dec = False

    def render(self):
        e = []
        for j, a in self.actors.items():
            if j not in self.picked and self.hand != j: e.append(dict(a))
        for j, g in self.gates.items():
            if j not in self.opened: e.append(dict(g))
        for i, l in enumerate(self.lamps): e.append(dict(l, col=l["col"] if i in self.lit else l["col"]) if True else None)
        if self.decoy: e.append(dict(self.decoy, n=self.decoy["n"] + (3 if self.dec else 0)))
        if self.hand >= 0 and not self.s.get("hidden"):
            a = self.actors[self.hand]; e.append(dict(a, key=("h", 0), x=4, y=57))
        if self.s.get("arm") and self.armed >= 0:
            g = self.gates[self.armed]; e = [dict(x, n=x["n"] + 4) if x["key"] == g["key"] else x for x in e]
        for x in e: x["key"] = (x["x"] // 4, x["y"] // 4) if x["key"][0] not in ("h",) else (1, 14)
        # les lampes allumées changent d'apparence (effet visible)
        for i, l in enumerate(self.lamps):
            if i in self.lit:
                for x in e:
                    if x["x"] == l["x"] and x["y"] == l["y"]: x["n"] = l["n"] + 2
        return e

    def conds_ok(self):
        need = self.s.get("cond", 0)
        return len(self.lit) >= need

    def click(self, key):
        """retourne True si l'entité cliquée change localement."""
        for j, a in list(self.actors.items()):
            if (a["x"] // 4, a["y"] // 4) == key and j not in self.picked and self.hand != j and not self.s.get("arm"):
                self.hand = j; self.picked.add(j); return True
        for i, l in enumerate(self.lamps):
            if (l["x"] // 4, l["y"] // 4) == key:
                if i in self.lit: return False
                self.lit.add(i); return True
        if self.decoy and (self.decoy["x"] // 4, self.decoy["y"] // 4) == key: self.dec = not self.dec; return True
        for j, g in self.gates.items():
            if (g["x"] // 4, g["y"] // 4) == key and j not in self.opened:
                if self.s.get("arm"): self.armed = j; return True
                ok = (self.hand == j or self.s.get("nopair")) and len(self.lit) >= self.s.get("cond", 0)
                h = self.hand; self.hand = -1
                if ok: self.opened.add(j); return True
                return False
        if self.s.get("arm"):
            for j, a in self.actors.items():
                if (a["x"] // 4, a["y"] // 4) == key and j not in self.picked and self.armed >= 0:
                    ok = self.armed == j; self.armed = -1
                    if ok: self.opened.add(j); self.picked.add(j); return True
                    return False
        return False

def events(world, n, seed, life_len=40, eid="lang"):
    r = random.Random(seed); evs = []; life = 0; t = 0; world.reset(); hist_gate = []
    while len(evs) < n:
        before = world.render()
        if not before: world.reset(); life += 1; t = 0; continue
        c = r.choice(before); world.N += 1
        resp = world.click(c["key"]); after = world.render(); t += 1
        # événement au format de lang.Dataset : la réponse est dérivée de before/after (changement local) ; on la force ici pour les clics sur entités ouvertes/vidées
        evs.append({"eid": eid, "level": 0, "life": life, "before": before, "click": c["key"], "after": after, "levelup": False, "state": "NOT_FINISHED", "_resp": resp, "_lit": len(world.lit) >= world.s.get("cond", 0)})
        if t >= life_len or len(world.opened) == world.p: world.reset(); life += 1; t = 0
    return evs

def obs_events(world, n, seed, eid="lang"):
    """Journal d'observation confondu : le leurre est toujours cliqué juste avant la paire correcte (acteur puis cible)."""
    r = random.Random(seed); evs = []; life = 0; world.reset()
    def ev(key):
        before = world.render(); resp = world.click(key); after = world.render()
        evs.append({"eid": eid, "level": 0, "life": life, "before": before, "click": key, "after": after, "levelup": False, "state": "NOT_FINISHED", "_resp": resp, "_lit": True})
    while len(evs) < n:
        world.reset(); j = r.randrange(world.p)
        ev((world.decoy["x"] // 4, world.decoy["y"] // 4))
        for l in world.lamps: ev((l["x"] // 4, l["y"] // 4))
        a = world.actors[j]; ev((a["x"] // 4, a["y"] // 4)); g = world.gates[j]; ev((g["x"] // 4, g["y"] // 4)); life += 1
    return evs

def gate_slice(world, evs):
    gk = {(g["x"] // 4, g["y"] // 4) for g in world.gates.values()}
    if world.s.get("arm"): gk |= {(a["x"] // 4, a["y"] // 4) for a in world.actors.values()}
    return gk
