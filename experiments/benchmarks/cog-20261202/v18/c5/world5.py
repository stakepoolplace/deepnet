"""C5 : mondes minimaux « appariement avec propriétés corrélées et chimères » (instrument de benchmark ; indépendant du générateur cogd).
p acteurs (couleur, forme, orientation) ; p portes appariées (mêmes valeurs, taille 2) + `nch` portes « chimères » dont chaque propriété provient d'un acteur différent.
Règle vraie T ∈ {col, shpr, ori} : une porte s'ouvre ssi l'acteur en main et la porte ont la même valeur de T (la main est affichée en (4,57)).
Des objets neutres (sans effet) sont fréquents mais non informatifs ; l'acteur cliqué reste en place (la main affiche une copie) : la réponse locale n'est vraie que pour une porte qui s'ouvre. `dissoc` est un INSTRUMENT (jamais fourni à l'agent) : une expérience dissocie si le résultat vrai diffère de celui d'une propriété rivale.
Monde de test : valeurs fraîches, portes tirées indépendamment (propriétés entièrement dissociées)."""
import sys, os, random
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "v17", "lang"))
import langbench as B
RIV = ("col", "shpr", "ori", "shpn")
def _cells(r, n):
    pos = [(i, j) for i in range(2, 11) for j in range(1, 6)]; r.shuffle(pos); return pos[:n]
class Chim:
    def __init__(self, T, seed, nch=1, p=4, decoy=False, test=False, ngate=12, nomatch=False, nneutral=3, persist=False):
        assert T in ("col", "shpr", "ori") or T is None
        self.T = T; self.p = p; self.persist = persist; r = random.Random(seed * 104729 + (1 if test else 0)); self.test = test
        cols = r.sample(range(1, 16), p + 1); shapes = r.sample(range(20), p + 1); oris = r.sample(range(4), p)
        self.vals = [(cols[j], shapes[j], oris[j]) for j in range(p)]
        gates = [] if (test or nomatch) else [(j, j, j) for j in range(p)]
        if test:
            while True:
                gates = [(r.randrange(p), r.randrange(p), r.randrange(p)) for _ in range(ngate)]
                ix = {"col": 0, "shpr": 1, "ori": 2}[T]
                if all(any(g[ix] == h for g in gates) and any(g[ix] != h for g in gates) for h in range(p)): break
        else:
            for c in range(nch): gates.append(((0 + c) % p, (1 + c) % p, (2 + c) % p))
        if nomatch: gates = [(j, j, j) for j in range(p)]   # monde sans chimère (EXP-09) : identique au monde apparié
        self.cells = _cells(r, p + len(gates) + nneutral); self.actors = {}; self.gates = {}; self.gtrip = {}
        for j in range(p):
            c, s, o = self.vals[j]; k = self.cells[j]; self.actors[j] = B.mk(("a", j), c, s, 1, 4 * k[0] + 2, 4 * k[1] + 2, o)
        for i, (a, b, c) in enumerate(gates):
            k = self.cells[p + i]; col, shp, ori = self.vals[a][0], self.vals[b][1], self.vals[c][2]; self.gates[i] = B.mk(("g", i), col, shp, 2, 4 * k[0] + 2, 4 * k[1] + 2, ori); self.gtrip[i] = (col, shp, ori)
        self.neutral = [B.mk(("n", i), cols[-1], shapes[-1], 1, 4 * self.cells[p + len(gates) + i][0] + 2, 4 * self.cells[p + len(gates) + i][1] + 2, 0) for i in range(nneutral)]
        for i, nz in enumerate(self.neutral): nz["shp"] = B.H("neut", i); nz["shpn"] = B.H("neutn", i); nz["shpr"] = B.H("neutr", i); nz["col"] = 1 + i
        self.decoy = B.mk(("d", 0), cols[-1], shapes[-1], 2, 52, 30) if decoy else None
        self.reset()
    def reset(self): self.hand = -1; self.opened = set(); self.picked = set(); self.dec = False
    def render(self):
        e = []
        for j, a in self.actors.items():
            e.append(dict(a))
        for j, g in self.gates.items():
            if j not in self.opened: e.append(dict(g))
        e += [dict(z) for z in self.neutral]
        if self.decoy: e.append(dict(self.decoy, n=self.decoy["n"] + (3 if self.dec else 0)))
        if self.hand >= 0: e.append(dict(self.actors[self.hand], key=("h", 0), x=4, y=57))
        for x in e: x["key"] = (x["x"] // 4, x["y"] // 4) if x["key"][0] != "h" else (1, 14)
        return e
    def _match(self, a, g, prop):
        if prop == "shpn": return a["shpn"] == g["shpn"]
        return a[prop] == g[prop]
    def click(self, key):
        for j, a in self.actors.items():
            if (a["x"] // 4, a["y"] // 4) == key: self.hand = j; return False        # la main affiche une copie ; l'acteur reste en place : pas de changement local
        if self.decoy and (self.decoy["x"] // 4, self.decoy["y"] // 4) == key: self.dec = not self.dec; return True
        for j, g in self.gates.items():
            if (g["x"] // 4, g["y"] // 4) == key and j not in self.opened:
                ok = self.hand >= 0 and self.T is not None and self._match(self.actors[self.hand], g, self.T)
                if ok or not self.persist: self.hand = -1
                if ok: self.opened.add(j)
                return bool(ok)
        return False
    def gate_keys(self): return {(g["x"] // 4, g["y"] // 4) for g in self.gates.values()}
    def dissoc(self, key):
        """INSTRUMENT : cliquer `key` dans l'état courant dissocie-t-il la propriété vraie d'au moins une rivale ?"""
        if self.hand < 0: return False
        for j, g in self.gates.items():
            if (g["x"] // 4, g["y"] // 4) == key and j not in self.opened:
                a = self.actors[self.hand]; t = self._match(a, g, self.T); return any(self._match(a, g, r) != t for r in RIV if r != self.T)
        return False
    def actor_keys(self): return {(a["x"] // 4, a["y"] // 4) for a in self.actors.values()}
class Env:
    def __init__(self, world, life_len=30, eid="c5"):
        self.w = world; self.life = 0; self.t = 0; self.n = 0; self.life_len = life_len; self.eid = eid; world.reset()
    def state(self): return self.w.render()
    def step(self, key):
        w = self.w; before = w.render(); disc = w.dissoc(key); resp = w.click(key); after = w.render()
        ev = {"eid": self.eid, "level": 0, "life": self.life, "before": before, "click": key, "after": after, "levelup": False, "state": "NOT_FINISHED", "_dissoc": disc}
        self.t += 1; self.n += 1
        if self.t >= self.life_len or False: w.reset(); self.life += 1; self.t = 0
        return ev
def test_events(T, seed, p=4):
    """Événements de test indépendants : pour chaque acteur j et chaque porte k, [ramasser j ; cliquer k] dans une vie distincte (monde de test aux propriétés dissociées)."""
    w = Chim(T, seed, test=True, p=p); evs = []; life = 0; gk = []
    for j in range(p):
        for k in w.gates:
            w.reset(); env = Env(w, eid="c5test"); env.life = life
            e1 = env.step((w.actors[j]["x"] // 4, w.actors[j]["y"] // 4)); e2 = env.step((w.gates[k]["x"] // 4, w.gates[k]["y"] // 4)); evs += [e1, e2]; gk.append(len(evs) - 1); life += 1; env.life = life
    return evs, gk
